"""Read selected files from Chu et al.'s public 7.93 GB ZIP using HTTPS Range."""
import io
import hashlib
import json
import os
import tempfile
from pathlib import Path
import struct
from urllib.request import Request, urlopen
from zipfile import ZipFile
import zlib

ROOT = Path(__file__).resolve().parent
RECORD = "https://datacommons.princeton.edu/discovery/catalog/doi-10-34770-sdmb-h590.json"


class RemoteFile(io.RawIOBase):
    def __init__(self, url, length):
        self.url, self.length, self.offset = url, length, 0

    def tell(self):
        return self.offset

    def seek(self, offset, whence=os.SEEK_SET):
        start = (0, self.offset, self.length)[whence]
        self.offset = max(0, start+offset)
        return self.offset

    def seekable(self):
        return True

    def read(self, n=-1):
        end = self.length if n<0 else min(self.length,self.offset+n)
        if end<=self.offset:
            return b""
        # A small range is useful even when a ZIP member is large.
        req=Request(self.url,headers={"Range":f"bytes={self.offset}-{end-1}", "Accept-Encoding":"identity"})
        with urlopen(req, timeout=90) as response:
            expected=f"bytes {self.offset}-{end-1}/{self.length}"
            wildcard=f"bytes {self.offset}-{end-1}/*"
            if response.status!=206 or response.headers.get("Content-Range") not in (expected,wildcard):
                raise OSError(f"Expected {expected}, received {response.status} {response.headers.get('Content-Range')}")
            data=response.read()
        if len(data)!=end-self.offset:
            raise OSError("Incomplete range")
        self.offset=end
        return data


def open_archive():
    descriptor=json.loads((ROOT/"pdc_record.json").read_text())
    info=next(f for f in descriptor["files"] if f["name"]=="Data_Paper.zip")
    return ZipFile(RemoteFile(info["download_url"],info["size"]))


def store_member(name, raw, expected_hash):
    target=(ROOT/"members"/name).resolve()
    if not target.is_relative_to((ROOT/"members/Data_Paper").resolve()):
        raise ValueError(name)
    if hashlib.sha256(raw).hexdigest()!=expected_hash:
        raise ValueError(f"SHA-256 mismatch: {name}")
    target.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=target.parent,delete=False) as stream:
        tmp=Path(stream.name)
        try:
            stream.write(raw)
        except BaseException:
            stream.close()
            tmp.unlink(missing_ok=True)
            raise
    try:
        os.replace(tmp,target)
    finally:
        tmp.unlink(missing_ok=True)


def fetch_members(records, workers=5, local_zip=None):
    """Fetch addressed ZIP members and verify their archive CRCs before saving."""
    from concurrent.futures import ThreadPoolExecutor
    pending=[]
    for r in records:
        target=(ROOT/"members"/r["member"]).resolve()
        if not target.is_relative_to((ROOT/"members/Data_Paper").resolve()):
            raise ValueError(r["member"])
        if not target.is_file() or hashlib.sha256(target.read_bytes()).hexdigest()!=r["sha256"]:
            pending.append(r)
    if not pending:
        return
    if local_zip:
        with ZipFile(local_zip) as archive:
            for r in pending:
                store_member(r["member"],archive.read(r["member"]),r["sha256"])
        return
    hashes={r["member"]:r["sha256"] for r in pending}
    with open_archive() as archive:
        remote=archive.fp
        members=[archive.getinfo(n) for n in hashes]
        def fetch(member):
            name=member.filename
            target=(ROOT/"members"/name).resolve()
            if not target.is_relative_to((ROOT/"members/Data_Paper").resolve()):
                raise ValueError(name)
            f=RemoteFile(remote.url,remote.length)
            f.seek(member.header_offset)
            buff=f.read(member.compress_size+1024)
            if buff[:4]!=b"PK\x03\x04":
                raise ValueError("Invalid local ZIP header")
            name_len,extra_len=struct.unpack_from("<HH",buff,26)
            start=30+name_len+extra_len
            if start+member.compress_size>len(buff):
                f.seek(member.header_offset+start)
                packed=f.read(member.compress_size)
            else:
                packed=buff[start:start+member.compress_size]
            raw=zlib.decompress(packed,-15) if member.compress_type==8 else packed
            if len(raw)!=member.file_size or zlib.crc32(raw)!=member.CRC:
                raise ValueError("ZIP integrity failure "+name)
            store_member(name,raw,hashes[name])
            return name
        with ThreadPoolExecutor(workers) as pool:
            return list(pool.map(fetch,members))


if __name__=="__main__":
    import csv
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument("--fetch-inputs",action="store_true",help="Download and hash-check the exact members used by the audit")
    parser.add_argument("--direction-only",action="store_true",help="Fetch only the four Fig. 9 beam-direction images")
    parser.add_argument("--local-zip",type=Path,help="Use an existing Data_Paper.zip instead of network requests")
    args=parser.parse_args()
    if args.fetch_inputs or args.direction_only or args.local_zip:
        metadata=json.loads((ROOT/"source_manifest.json").read_text())
        files=metadata["members"]
        if args.direction_only: files=[r for r in files if "/Fig9/" in r["member"]]
        fetch_members(files,local_zip=args.local_zip)
        for rec in files:
            data=(ROOT/"members"/rec["member"]).read_bytes()
            if hashlib.sha256(data).hexdigest()!=rec["sha256"]:
                raise ValueError("SHA-256 mismatch: "+rec["member"])
        print(f"Verified {len(files)} archived input files.")
        raise SystemExit
    with open_archive() as archive, (ROOT/"archive_inventory.csv").open("w",newline="",encoding="utf-8") as file:
        out=csv.writer(file)
        out.writerow(["member","bytes","compressed_bytes","crc32"])
        for item in archive.infolist():
            out.writerow([item.filename,item.file_size,item.compress_size,f"{item.CRC:08x}"])
