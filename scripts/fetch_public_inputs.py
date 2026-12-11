"""Verify or restore the four redistributed magnetic geometry inputs and their notices."""
import argparse
import hashlib
from pathlib import Path
import tempfile
from urllib.request import Request, urlopen


ROOT = Path(__file__).resolve().parents[1]
SIM = "https://raw.githubusercontent.com/hiddenSymmetries/simsopt/05258a65d5673ae66475fa7eef951bca0e6d123b/"
VMEC = "https://raw.githubusercontent.com/proximafusion/vmecpp/70e9b8bf5fd6bda836c89c012bc06a465be32e80/"
PREFIX = "GIULIANI_length24_nsurfaces9."
FILES = {
    "P1/input/"+PREFIX+ext: (SIM+"src/simsopt/configs/"+PREFIX+ext, sha)
    for ext,sha in {
        "currents":"570f4ead5dc7f0e1ca9af00c03675ec3dd9140ab099d48a0be62156bbc593206",
        "curves":"f38b38b1def0bc2af6157da048aa99a134ac622fc60318e58e908f071703a89d",
        "ma":"2ffe78fec1deb45214869ce2a93b1b9d1972adec6be20b7725410d920889f91e",
    }.items()
}
FILES.update({
    "P1/SIMSOPT-LICENSE.txt": (SIM+"LICENSE","c4c5baf2047f7065714f9ab856e9e18985cfab64982fc454fa29ef08a1411af3"),
    "P1/device_validation/w7x_main/coils.w7x": (VMEC+"src/vmecpp/cpp/vmecpp_large_cpp_tests/test_data/coils.w7x","a1810c5f12e7ac37114b1593f5df0ef559ca7f6b82a592645d90851f28efcc3d"),
    "P1/device_validation/w7x_main/VMEC++-LICENSE.txt": (VMEC+"LICENSE.txt","d792a4b3685dc7e1ed5b108dd95433eb0feb15cc6ec8c81a8aaf0aa0cc0a0794"),
})


def download(url):
    req = Request(url,headers={"User-Agent":"stellarator-trim-circuits/1.0"})
    with urlopen(req,timeout=90) as response:
        return response.read()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fetch",action="store_true",help="Recover missing or mismatched files from pinned public commits")
    parser.add_argument("--destination",type=Path,default=ROOT,help="Repository root or an empty comparison directory")
    args=parser.parse_args()
    for rel,(url,expected) in FILES.items():
        dest=args.destination/rel
        if dest.is_file() and hashlib.sha256(dest.read_bytes()).hexdigest()==expected: continue
        if not args.fetch: raise SystemExit(f"Missing or changed file: {rel}. Restore using --fetch.")
        data=download(url)
        if hashlib.sha256(data).hexdigest()!=expected:
            raise SystemExit(f"Upstream checksum mismatch for {rel}.")
        dest.parent.mkdir(parents=True,exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=dest.parent,delete=False) as tmp:
            part=Path(tmp.name)
            tmp.write(data)
        try:
            part.replace(dest)
        finally:
            part.unlink(missing_ok=True)
    print("Verified four magnetic inputs and two upstream notices by SHA-256.")


if __name__=="__main__":
    main()
