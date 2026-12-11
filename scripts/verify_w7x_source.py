"""Fetch a published W7-X source PDF into a temporary directory and validate the annotations."""
import argparse
import hashlib
import importlib.util
from pathlib import Path
import tempfile
from urllib.request import urlopen

ROOT=Path(__file__).resolve().parents[1]
URL="https://www.osti.gov/servlets/purl/1335163"
SHA="a91c29289aa05381f1e9e0a19149b9df749bd60197d48f008494be743b9babbe"
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument("--pdf",type=Path,help="Validate a local OSTI/EUROfusion PDF instead of downloading")
args=parser.parse_args()
spec=importlib.util.spec_from_file_location("digitize",ROOT/"P1/device_validation/w7x/digitize.py")
digitize=importlib.util.module_from_spec(spec)
spec.loader.exec_module(digitize)
with tempfile.TemporaryDirectory() as temp:
    path=args.pdf
    if path is None:
        with urlopen(URL,timeout=90) as response: data=response.read()
        if hashlib.sha256(data).hexdigest()!=SHA:raise SystemExit("The OSTI PDF checksum has changed.")
        path=Path(temp)/"source.pdf"
        path.write_bytes(data)
    digitize.validate_pdf(path)
print("Verified both W7-X figure hashes and the identified marker and endpoint positions.")
