"""Verify or restore the eight pinned inputs used in the seven rigid-carrier examples."""
import argparse
import hashlib
import json
from pathlib import Path
from urllib.request import urlopen
from urllib.parse import urlparse

ASSETS = Path(__file__).resolve().parents[1]/"assets"/"scans"


def main(fetch):
    manifest = json.loads((ASSETS/"manifest.json").read_text(encoding="utf8"))
    for key, item in manifest.items():
        name = item["file"]
        url = urlparse(item["url"])
        if Path(name).name != name or url.scheme != "https" or url.hostname not in {
                "storage.googleapis.com","ycb-benchmarks.s3.amazonaws.com","huggingface.co"}:
            raise ValueError(f"Unexpected source {key}")
        file = ASSETS/name
        if file.is_file():
            data = file.read_bytes()
        elif fetch:
            with urlopen(item["url"], timeout=80) as response:
                data = response.read(int(item["size"])+1)
        else:
            raise FileNotFoundError(f"Missing {file}. Use --fetch to download missing files")
        if len(data)!=item["size"] or hashlib.sha256(data).hexdigest()!=item["sha256"]:
            raise ValueError(f"Input mismatch: {key}. Existing files are left unchanged")
        if not file.exists():
            with file.open("xb") as stream:
                stream.write(data)
        print(key,len(data),"OK")


if __name__=="__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--fetch",action="store_true")
    main(ap.parse_args().fetch)
