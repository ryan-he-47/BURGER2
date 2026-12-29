"""Build a local, verified sample archive without bundling third-party scan downloads."""
from hashlib import sha256
import json
from pathlib import Path
import re
from zipfile import ZIP_DEFLATED, ZipFile

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT/"output"/"BURGER2-v02.zip"
README = """# BURGER2 v0.2

[Dataset card, provenance and reproduction commands](output/v02/README.md)

[23-second simulation recording](output/v02/rigid_scans.mp4)

Local research package. The 14 LeRobot demonstrations are readable offline.
The separate scan inputs are needed only to rerun the physics or render new views.
See the dataset card before redistributing.

![Scanned objects](output/v02/surface_sheet.png)

![Geometry comparison](output/v02/diagnostics/geometry.png)
"""


def main():
    base = ROOT/"output"/"v02"
    pilot = ROOT/"pilot"
    report = json.loads((base/"index.json").read_text(encoding="utf8"))
    training = json.loads((base/"training"/"verified.json").read_text(encoding="utf8"))
    assert training["replay_from_decoded_actions"] and training["all_decoded_rgb_hashes_match"]
    assert training["first_rgb_and_state_identical_within_pair"]
    assert [e["id"] for e in training["checked"]]==[e["id"] for e in report["episodes"]]
    assert sum(e["frames"] for e in report["episodes"])==training["frames"]
    items = [p for p in base.rglob("*") if p.is_file() and p.name!="progress.json"]
    items += [pilot/f"{name}.py" for name in ["bundle","camera","lerobot_export","metrics",
              "observations","record","replay","robot","paths","curate","texture_screen",
              "grip_screen","check_scans","fetch_scans","package_scans"]]
    items += list(pilot.glob("scan*.py"))
    items += [p for p in (pilot/"third_party"/"panda").rglob("*") if p.is_file()]
    items += [ROOT/"assets"/"scans"/"manifest.json"]
    assert len(set(items))==len(items)
    for p in pilot.glob("*.py"):
        compile(p.read_text(encoding="utf8"), str(p), "exec")
    with ZipFile(ARCHIVE,"w",compression=ZIP_DEFLATED,compresslevel=4) as z:
        hashes = []
        for p in [None]+sorted(items):
            blob = README.encode("utf8") if p is None else p.read_bytes()
            name = "README.md" if p is None else p.relative_to(ROOT).as_posix()
            z.writestr(name,blob)
            hashes.append(sha256(blob).hexdigest()+"  "+name)
        z.writestr("SHA256SUMS","\n".join(hashes)+"\n")
    links = re.compile(r"\]\((?!https?://)([^)]+)\)")
    with ZipFile(ARCHIVE) as z:
        assert z.testzip() is None
        for row in z.read("SHA256SUMS").decode().splitlines():
            sha,path=row.split("  ",1)
            assert sha256(z.read(path)).hexdigest()==sha
        for name in z.namelist():
            if name.endswith(".md"):
                for link in links.findall(z.read(name).decode()):
                    rel=(ROOT/Path(name).parent/link).resolve().relative_to(ROOT).as_posix()
                    assert rel in z.namelist(),rel
        print(len(z.namelist()), "entries verified,", ARCHIVE.stat().st_size, "bytes")
    files = list((ROOT/"docs").glob("*.md"))+[pilot/"README.md",base/"README.md"]
    count=0
    for p in files:
        if not p.exists():
            continue
        body=p.read_text(encoding="utf8")
        assert "§" not in body and body.count(chr(96)*3)%2==0
        for link in links.findall(body):
            assert (p.parent/link.split("#")[0]).exists(),(p,link)
            count+=1
    print(count,"local references verified")


if __name__=="__main__":
    main()
