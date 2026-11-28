"""Locate or download the public shrimp dataset and verify it against its own manifest.

The dataset is NOT stored in this repository. This script puts it in ``data/release/``.

Usage
-----
    python scripts/get_data.py --zip path/to/release.zip   # local copy
    python scripts/get_data.py --dir path/to/extracted_release              # already extracted
    python scripts/get_data.py                                              # download from Mendeley Data

Dataset: Mendeley Data, DOI 10.17632/n244f3kyd3 (version 1), CC BY 4.0.
Every file listed in the release's ``checksums.sha256`` is checked; the script stops if any differs.
"""
from __future__ import annotations

import argparse
import hashlib
import shutil
import sys
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / "data" / "release"
DOI = "10.17632/n244f3kyd3"
# Public bulk-download endpoint of Mendeley Data for version 1 of the dataset.
MENDELEY_ZIP = "https://data.mendeley.com/public-api/zip/n244f3kyd3/download/1"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def find_release_root(base: Path) -> Path:
    hits = sorted(base.rglob("checksums.sha256"))
    if not hits:
        sys.exit(f"No checksums.sha256 found under {base}")
    return hits[0].parent


def verify(root: Path) -> int:
    lines = (root / "checksums.sha256").read_text(encoding="utf-8").splitlines()
    bad = 0
    for line in lines:
        if not line.strip():
            continue
        digest, name = line.split(maxsplit=1)
        name = name.lstrip("*").strip()
        p = root / name
        if not p.exists() or sha256(p) != digest:
            print(f"MISMATCH: {name}")
            bad += 1
    print(f"checked {len(lines)} files against checksums.sha256: {len(lines) - bad} OK, {bad} bad")
    return bad


def extract(zip_path: Path, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path) as z:
        for m in z.infolist():
            target = (out / m.filename).resolve()
            if not str(target).startswith(str(out.resolve())):
                sys.exit(f"Unsafe path in zip: {m.filename}")
        z.extractall(out)
    # Mendeley wraps files in nested zips sometimes; unpack one level if needed.
    for inner in list(out.rglob("*.zip")):
        with zipfile.ZipFile(inner) as z:
            z.extractall(inner.parent)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--zip", type=Path, help="local copy of the release zip")
    ap.add_argument("--dir", type=Path, help="local extracted copy of the release")
    ap.add_argument("--force", action="store_true", help="re-create data/release")
    args = ap.parse_args()

    if DEST.exists() and not args.force:
        root = find_release_root(DEST)
        if verify(root) == 0:
            print(f"Dataset ready at {root}")
            return
        print("Existing copy failed verification; re-creating it.")
    if DEST.exists():
        shutil.rmtree(DEST)
    DEST.mkdir(parents=True)

    if args.dir:
        shutil.copytree(find_release_root(args.dir), DEST / "release_copy")
    else:
        zip_path = args.zip
        if zip_path is None:
            zip_path = ROOT / "data" / "download.zip"
            print(f"Downloading DOI {DOI} from {MENDELEY_ZIP} ...")
            urllib.request.urlretrieve(MENDELEY_ZIP, zip_path)
        extract(zip_path, DEST)

    root = find_release_root(DEST)
    if verify(root) != 0:
        sys.exit("Verification failed: do not use this copy.")
    print(f"Dataset ready at {root}")


if __name__ == "__main__":
    main()
