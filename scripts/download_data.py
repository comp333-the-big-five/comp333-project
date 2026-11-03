#!/usr/bin/env python3
"""Download the three Kaggle datasets into data/ and record checksums.

    pip install kagglehub
    python scripts/download_data.py                      # download anything missing
    python scripts/download_data.py --force              # re-download everything
    python scripts/download_data.py --verify             # only check files against checksums.sha256
    python scripts/download_data.py --update-checksums   # deliberately replace the reference checksums
    python scripts/download_data.py --purge              # delete all downloaded data (asks first)

Needs a free Kaggle account and credentials (https://www.kaggle.com/docs/api).

The first successful run writes checksums.sha256. That file is the reference every
other copy is compared against, so later runs verify against it instead of
overwriting it. Run from anywhere; paths are relative to the repo root.
Keep data/ out of git (add it to .gitignore) and commit checksums.sha256.
"""
import argparse
import hashlib
import os
import shutil
import sys
from pathlib import Path

DATASETS = {
    "autotrader_ontario": "farhanhossein/used-vehicles-for-sale",
    "carscom_usa": "taeefnajib/used-car-price-prediction-dataset",
    "craigslist_usa": "austinreese/craigslist-carstrucks-data",
}

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
CHECKSUMS = ROOT / "checksums.sha256"


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def cache_dir(slug: str) -> Path:
    """Where kagglehub keeps its own copy of a dataset."""
    cache = Path(os.environ.get("KAGGLEHUB_CACHE", Path.home() / ".cache" / "kagglehub"))
    return cache / "datasets" / slug


def csv_files():
    return sorted(DATA.rglob("*.csv"))


def rel(p: Path) -> str:
    return p.relative_to(ROOT).as_posix()


def download(name: str, slug: str, force: bool) -> None:
    dest = DATA / name
    if dest.exists() and any(dest.rglob("*.csv")) and not force:
        print(f"[skip] {name}: already in {rel(dest)} (use --force to re-download)")
        return
    import kagglehub  # imported here so --verify works without it installed

    print(f"[get]  {name}: {slug}")
    src = Path(kagglehub.dataset_download(slug))
    found = list(src.rglob("*.csv"))
    if not found:
        sys.exit(f"No CSV files found in {src} for {slug}")
    dest.mkdir(parents=True, exist_ok=True)
    for f in found:
        shutil.copy2(f, dest / f.name)
        print(f"       copied {f.name}")
    # kagglehub always downloads into its own cache; our copy in data/ makes that one redundant.
    shutil.rmtree(cache_dir(slug), ignore_errors=True)


def write_checksums() -> None:
    lines = [f"{sha256_of(p)}  {rel(p)}" for p in csv_files()]
    CHECKSUMS.write_text("\n".join(lines) + "\n")
    print(f"Wrote {rel(CHECKSUMS)} ({len(lines)} files)")


def verify() -> bool:
    ok = True
    expected = {}
    for line in CHECKSUMS.read_text().splitlines():
        if line.strip():
            digest, path = line.split(None, 1)
            expected[path.strip()] = digest
    for path, digest in expected.items():
        p = ROOT / path
        if not p.exists():
            print(f"[MISSING]  {path}")
            ok = False
        elif sha256_of(p) != digest:
            print(f"[MISMATCH] {path}")
            ok = False
        else:
            print(f"[ok]       {path}")
    return ok


def summary() -> None:
    files = csv_files()
    total = sum(p.stat().st_size for p in files)
    print(f"\n{len(files)} CSV files, {total / 1_048_576:.1f} MB total")
    for p in files:
        print(f"  {p.stat().st_size / 1_048_576:9.1f} MB  {rel(p)}")


def purge() -> None:
    """Delete downloaded data and kagglehub's cached copies. Keeps checksums.sha256."""
    targets = [DATA, ROOT / "downloads", ROOT / "db"]
    targets += [cache_dir(slug) for slug in DATASETS.values()]
    targets = [t for t in targets if t.exists()]
    if not targets:
        print("Nothing to purge.")
        return
    total = 0
    print("This will permanently delete:")
    for t in targets:
        size = sum(f.stat().st_size for f in t.rglob("*") if f.is_file())
        total += size
        print(f"  {size / 1_048_576:9.1f} MB  {t}")
    print(f"  {total / 1_048_576:9.1f} MB  total  (checksums.sha256 is kept)")
    if input("Type 'yes' to continue: ").strip().lower() != "yes":
        print("Cancelled.")
        return
    for t in targets:
        shutil.rmtree(t)
    print("Purged.")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--force", action="store_true", help="re-download even if files exist")
    ap.add_argument("--verify", action="store_true", help="only verify files against checksums.sha256")
    ap.add_argument("--update-checksums", action="store_true", help="rewrite checksums.sha256 from current files")
    ap.add_argument("--purge", action="store_true", help="delete downloaded data and cached copies (asks first)")
    args = ap.parse_args()

    if args.purge:
        purge()
        return

    if args.verify:
        if not CHECKSUMS.exists():
            sys.exit("No checksums.sha256 yet; run without --verify first.")
        sys.exit(0 if verify() else 1)

    DATA.mkdir(exist_ok=True)
    for name, slug in DATASETS.items():
        download(name, slug, args.force)

    if args.update_checksums or not CHECKSUMS.exists():
        write_checksums()
    else:
        print("\nVerifying against existing checksums.sha256 ...")
        if not verify():
            summary()
            sys.exit("Checksum mismatch. If the dataset changed upstream on purpose, rerun with --update-checksums.")
    summary()


if __name__ == "__main__":
    main()