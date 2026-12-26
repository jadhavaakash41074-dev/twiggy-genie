"""Download and extract the Twiggy Genie dataset zip into backend/app/seed/data/.

Usage:
  python backend/scripts/download_dataset.py
  # optional overrides:
  python backend/scripts/download_dataset.py --url <custom-dataset-zip-url>
  DATASET_URL=<url> python backend/scripts/download_dataset.py

Dataset files are gitignored and must not be committed.
"""

from __future__ import annotations

import argparse
import io
import os
import sys
import zipfile
from pathlib import Path

import httpx

DEFAULT_DATASET_URL = (
    "https://d2ufls9ug2ki79.cloudfront.net/uploaded/1797832421911-twiggy_genie_v1.zip"
)
TARGET_DIR = Path(__file__).resolve().parent.parent / "app" / "seed" / "data"


def _safe_extract_zip(zip_bytes: bytes, dest_dir: Path) -> list[str]:
    dest_root = dest_dir.resolve()
    dest_root.mkdir(parents=True, exist_ok=True)
    extracted: list[str] = []
    with zipfile.ZipFile(io.BytesIO(zip_bytes)) as zf:
        for member in zf.infolist():
            member_path = (dest_root / member.filename).resolve()
            if not member_path.is_relative_to(dest_root):
                raise ValueError(f"Blocked unsafe zip path: {member.filename}")
        zf.extractall(dest_root)
        extracted = zf.namelist()
    return extracted


def main() -> int:
    parser = argparse.ArgumentParser(description="Download Twiggy Genie dataset zip.")
    parser.add_argument(
        "--url",
        default=os.environ.get("DATASET_URL", "").strip() or DEFAULT_DATASET_URL,
        help="Dataset zip URL override (defaults to Twiggy Genie v1 dataset URL; or set DATASET_URL env var).",
    )
    parser.add_argument(
        "--output-dir",
        default=str(TARGET_DIR),
        help="Target extraction directory (default: backend/app/seed/data).",
    )
    args = parser.parse_args()

    if not args.url:
        print(
            "ERROR: Pass --url <dataset-zip-url> or set DATASET_URL in your environment.",
            file=sys.stderr,
        )
        return 1

    print(f"Downloading dataset to {args.output_dir}...")
    with httpx.Client(timeout=60.0, follow_redirects=True) as client:
        resp = client.get(args.url)
        resp.raise_for_status()
        zip_bytes = resp.content

    extracted = _safe_extract_zip(zip_bytes, Path(args.output_dir))
    print(f"Extracted {len(extracted)} entries into {args.output_dir}.")
    print("Next step: cd backend && .\\.venv\\Scripts\\python.exe -m app.seed.load_dataset")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
