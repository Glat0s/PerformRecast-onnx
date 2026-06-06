#!/usr/bin/env python3
# coding: utf-8
"""Download every pretrained checkpoint required by PerformRecast from Google
Drive.

This is a Python port of ``scripts/download_weights.sh`` so the project can be
bootstrapped on Windows (or any platform) without a bash shell.  Behaviour is
identical to the shell version:

  * The destination directory can be overridden via the
    ``PERFORMRECAST_PRETRAINED`` environment variable; otherwise weights are
    saved under ``<repo_root>/pretrained_weights/``.
  * The script is idempotent: files that already exist (and are non-empty) are
    skipped, so re-running after a partial download is safe.
  * ``gdown`` is used for the actual transfers and is auto-installed into the
    active interpreter if it is missing.

Usage:
    python scripts/download_weights.py
    python scripts/download_weights.py --dest D:/some/other/dir
"""
import argparse
import os
import subprocess
import sys
import zipfile
from pathlib import Path

# --- Paths ----------------------------------------------------------------
SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent

# --- File table -----------------------------------------------------------
# Each entry: (relative-path-under-DEST, google-drive-file-id, human-name)
FILES = [
    ("performrecast/appearance_feature_extractor.pth",
     "1YnmRePhPjtKY3Us8C0Mg-VInGVSVepB5", "Appearance feature extractor (F)"),
    ("performrecast/motion_extractor.pth",
     "1VhcFZrTCpJvSpSuGVSPo3bH4XsGVw5oj", "Motion extractor (M)"),
    ("performrecast/spade_generator.pth",
     "1G6NKloq29ULCQeJAw-4qvH0nA-5oj6-T", "SPADE generator (G)"),
    ("performrecast/warping_module.pth",
     "1Pvh8foijP1jHwQxnP-676UZH86krdyOK", "Warping module (W)"),
    ("vit_base_patch16_224.dino/pytorch_model.bin",
     "1L3HuaJNhd4fZ2E5SO2ZNxmwXpYmtXav0", "DINO ViT-B/16 backbone (used inside F)"),
    ("landmark.onnx",
     "1CjnT5pT1dKIE2SYuizBlhRge2fTohA4w", "LivePortrait 203-pt landmark refiner"),
]

# InsightFace buffalo_l (face detector + 106-pt landmark); shipped as one zip.
BUFFALO_ID = "1U6Tgh4Rshhr-vbedvkEr2i4J_yN-C7u9"


def ensure_gdown():
    """Import gdown, installing it into the active interpreter if needed."""
    try:
        import gdown  # noqa: F401
        return
    except ImportError:
        pass
    print("Installing gdown into the active Python environment ...")
    # Prefer uv if available (this repo uses a uv-managed venv); fall back to
    # pip, then to `python -m pip` as a last resort.
    for cmd in (["uv", "pip", "install", "-U", "gdown"],
                [sys.executable, "-m", "pip", "install", "-U", "gdown"]):
        try:
            subprocess.run(cmd, check=True)
            break
        except (subprocess.CalledProcessError, FileNotFoundError):
            continue
    import gdown  # noqa: F401  (raises if installation truly failed)


def gdown_download(file_id: str, out_path: Path):
    """Download a single Google Drive file id to ``out_path`` via gdown.

    We pass a full ``uc?id=...`` URL, accepted by every gdown release we care
    about; gdown 6.x performs the virus-scan-page bypass automatically.
    """
    import gdown
    out_path.parent.mkdir(parents=True, exist_ok=True)
    url = f"https://drive.google.com/uc?id={file_id}"
    gdown.download(url, str(out_path), quiet=False)


def download_buffalo(dest: Path):
    """Download + extract InsightFace buffalo_l into
    ``<dest>/insightface/models/buffalo_l/``."""
    buffalo_dir = dest / "insightface" / "models" / "buffalo_l"
    buffalo_zip = dest / "insightface" / "models" / "buffalo_l.zip"
    sentinel = buffalo_dir / "det_10g.onnx"

    if sentinel.exists() and sentinel.stat().st_size > 0:
        print("[skip] insightface/models/buffalo_l/ already exists")
        return

    if not (buffalo_zip.exists() and buffalo_zip.stat().st_size > 0):
        print("[get ] buffalo_l.zip (InsightFace face detector + 106-pt landmark)")
        gdown_download(BUFFALO_ID, buffalo_zip)

    extract_dir = buffalo_zip.parent
    print(f"[unzip] buffalo_l.zip -> {extract_dir}")
    with zipfile.ZipFile(buffalo_zip) as z:
        nested = any(n.startswith("buffalo_l/") for n in z.namelist())
        target = extract_dir if nested else buffalo_dir
        target.mkdir(parents=True, exist_ok=True)
        z.extractall(target)

    buffalo_zip.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(
        description="Download PerformRecast pretrained weights from Google Drive.")
    parser.add_argument(
        "--dest", default=os.environ.get("PERFORMRECAST_PRETRAINED",
                                         str(REPO_ROOT / "pretrained_weights")),
        help="Destination directory for the weights "
             "(default: $PERFORMRECAST_PRETRAINED or <repo_root>/pretrained_weights).")
    args = parser.parse_args()

    dest = Path(args.dest).resolve()
    (dest / "performrecast").mkdir(parents=True, exist_ok=True)

    ensure_gdown()

    # --- Download loop ----------------------------------------------------
    for rel_path, file_id, human in FILES:
        abs_path = dest / rel_path
        if abs_path.exists() and abs_path.stat().st_size > 0:
            print(f"[skip] {rel_path} already exists ({human})")
            continue
        print(f"[get ] {rel_path} ({human})")
        gdown_download(file_id, abs_path)

    download_buffalo(dest)

    # --- Verification -----------------------------------------------------
    print("\nVerifying download ...")
    missing = 0
    for rel_path, _file_id, _human in FILES:
        p = dest / rel_path
        if not (p.exists() and p.stat().st_size > 0):
            print(f"[MISSING] {p}")
            missing += 1

    sentinel = dest / "insightface" / "models" / "buffalo_l" / "det_10g.onnx"
    if not (sentinel.exists() and sentinel.stat().st_size > 0):
        print(f"[MISSING] {sentinel}")
        missing += 1

    if missing:
        print(f"\n{missing} file(s) failed to download. Re-run this script to retry.",
              file=sys.stderr)
        sys.exit(1)

    print(f"\nAll weights downloaded to:\n  {dest}\n")
    print("Layout:")
    for p in sorted(dest.rglob("*")):
        if p.is_file() and len(p.relative_to(dest).parts) <= 3:
            print(f"  {p.relative_to(dest).as_posix()}")


if __name__ == "__main__":
    main()
