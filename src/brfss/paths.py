"""Project folders, resolved from the repository root so notebooks work from any directory."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT / "data" / "raw"              # LLCP2025.XPT (downloaded, never committed)
PROCESSED_DIR = ROOT / "data" / "processed"  # cleaned train/test CSVs (generated)
OUTPUT_DIR = ROOT / "outputs"                # figures and result JSON per notebook (generated)


def output_dir(name: str) -> Path:
    """Return outputs/<name>, creating it if needed."""
    path = OUTPUT_DIR / name
    path.mkdir(parents=True, exist_ok=True)
    return path
