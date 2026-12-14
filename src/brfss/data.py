"""Download and load the raw CDC BRFSS 2025 survey file (SAS transport format)."""
import shutil
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd

from brfss.paths import RAW_DIR

URL = "https://www.cdc.gov/brfss/annual_data/2025/files/LLCP2025XPT.zip"   # about 65 MB zipped
XPT_NAME = "LLCP2025.XPT"


def download_raw(raw_dir: Path = RAW_DIR) -> Path:
    """Download and unzip LLCP2025.XPT into raw_dir if it is not there yet. Returns its path."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    xpt = raw_dir / XPT_NAME
    if xpt.exists():
        return xpt
    zip_path = raw_dir / "LLCP2025XPT.zip"
    if not zip_path.exists():
        urllib.request.urlretrieve(URL, zip_path)
    with zipfile.ZipFile(zip_path) as z:
        member = z.namelist()[0]             # the file inside is named 'LLCP2025.XPT ' (trailing space)
        with z.open(member) as src, open(xpt, "wb") as dst:
            shutil.copyfileobj(src, dst)
    return xpt


def load_raw(raw_dir: Path = RAW_DIR) -> pd.DataFrame:
    """Return the full raw survey: 356,158 rows x 283 columns."""
    return pd.read_sas(download_raw(raw_dir), format="xport", encoding="latin-1")
