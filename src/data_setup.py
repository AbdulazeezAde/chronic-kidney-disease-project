import logging
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd

from .config import PathConfig

logger = logging.getLogger(__name__)

UCI_DIRECT_URL = (
    "https://archive.ics.uci.edu/ml/machine-learning-databases/"
    "00336/Chronic_Kidney_Disease.csv"
)

UCI_ZIP_URL = (
    "https://archive.ics.uci.edu/static/public/336/"
    "chronic+kidney+disease.zip"
)


def _looks_like_html(path: Path) -> bool:
    try:
        text = path.read_text(errors="ignore")[:500].lower()
        return "<html" in text or "<!doctype" in text
    except Exception:
        return False


def _download(url: str, dest: Path) -> bool:
    try:
        req = urllib.request.Request(
            url,
            headers={"User-Agent": "Mozilla/5.0"},
        )
        with urllib.request.urlopen(req, timeout=60) as response:
            data = response.read()

        dest.write_bytes(data)

        if _looks_like_html(dest):
            if dest.exists():
                dest.unlink()
            return False

        return True

    except Exception as e:
        logger.warning(f"Download failed: {url} -> {e}")
        try:
            if dest.exists():
                dest.unlink()
        except Exception:
            pass
        return False


def _read_csv_any_encoding(path: Path) -> pd.DataFrame:
    for enc in ["utf-8", "utf-8-sig", "latin-1", "cp1252"]:
        try:
            return pd.read_csv(path, encoding=enc)
        except Exception:
            continue

    return pd.read_csv(path, encoding="latin-1")


def _find_first(raw_dir: Path, patterns: list[str]):
    for pattern in patterns:
        for f in sorted(raw_dir.glob(pattern)):
            if f.is_file():
                return f
    return None


def load_uci(paths: PathConfig) -> pd.DataFrame:
    raw_dir = paths.raw
    raw_dir.mkdir(parents=True, exist_ok=True)

    candidates = [
        raw_dir / "uci_ckd.csv",
        raw_dir / "Chronic_Kidney_Disease.csv",
        raw_dir / "chronic_kidney_disease.csv",
    ]

    for c in candidates:
        if c.exists():
            logger.info(f"Loading UCI CKD from local file: {c}")
            return _read_csv_any_encoding(c)

    direct_dest = raw_dir / "uci_ckd.csv"
    if _download(UCI_DIRECT_URL, direct_dest):
        logger.info(f"Downloaded UCI CKD to {direct_dest}")
        return _read_csv_any_encoding(direct_dest)

    zip_dest = raw_dir / "uci_ckd.zip"
    if _download(UCI_ZIP_URL, zip_dest):
        try:
            with zipfile.ZipFile(zip_dest) as zf:
                csv_names = [
                    n for n in zf.namelist() if n.lower().endswith(".csv")
                ]

                if not csv_names:
                    raise FileNotFoundError("No CSV found inside UCI zip file.")

                target = sorted(
                    csv_names,
                    key=lambda x: "chronic" in x.lower(),
                    reverse=True,
                )[0]

                out_path = raw_dir / Path(target).name

                with zf.open(target) as src, open(out_path, "wb") as dst:
                    dst.write(src.read())

                logger.info(f"Extracted UCI CKD to {out_path}")
                return _read_csv_any_encoding(out_path)

        except Exception as e:
            logger.warning(f"Failed to extract UCI zip: {e}")

    raise FileNotFoundError(
        "Could not load UCI CKD automatically. "
        "Please place the UCI CKD CSV at data/raw/uci_ckd.csv"
    )


def load_kaggle(paths: PathConfig):
    raw_dir = paths.raw
    raw_dir.mkdir(parents=True, exist_ok=True)

    patterns = [
        "kaggle_ckd.csv",
        "*kaggle*ckd*.csv",
        "*ckd*kaggle*.csv",
    ]

    f = _find_first(raw_dir, patterns)

    if f is None:
        logger.warning(
            "Kaggle CKD CSV not found. "
            "Save your Kaggle CKD CSV as data/raw/kaggle_ckd.csv"
        )
        return None

    logger.info(f"Loading Kaggle CKD from {f}")
    return _read_csv_any_encoding(f)


def load_nhanes(paths: PathConfig):
    raw_dir = paths.raw
    raw_dir.mkdir(parents=True, exist_ok=True)

    patterns = [
        "nhanes_ckd.csv",
        "*nhanes*.csv",
    ]

    f = _find_first(raw_dir, patterns)

    if f is None:
        logger.warning(
            "NHANES CKD CSV not found. "
            "Save processed NHANES as data/raw/nhanes_ckd.csv"
        )
        return None

    logger.info(f"Loading NHANES CKD from {f}")
    return _read_csv_any_encoding(f)


def load_all_datasets(paths: PathConfig) -> dict[str, pd.DataFrame]:
    paths.make_dirs()
    datasets = {}

    try:
        datasets["uci"] = load_uci(paths)
    except Exception as e:
        logger.warning(f"UCI CKD not loaded: {e}")

    for name, loader in [
        ("kaggle", load_kaggle),
        ("nhanes", load_nhanes),
    ]:
        try:
            df = loader(paths)
            if df is not None:
                datasets[name] = df
        except Exception as e:
            logger.warning(f"{name} dataset not loaded: {e}")

    return datasets