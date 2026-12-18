import logging
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))

import pandas as pd

from src.config import TARGET_COL, PathConfig
from src.data_cleaning import clean_dataset
from src.data_setup import load_all_datasets
from src.feature_engineering import add_features


def main():
    logging.basicConfig(
        level=logging.INFO,
        format="%(levelname)s %(name)s: %(message)s",
    )

    paths = PathConfig()
    paths.make_dirs()

    raw_datasets = load_all_datasets(paths)

    if not raw_datasets:
        logging.error(
            "No raw datasets found. Add UCI/Kaggle/NHANES CSV files to data/raw."
        )
        return

    summary = []

    for name, df in raw_datasets.items():
        try:
            cleaned = clean_dataset(df, dataset_name=name)
            featured = add_features(cleaned)

            if TARGET_COL not in featured.columns:
                logging.warning(f"{name}: target column missing; skipped.")
                continue

            featured["dataset"] = name

            out_path = paths.processed / f"{name}_processed.csv"
            featured.to_csv(out_path, index=False)

            counts = featured[TARGET_COL].value_counts().to_dict()

            logging.info(
                f"{name}: saved {out_path}, shape={featured.shape}, target={counts}"
            )

            summary.append(
                {
                    "dataset": name,
                    "rows": featured.shape[0],
                    "columns": featured.shape[1],
                    "positive": counts.get(1, 0),
                    "negative": counts.get(0, 0),
                }
            )

        except Exception:
            logging.exception(f"Failed processing {name}")

    pd.DataFrame(summary).to_csv(
        paths.processed / "dataset_summary.csv",
        index=False,
    )


if __name__ == "__main__":
    main()