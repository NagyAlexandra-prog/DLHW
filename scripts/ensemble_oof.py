"""Calculate ensemble out-of-fold RMSE by averaging predictions from multiple experiments."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def rmse(y: np.ndarray, p: np.ndarray) -> float:
    return float(np.sqrt(np.mean((y - p) ** 2)))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folders", nargs="+", type=Path,
                    help="model folders to ensemble, e.g. models/convnext_small_bonelr03 models/convnext_small_seed123")
    args = ap.parse_args()

    all_preds = []
    for folder in args.folders:
        files = sorted(folder.glob("*_val.csv"))
        if len(files) != 4:
            raise SystemExit(f"{folder}: expected 4 *_val.csv files, found {len(files)}")
        df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
        df = df.loc[df["eval_ok"] == 1].set_index("image_id")
        single_rmse = rmse(df["usability"].values, df["pred"].values)
        print(f"{folder.name}: OOF RMSE {single_rmse:.4f} on {len(df)} photographs")
        all_preds.append(df[["usability", "pred"]].rename(columns={"pred": folder.name}))

    merged = all_preds[0]
    for p in all_preds[1:]:
        merged = merged.join(p.drop(columns="usability"), how="inner")

    pred_cols = [f.name for f in args.folders]
    merged["ensemble_pred"] = merged[pred_cols].mean(axis=1)
    ensemble_rmse = rmse(merged["usability"].values, merged["ensemble_pred"].values)
    print(f"\nensemble of {len(args.folders)} models: OOF RMSE {ensemble_rmse:.4f} on {len(merged)} photographs")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
