"""Calculate pooled out-of-fold RMSE for one experiment."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def rmse(table: pd.DataFrame) -> float:
    return float(np.sqrt(np.mean((table["pred"] - table["usability"]) ** 2)))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folder", type=Path, help="experiment folder, for example models/reference")
    args = ap.parse_args()

    files = sorted(args.folder.glob("*_val.csv"))
    if len(files) != 4:
        raise SystemExit(f"{args.folder}: expected exactly 4 *_val.csv files, found {len(files)}")

    tables = []
    for path in files:
        table = pd.read_csv(path)
        required = {"usability", "pred", "eval_ok"}
        missing = required - set(table.columns)
        if missing:
            raise SystemExit(f"{path}: missing columns: {', '.join(sorted(missing))}")
        table = table.loc[table["eval_ok"] == 1, ["usability", "pred"]]
        tables.append(table)
        print(f"{path.name}: RMSE {rmse(table):.4f} on {len(table)}")

    pooled = pd.concat(tables, ignore_index=True)
    print(f"out-of-fold RMSE {rmse(pooled):.4f} on {len(pooled)} photographs")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
