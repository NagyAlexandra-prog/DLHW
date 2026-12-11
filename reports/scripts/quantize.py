"""Post-training compression on the CPU: size, speed and accuracy of fp32, bf16 and int8 weights.

    PYTHONPATH=. .venv/bin/python reports/scripts/quantize.py models/convnext_small_bonelr03/convnext_small_768_fold0_seed42.pt \
        --fold 0 --n 120 --out reports/quantize

The checkpoint of fold k is tested on a random sample of fold k's own held-out
photographs, so every prediction is one the model made without having seen the page.

Variants (no retraining, nothing but a conversion of the trained weights):
  fp32          the trained model as it is
  bf16          the weights and the arithmetic in bfloat16
  int8-linear   dynamic int8 for the Linear layers (the MLPs of the ConvNeXt blocks); the
                convolutions stay fp32, so this is a partial compression

For each: size of the state dict, milliseconds per photograph (batch 1, CPU), RMSE against
the label, RMSE against the fp32 prediction (how far the conversion moved the model), and
how many retake decisions (prediction < --retake-t) flip relative to fp32.
"""
from __future__ import annotations

import argparse
import copy
import io
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.data import Photos, assign_folds, cache_path, train_table
from src.loss import to_prediction
from src.model import load_checkpoint


def size_mb(model: torch.nn.Module) -> float:
    buf = io.BytesIO()
    torch.save(model.state_dict(), buf)
    return buf.getbuffer().nbytes / 1e6


@torch.inference_mode()
def run(model: torch.nn.Module, xs: list[torch.Tensor], dtype: torch.dtype | None) -> tuple[np.ndarray, float]:
    """Predict every photograph on its own; only the network is timed, not the image loading."""
    preds, total = [], 0.0
    model(xs[0].to(dtype) if dtype is not None else xs[0])      # warm-up, not timed
    for x in xs:
        if dtype is not None:
            x = x.to(dtype)
        t0 = time.perf_counter()
        out = model(x)
        total += time.perf_counter() - t0
        preds.append(float(to_prediction(out)))
    return np.array(preds), total / len(xs) * 1000


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("checkpoint", type=Path)
    ap.add_argument("--fold", type=int, required=True)
    ap.add_argument("--n", type=int, default=120, help="photographs sampled from the held-out fold")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--retake-t", type=float, default=0.595)
    ap.add_argument("--out", type=Path, default=Path("reports/quantize"))
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    a.out.mkdir(parents=True, exist_ok=True)

    model, cfg = load_checkpoint(a.checkpoint)
    model.eval()
    df = train_table(cfg)
    df["fold"] = assign_folds(df, cfg["split"]["column"], cfg["split"]["n_folds"])
    df = df[(df["fold"] == a.fold) & (df["eval_ok"] == 1)]
    df = df.sample(n=min(a.n, len(df)), random_state=0).reset_index(drop=True)
    paths = [cache_path(cfg, "train", i) for i in df["image_id"]]
    ds = Photos(paths, size=cfg["data"]["image_size"])
    xs = [ds[i][0].unsqueeze(0) for i in range(len(ds))]
    y = df["usability"].to_numpy()
    print(f"{a.checkpoint.name}: {len(df)} photographs of fold {a.fold}, {a.threads} threads")

    variants = {
        "fp32": (model, None),
        "bf16": (copy.deepcopy(model).to(torch.bfloat16), torch.bfloat16),
        "int8-linear": (torch.ao.quantization.quantize_dynamic(copy.deepcopy(model), {torch.nn.Linear}, dtype=torch.qint8), None),
    }
    rows, ref = [], None
    for name, (m, dtype) in variants.items():
        p, ms = run(m, xs, dtype)
        if ref is None:
            ref = p
        rows.append({
            "variant": name,
            "size_MB": round(size_mb(m), 1),
            "ms_per_photo": round(ms),
            "rmse_vs_label": round(float(np.sqrt(np.mean((p - y) ** 2))), 4),
            "rmse_vs_fp32": round(float(np.sqrt(np.mean((p - ref) ** 2))), 4),
            "retake_flips": int(((p < a.retake_t) != (ref < a.retake_t)).sum()),
        })
        print(rows[-1], flush=True)

    res = pd.DataFrame(rows)
    res.to_csv(a.out / "quantize.csv", index=False)
    md = [f"# Compression of {a.checkpoint.name}", "",
          f"{len(df)} random photographs of the held-out fold {a.fold}, CPU, {a.threads} threads, batch 1.", "",
          "| variant | size (MB) | ms / photo | RMSE vs label | RMSE vs fp32 | retake flips |",
          "|---|---|---|---|---|---|"]
    for r in rows:
        md.append(f"| {r['variant']} | {r['size_MB']} | {r['ms_per_photo']} | {r['rmse_vs_label']} | "
                  f"{r['rmse_vs_fp32']} | {r['retake_flips']} / {len(df)} |")
    (a.out / "summary.md").write_text("\n".join(md) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
