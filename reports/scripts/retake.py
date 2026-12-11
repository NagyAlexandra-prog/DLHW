"""Snap or retake: turn the out-of-fold predictions into a retake decision, and use the
disagreement of the models as an uncertainty signal. CPU only, reads the *_val.csv files.

    python reports/scripts/retake.py models/convnext_small_bonelr03 models/convnext_small_seed123 \
        models/convnext_small_seed7 models/musiq --out reports/retake

A photograph "needs a retake" when its true usability is below --retake-below (default 0.6,
i.e. more than 40 % of the characters read wrongly). The decision is: retake if the ensemble
prediction is below a threshold t. We report precision / recall / F1 over t, and compare the
best operating point with the constant baseline.

Uncertainty: the standard deviation of the models' predictions for a photograph. If it is a
useful signal, the error should be smaller on the photographs the models agree on
(risk-coverage curve), and the photographs they disagree on can be sent to a human.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402


def load(folders: list[Path]) -> pd.DataFrame:
    merged = None
    for folder in folders:
        files = sorted(folder.glob("*_val.csv"))
        if len(files) != 4:
            raise SystemExit(f"{folder}: expected 4 *_val.csv files, found {len(files)}")
        df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
        df = df[df["eval_ok"] == 1].set_index("image_id")
        part = df[["usability", "family", "pred"]].rename(columns={"pred": folder.name})
        merged = part if merged is None else merged.join(part[[folder.name]], how="inner")
    return merged


def prf(truth: np.ndarray, flag: np.ndarray) -> tuple[float, float, float]:
    tp = float((truth & flag).sum())
    p = tp / flag.sum() if flag.sum() else 0.0
    r = tp / truth.sum() if truth.sum() else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return p, r, f


def spearman(a: np.ndarray, b: np.ndarray) -> float:
    return float(pd.Series(a).rank().corr(pd.Series(b).rank()))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folders", nargs="+", type=Path)
    ap.add_argument("--out", type=Path, default=Path("reports/retake"))
    ap.add_argument("--retake-below", type=float, default=0.6)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    df = load(args.folders)
    names = [f.name for f in args.folders]
    y = df["usability"].to_numpy()
    preds = df[names].to_numpy()
    ens = preds.mean(axis=1)
    std = preds.std(axis=1)
    err = np.abs(ens - y)
    truth = y < args.retake_below
    print(f"{len(df)} photographs, {truth.mean():.1%} need a retake (usability < {args.retake_below})")

    # 1. threshold sweep
    ts = np.linspace(0.3, 0.95, 131)
    rows = []
    for t in ts:
        p, r, f = prf(truth, ens < t)
        rows.append({"threshold": t, "precision": p, "recall": r, "f1": f, "retake_rate": float((ens < t).mean())})
    sweep = pd.DataFrame(rows)
    best = sweep.loc[sweep["f1"].idxmax()]
    # baseline: retake everything (the only sensible constant decision)
    p0, r0, f0 = prf(truth, np.ones_like(truth))
    # with recall >= 90 %
    r90 = sweep[sweep["recall"] >= 0.9].sort_values("threshold").iloc[0] if (sweep["recall"] >= 0.9).any() else None
    sweep.to_csv(args.out / "retake_sweep.csv", index=False)

    # 2. uncertainty: risk-coverage
    order = np.argsort(std)
    cov = np.arange(1, len(df) + 1) / len(df)
    rmse_kept = np.sqrt(np.cumsum((ens[order] - y[order]) ** 2) / np.arange(1, len(df) + 1))
    rho = spearman(std, err)
    q = pd.qcut(std, 5, labels=False, duplicates="drop")
    qtab = pd.DataFrame({"q": q, "std": std, "err": err, "se": (ens - y) ** 2}).groupby("q").agg(
        n=("err", "size"), mean_std=("std", "mean"), mae=("err", "mean"), rmse=("se", lambda s: float(np.sqrt(s.mean()))))
    qtab.to_csv(args.out / "uncertainty_quintiles.csv")

    # 3. decision on confident photographs only, rest goes to a human
    thr = float(best["threshold"])
    keep = std <= np.quantile(std, 0.8)
    pc, rc, fc = prf(truth[keep], (ens < thr)[keep])

    # figures
    fig, ax = plt.subplots(1, 3, figsize=(17, 4.6))
    ax[0].plot(sweep["threshold"], sweep["precision"], label="precision")
    ax[0].plot(sweep["threshold"], sweep["recall"], label="recall")
    ax[0].plot(sweep["threshold"], sweep["f1"], label="F1", lw=2.5)
    ax[0].axvline(thr, color="grey", ls="--")
    ax[0].set(xlabel="retake if predicted usability < t", title=f"Retake decision (true retake: usability < {args.retake_below})")
    ax[0].legend()
    ax[1].plot(sweep["recall"], sweep["precision"])
    ax[1].scatter([best["recall"]], [best["precision"]], color="red", zorder=3, label=f"best F1 = {best['f1']:.2f}")
    ax[1].axhline(truth.mean(), color="grey", ls=":", label=f"retake everything (precision {truth.mean():.2f})")
    ax[1].set(xlabel="recall", ylabel="precision", title="Precision-recall"); ax[1].legend()
    ax[2].plot(cov, rmse_kept)
    ax[2].axhline(np.sqrt(np.mean((ens - y) ** 2)), color="grey", ls=":", label="all photographs")
    ax[2].set(xlabel="coverage (most agreeing models first)", ylabel="RMSE on kept photographs",
              title=f"Risk-coverage, Spearman(std, |err|) = {rho:.2f}")
    ax[2].legend()
    fig.tight_layout(); fig.savefig(args.out / "retake.png", dpi=130); plt.close(fig)

    md = [
        "# Retake decision and uncertainty",
        "",
        f"{len(df)} out-of-fold photographs, models: {', '.join(names)}.",
        f"True retake = usability < {args.retake_below}: {truth.sum()} photographs ({truth.mean():.1%}).",
        "",
        "## Decision: retake if ensemble prediction < t",
        "",
        "| operating point | t | precision | recall | F1 | retake rate |",
        "|---|---|---|---|---|---|",
        f"| retake everything | - | {p0:.3f} | {r0:.3f} | {f0:.3f} | 1.000 |",
        f"| best F1 | {best['threshold']:.3f} | {best['precision']:.3f} | {best['recall']:.3f} | {best['f1']:.3f} | {best['retake_rate']:.3f} |",
    ]
    if r90 is not None:
        md.append(f"| recall >= 90 % | {r90['threshold']:.3f} | {r90['precision']:.3f} | {r90['recall']:.3f} | {r90['f1']:.3f} | {r90['retake_rate']:.3f} |")
    md += [
        "",
        "## Uncertainty = standard deviation of the models' predictions",
        "",
        f"Spearman correlation of std and absolute error: {rho:.3f}.",
        "",
        "| std quintile | n | mean std | MAE | RMSE |",
        "|---|---|---|---|---|",
    ]
    for i, r in qtab.iterrows():
        md.append(f"| {int(i) + 1} | {int(r['n'])} | {r['mean_std']:.4f} | {r['mae']:.4f} | {r['rmse']:.4f} |")
    md += [
        "",
        f"Sending the 20 % most disagreed-on photographs to a human and deciding the rest at t = {thr:.3f}:",
        f"precision {pc:.3f}, recall {rc:.3f}, F1 {fc:.3f} (all photographs: {best['precision']:.3f} / {best['recall']:.3f} / {best['f1']:.3f}).",
        "",
    ]
    (args.out / "summary.md").write_text("\n".join(md))
    print("\n".join(md))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
