"""Recompute every number used in the presentation from the raw files, independently of the other scripts.

    .venv/bin/python reports/scripts/verify_numbers.py > reports/verify/verify_numbers.txt

Reads only data/raw/train.csv and models/*/*_val.csv (the held-out predictions of the 4 folds).
Steps 1-3.2 of EXPERIMENTS.md (ResNet-18, ConvNeXt-T) have no *_val.csv in the repository, so their
numbers can only be quoted from the log, not recomputed here.
"""
from __future__ import annotations

import glob
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
rmse = lambda a, b: float(np.sqrt(np.mean((np.asarray(a) - np.asarray(b)) ** 2)))   # noqa: E731


def load(folder: str) -> pd.DataFrame:
    parts = []
    for f in sorted(glob.glob(str(ROOT / "models" / folder / "*_val.csv"))):
        parts.append(pd.read_csv(f).assign(fold=int(Path(f).name.split("_fold")[1][0])))
    df = pd.concat(parts)
    return df[df.eval_ok == 1].set_index("image_id")


def section(title: str) -> None:
    print(f"\n=== {title}")


tr = pd.read_csv(ROOT / "data/raw/train.csv")
ok = tr[tr.eval_ok == 1]

section("data")
print(f"train rows {len(tr)}, eval_ok {len(ok)} (excluded {len(tr) - len(ok)})")
print(f"pages {tr.page_id.nunique()}, layouts {tr.layout_id.nunique()}, photographers {tr.photographer.nunique()}, "
      f"group_strict units {tr.group_strict.nunique()}")
print(f"mean usability: all rows {tr.usability.mean():.4f}, eval_ok {ok.usability.mean():.4f}")
print(f"constant prediction (mean) RMSE on eval_ok: {ok.usability.std(ddof=0):.4f}")
print(f"usability == 1 - cer, max abs diff {np.abs(tr.usability - (1 - tr.cer)).max():.2e}")
print("photographs per family (eval_ok):", ok.family.value_counts().to_dict())

section("single models: out-of-fold RMSE (4 folds pooled, eval_ok) and per fold")
names = ["convnext_small_bonelr03", "convnext_small_seed123", "convnext_small_seed7", "musiq"]
extra = ["epoch16", "lr1e-3"]
M = {n: load(n) for n in names + extra}
for n, d in M.items():
    per = [round(rmse(g.pred, g.usability), 4) for _, g in d.groupby("fold")]
    print(f"{n:28s} oof {rmse(d.pred, d.usability):.4f}  folds {per}  n={len(d)}")

section("ensembles")
base = M[names[0]][["usability", "family", "fold"]].copy()
P = pd.concat([M[n].pred.rename(n) for n in names], axis=1)
base["ens3"] = P[names[:3]].mean(axis=1)
base["ens"] = P.mean(axis=1)
base["std"] = P.std(axis=1, ddof=0)
print(f"3 seeds  {rmse(base.ens3, base.usability):.4f}")
print(f"3 seeds + MUSIQ  {rmse(base.ens, base.usability):.4f}  per fold "
      f"{[round(rmse(g.ens, g.usability), 4) for _, g in base.groupby('fold')]}")
print("seed spread (3 ConvNeXt-S OOF):", [round(rmse(M[n].pred, M[n].usability), 4) for n in names[:3]])
R = pd.concat([(M[n].pred - M[n].usability).rename(n) for n in names], axis=1)
print("correlation of errors (prediction - label):")
print(R.corr().round(3).to_string())

section("folds: do units share a fold?")
f = base.join(tr.set_index("image_id")[["page_id", "layout_id", "photographer", "group_strict"]])
for col in ["page_id", "layout_id", "group_strict", "photographer"]:
    multi = int((f.groupby(col).fold.nunique() > 1).sum())
    print(f"{col}: {f[col].nunique()} units, {multi} appear in more than one fold")
print("fold sizes (eval_ok):", f.fold.value_counts().sort_index().to_dict())

section("error concentration (ensemble)")
se = ((base.ens - base.usability) ** 2).sort_values(ascending=False)
for p in (0.01, 0.05, 0.10, 0.20):
    k = int(np.ceil(p * len(se)))
    print(f"worst {p:.0%} ({k} photographs): {se.iloc[:k].sum() / se.sum():.1%} of the squared error")
k = int(np.ceil(0.01 * len(se)))
print(f"RMSE without the worst 1% ({k} photographs): {np.sqrt(se.iloc[k:].mean()):.4f}")

section("error by slice (ensemble)")
d = base.join(tr.set_index("image_id")[["lang", "font", "size_pt", "layout_id"]])
d["err"] = d.ens - d.usability
for col in ["family", "lang", "size_pt", "font"]:
    g = d.groupby(col).err.agg(n="size", rmse=lambda s: np.sqrt((s**2).mean()), bias="mean")
    print(f"-- {col}"); print(g.round(4).to_string())
g = d.groupby("layout_id").agg(n=("err", "size"), size_pt=("size_pt", "first"), n_sizes=("size_pt", "nunique"),
                               rmse=("err", lambda s: np.sqrt((s**2).mean())), bias=("err", "mean"))
print("-- worst 5 layouts"); print(g.sort_values("rmse", ascending=False).head(5).round(3).to_string())
print("every layout has exactly one font size:", bool((g.n_sizes == 1).all()))
print("layouts per font size:", d.groupby("size_pt").layout_id.nunique().to_dict())

section("retake decision (true retake: usability < 0.6)")
y, e, fo = d.usability.to_numpy(), d.ens.to_numpy(), d.fold.to_numpy()
truth = y < 0.6
print(f"true retake: {truth.sum()} of {len(y)} ({truth.mean():.1%})")


def prf(mask, t):
    flag, tru = (e < t) & mask, truth & mask
    tp = (flag & tru).sum()
    p, r = tp / max(flag.sum(), 1), tp / max(tru.sum(), 1)
    return p, r, 2 * p * r / max(p + r, 1e-9), flag.sum() / max(mask.sum(), 1)


ts = np.linspace(0.3, 0.95, 131)
allm = np.ones(len(y), bool)
best = ts[np.argmax([prf(allm, t)[2] for t in ts])]
print(f"in-sample best F1: t={best:.3f}  P/R/F1/retake-rate = " + "/".join(f"{v:.3f}" for v in prf(allm, best)))
t90 = min(t for t in ts if prf(allm, t)[1] >= 0.9)
print(f"recall >= 0.9:     t={t90:.3f}  P/R/F1/retake-rate = " + "/".join(f"{v:.3f}" for v in prf(allm, t90)))
print("threshold chosen on half of the folds, measured on the other half:")
for A, B in [([0, 1], [2, 3]), ([2, 3], [0, 1])]:
    ma, mb = np.isin(fo, A), np.isin(fo, B)
    t = ts[np.argmax([prf(ma, x)[2] for x in ts])]
    print(f"  chosen on {A}: t={t:.3f} -> measured on {B}: P/R/F1 = " + "/".join(f"{v:.3f}" for v in prf(mb, t)[:3]))
flags = np.zeros(len(y), bool)
for k in range(4):
    t = ts[np.argmax([prf(fo != k, x)[2] for x in ts])]
    flags |= (e < t) & (fo == k)
    print(f"  leave fold {k} out: t={t:.3f}, F1 on fold {k} = {prf(fo == k, t)[2]:.3f}")
tp = (flags & truth).sum()
print(f"  pooled leave-one-fold-out: P {tp / flags.sum():.3f}  R {tp / truth.sum():.3f}  F1 {2 * tp / (flags.sum() + truth.sum()):.3f}")

section("uncertainty = std of the 4 models")
err = np.abs(e - y)
rho = pd.Series(base["std"].to_numpy()).rank().corr(pd.Series(err).rank())
print(f"Spearman(std, |error|) = {rho:.3f}; std median {base['std'].median():.4f}, 80th percentile {base['std'].quantile(.8):.4f}")
q = pd.qcut(base["std"], 5, labels=False)
print("RMSE by std quintile:", [round(rmse(e[q == i], y[q == i]), 4) for i in range(5)])
print("the three photographs of the explain figures:")
print(base.loc[["ph_2a4c843d", "ph_9a4cc1c1", "ph_200399e2"], ["usability", "ens", "std"]].round(3).to_string())
