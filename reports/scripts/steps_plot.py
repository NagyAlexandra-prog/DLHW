"""Plot the experiment log: out-of-fold RMSE of every step in EXPERIMENTS.md.

    .venv/bin/python reports/scripts/steps_plot.py --out reports/steps

Kept steps ("yes") form the chain; steps marked "no" hang off the step they were tried on.
Step 0 has no number of its own in the log (the row is empty), so the README's reference
out-of-fold RMSE is used and drawn in italics, to show that it is quoted, not measured here.
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

README_REFERENCE_OOF = 0.194   # README, "4-fold CV by group_strict" column, the reference (small CNN)

LABELS = {
    "0": "0  small CNN\n(reference)",
    "1": "1  ResNet-18",
    "2": "2  backbone\nlr 0.3",
    "3": "3  ConvNeXt-T",
    "4": "4  ConvNeXt-S",
    "5": "5  3-seed\nensemble",
    "6": "6  + MUSIQ",
}
FAILED = {
    "0.1": "lr 1e-3",
    "0.2": "16 epochs",
    "2.1": "bb lr 0.1",
    "2.2": "dropout 0.3",
    "3.1": "wd 0.05",
    "3.2": "bb lr 0.5",
}


def read_log(path: Path) -> list[tuple[str, float | None, bool]]:
    rows = []
    for line in path.read_text().splitlines():
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cells) < 9 or not re.fullmatch(r"\d+(\.\d+)?", cells[0]):
            continue
        oof, kept = cells[-2], cells[-1].lower()
        try:
            value = float(oof)
        except ValueError:
            value = None
        rows.append((cells[0], value, kept.startswith("yes")))
    return rows


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--log", type=Path, default=Path("EXPERIMENTS.md"))
    ap.add_argument("--out", type=Path, default=Path("reports/steps"))
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)

    rows = read_log(a.log)
    chain: dict[str, float] = {"0": README_REFERENCE_OOF}
    failed: list[tuple[str, float, str]] = []     # (id, value, parent id)
    last_kept = "0"
    for sid, value, kept in rows:
        if sid == "0":
            continue
        if value is None:
            continue
        if kept and "." not in sid:
            chain[sid] = value
            last_kept = sid
        elif not kept:
            parent = sid.split(".")[0]
            failed.append((sid, value, parent))

    xs = list(range(len(chain)))
    ids = list(chain)
    ys = [chain[i] for i in ids]
    pos = dict(zip(ids, xs))

    fig, ax = plt.subplots(figsize=(12, 5.2))
    ax.plot(xs, ys, "-o", color="#1f77b4", lw=2.5, ms=8, zorder=3, label="kept step (OOF RMSE fell)")
    for x, y in zip(xs, ys):
        ax.annotate(f"{y:.4f}", (x, y), textcoords="offset points", xytext=(0, 11), ha="center", fontsize=9.5)

    # failed attempts: grey crosses to the right of the step they were tried on, labels above
    seen: dict[str, int] = {}
    for sid, value, parent in failed:
        k = seen.get(parent, 0)
        seen[parent] = k + 1
        x = pos[parent] + 0.3 + 0.42 * k
        ax.plot([pos[parent], x], [chain[parent], value], color="grey", lw=0.8, ls=":", zorder=1)
        ax.plot(x, value, "x", color="grey", ms=8, mew=2, zorder=2)
        ax.annotate(f"{FAILED.get(sid, sid)}\n{value:.4f}", (x, value), textcoords="offset points",
                    xytext=(0, 7), ha="center", va="bottom", fontsize=7.5, color="dimgrey")
    ax.plot([], [], "x", color="grey", mew=2, label="tried, did not help")

    # the README reference, quoted not measured: italic, at the right edge, clear of the data
    ax.axhline(README_REFERENCE_OOF, color="#d62728", ls="--", lw=1, zorder=0)
    ax.text(len(xs) - 0.55, README_REFERENCE_OOF + 0.0015,
            f"README reference, out-of-fold {README_REFERENCE_OOF}",
            ha="right", va="bottom", fontsize=9.5, color="#d62728", style="italic")

    ax.set_xlim(-0.4, len(xs) - 0.45)
    ax.set_xticks(xs)
    ax.set_xticklabels([LABELS.get(i, i) for i in ids], fontsize=9)
    ax.set_ylabel("out-of-fold RMSE (4 group_strict folds)")
    ax.set_title(f"From the reference ({ys[0]:.3f}) to the final ensemble ({ys[-1]:.4f}): "
                 f"{(1 - ys[-1] / ys[0]):.0%} lower")
    ax.set_ylim(min(ys) - 0.012, max(ys) + 0.016)
    ax.grid(axis="y", alpha=0.3)
    ax.legend(loc="upper right", bbox_to_anchor=(1.0, 0.8))
    fig.tight_layout()
    fig.savefig(a.out / "steps.png", dpi=140)
    print(f"{a.out / 'steps.png'}: chain {dict(zip(ids, ys))}, failed {[f[0] for f in failed]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
