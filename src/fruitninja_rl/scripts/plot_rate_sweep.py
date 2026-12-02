"""Plot slice rate against throw rate, from eval_test_set rate-sweep results.

  uv run python -m fruitninja_rl.scripts.plot_rate_sweep logs/rate_sweep/<run>.json
  uv run python -m fruitninja_rl.scripts.plot_rate_sweep a.json b.json --labels DR "no DR" \\
      --out logs/rate_sweep/rate_sweep.png

Reads the ``rate_<r>[_v<N>]`` suites of each JSON (eval_test_set --rates ...).
Top panel: slice rate with its 95% Wilson interval against the realized throw
rate (fruit/s, after rounding gaps to whole steps), one line per file and volley
size. Bottom panel: mean and peak fruit in the air, which shows when there are more
fruit than the policy observes (OBS_FRUITS). The shaded band is the throw-rate
range seen in training.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402

from fruitninja_common.fruit import OBS_FRUITS  # noqa: E402

# Categorical slots in fixed order: one color per file (checkpoint).
COLORS = ("#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647")
# Volley size is a second variable: marker + line style, so it is not color-only.
VOLLEY_STYLE = {1: ("o", "-"), 2: ("s", "--"), 3: ("^", ":"), 4: ("D", "-.")}
TEXT, GRID, BAND = "#333333", "#e5e5e5", "#eeeeee"


def load(path: Path) -> tuple[dict, dict[int, list[dict]]]:
  """The file's header and its rate suites by volley size, sorted by rate."""
  data = json.loads(path.read_text())
  by_volley: dict[int, list[dict]] = defaultdict(list)
  for r in data["suites"].values():
    if "rate" in r:
      by_volley[r["volley"]].append(r)
  if not by_volley:
    raise SystemExit(f"{path} has no rate_<r> suites (run eval_test_set with --rates)")
  for rows in by_volley.values():
    rows.sort(key=lambda r: r["realized_rate"])
  return data, dict(sorted(by_volley.items()))


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
  parser.add_argument("results", nargs="+", type=Path, help="eval_test_set --output JSONs")
  parser.add_argument("--labels", nargs="+", default=None, help="one per file (default: file stem)")
  parser.add_argument("--out", type=Path, default=None,
                      help="PNG path (default: next to the first file, *_rate_sweep.png)")
  parser.add_argument("--title", default="Slice rate vs. throw rate")
  args = parser.parse_args()
  labels = args.labels or [p.stem for p in args.results]
  if len(labels) != len(args.results):
    raise SystemExit("--labels needs one label per results file")
  if len(args.results) > len(COLORS):
    raise SystemExit(f"at most {len(COLORS)} files per plot")
  out = args.out or args.results[0].with_name(args.results[0].stem + "_rate_sweep.png")

  plt.rcParams.update({"font.size": 10, "text.color": TEXT, "axes.labelcolor": TEXT,
                       "xtick.color": TEXT, "ytick.color": TEXT})
  fig, (ax, ax_air) = plt.subplots(
    2, 1, figsize=(9, 6.5), sharex=True, gridspec_kw={"height_ratios": [3, 1.4]}
  )
  train_lo = train_hi = None
  for color, label, path in zip(COLORS, labels, args.results):
    data, by_volley = load(path)
    train_lo, train_hi = data.get("training_rate_range", (train_lo, train_hi))
    for volley, rows in by_volley.items():
      marker, ls = VOLLEY_STYLE.get(volley, ("x", "-"))
      name = label if len(by_volley) == 1 else f"{label}, volley {volley}"
      x = [r["realized_rate"] for r in rows]
      y = [r["slice_rate"] for r in rows]
      lo = [r["ci95"][0] for r in rows]
      hi = [r["ci95"][1] for r in rows]
      ax.fill_between(x, lo, hi, color=color, alpha=0.15, linewidth=0)
      ax.plot(x, y, color=color, ls=ls, lw=2, marker=marker, ms=6,
              markeredgecolor="white", markeredgewidth=1, label=name)
      ax_air.plot(x, [r["mean_in_air"] for r in rows], color=color, ls=ls, lw=2, marker=marker,
                  ms=5, markeredgecolor="white", markeredgewidth=1)
      ax_air.plot(x, [r["peak_in_air"] for r in rows], color=color, ls=ls, lw=1, alpha=0.5)
      skipped = sum(r["skipped"] for r in rows)
      if skipped:
        print(f"[WARN] {name}: {skipped} throws were skipped (pool full); x overstates the rate")

  for a in (ax, ax_air):
    if train_lo is not None:
      a.axvspan(train_lo, train_hi, color=BAND, zorder=0)
    a.grid(color=GRID, lw=0.8)
    a.set_axisbelow(True)
    for side in ("top", "right"):
      a.spines[side].set_visible(False)
  if train_lo is not None:
    ax.text((train_lo + train_hi) / 2, 1.06, "training range", ha="center", va="bottom",
            fontsize=9, color="#777777")
  ax.set_ylim(0, 1.05)
  ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
  ax.set_ylabel("Slice rate (sliced / landed)")
  ax.set_title(args.title, loc="left", pad=18)
  ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(1.01, 1.0))

  ax_air.axhline(OBS_FRUITS, color="#777777", lw=1, ls="--")
  ax_air.text(ax_air.get_xlim()[1], OBS_FRUITS, f" policy observes {OBS_FRUITS}",
              va="bottom", ha="right", fontsize=8, color="#777777")
  ax_air.set_ylabel("Fruit in air\n(mean; thin = peak)")
  ax_air.set_xlabel("Throw rate (fruit / s)")
  ax_air.set_ylim(bottom=0)

  fig.tight_layout()
  out.parent.mkdir(parents=True, exist_ok=True)
  fig.savefig(out, dpi=200)
  print(f"[INFO] wrote {out}")


if __name__ == "__main__":
  main()
