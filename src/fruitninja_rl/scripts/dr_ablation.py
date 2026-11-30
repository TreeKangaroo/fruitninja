"""Domain-randomization ablation: train with/without each randomization group,
then score every policy on the same fixed test set.

Rows of the final table (VARIANTS):
  none             no randomization (the unrandomized task)
  all              every group randomized
  all_minus_<g>    every group except <g> (leave one out)
Groups: latency, dynamics, fruit_size, timing, blade_speed (mdp/domain_rand.py).

Job index i -> variant i // len(SEEDS), seed i % len(SEEDS):

  uv run python -m fruitninja_rl.scripts.dr_ablation --list           # all jobs
  uv run python -m fruitninja_rl.scripts.dr_ablation --index 4 --dry-run
  sbatch src/fruitninja_rl/scripts/dr_ablation.sbatch                 # train all
  sbatch src/fruitninja_rl/scripts/dr_eval.sbatch                     # then score all
  uv run python -m fruitninja_rl.scripts.dr_ablation --table          # print the table

--eval-all scores every finished run's last checkpoint with eval_test_set
(skipping runs already scored) and writes logs/dr_ablation/eval/<run>.json.
--table reads those and prints markdown + LaTeX tables and a CSV: rows =
variants, columns = test suites, cells = slice rate % mean ± std over seeds.

Anything after ``--`` is passed through to train (e.g. for a short test run).
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import subprocess
import sys
from pathlib import Path

from fruitninja_rl.tasks.mdp.domain_rand import GROUPS

DR = "--env.events.domain-rand.params"


def _groups_on(on: set[str]) -> list[str]:
  args = []
  for g in GROUPS:
    args += [f"{DR}.{g.replace('_', '-')}", str(g in on)]
  return args


VARIANTS: dict[str, list[str]] = {
  "none": _groups_on(set()),
  "all": _groups_on(set(GROUPS)),
  **{f"all_minus_{g}": _groups_on(set(GROUPS) - {g}) for g in GROUPS},
}
SEEDS = [0, 1, 2]
COMMON_ARGS = [
  "--env.scene.num-envs", "4096",
  "--agent.max-iterations", "3000",
  "--video", "False",
]
LOG_ROOT = Path("logs/rsl_rl")
EXPERIMENT = "iiwa_slice"  # rl_cfg.py experiment_name
OUT_DIR = Path("logs/dr_ablation")
TEST_SET = Path("eval/test_set_v1.json")
# Table columns, in order (all are eval_test_set suites).
COLUMNS = (
  "full",
  "nominal",
  *(f"only_{g}" for g in GROUPS),
  "obs_lag_1", "obs_lag_2", "obs_lag_4",
  "act_lag_1", "act_lag_2", "act_lag_4",
)


def jobs() -> list[tuple[str, int]]:
  return [(v, s) for v in VARIANTS for s in SEEDS]


def run_name(variant: str, seed: int) -> str:
  return f"dr_{variant}_s{seed}"


def train_args(index: int) -> list[str]:
  variant, seed = jobs()[index]
  return [
    *COMMON_ARGS,
    *VARIANTS[variant],
    "--agent.run-name", run_name(variant, seed),
    "--agent.seed", str(seed),
    "--env.seed", str(seed),
  ]


def latest_checkpoint(log_root: Path, variant: str, seed: int) -> Path | None:
  # Run dirs are "<date>_<run_name>"; take the newest if it was rerun.
  dirs = sorted((log_root / EXPERIMENT).glob(f"*_{run_name(variant, seed)}"))
  if not dirs:
    return None
  ckpts = sorted(dirs[-1].glob("model_*.pt"), key=lambda p: int(re.findall(r"\d+", p.stem)[-1]))
  return ckpts[-1] if ckpts else None


def eval_all(log_root: Path, out_dir: Path, test_set: Path, force: bool) -> None:
  for variant, seed in jobs():
    out = out_dir / "eval" / f"{run_name(variant, seed)}.json"
    ckpt = latest_checkpoint(log_root, variant, seed)
    if ckpt is None:
      print(f"[dr_ablation] {run_name(variant, seed)}: no checkpoint yet, skipped")
      continue
    if out.exists() and not force and json.loads(out.read_text()).get("checkpoint") == str(ckpt):
      print(f"[dr_ablation] {run_name(variant, seed)}: already scored ({ckpt.name})")
      continue
    cmd = [sys.executable, "-m", "fruitninja_rl.scripts.eval_test_set",
           "--checkpoint-file", str(ckpt), "--test-set", str(test_set),
           "--suites", *COLUMNS, "--output", str(out)]
    print("[dr_ablation]", " ".join(cmd), flush=True)
    if subprocess.call(cmd) != 0:
      print(f"[dr_ablation] {run_name(variant, seed)}: eval FAILED", flush=True)


def table(out_dir: Path) -> None:
  import statistics

  rates: dict[str, dict[str, list[float]]] = {v: {c: [] for c in COLUMNS} for v in VARIANTS}
  ckpt_names: dict[str, list[str]] = {v: [] for v in VARIANTS}
  for variant, seed in jobs():
    path = out_dir / "eval" / f"{run_name(variant, seed)}.json"
    if not path.exists():
      continue
    data = json.loads(path.read_text())
    ckpt_names[variant].append(str(data.get("checkpoint") or data.get("agent")))
    for c in COLUMNS:
      if c in data["suites"]:
        rates[variant][c].append(100 * data["suites"][c]["slice_rate"])

  def cell(xs: list[float]) -> str:
    if not xs:
      return "-"
    sd = statistics.pstdev(xs) if len(xs) > 1 else 0.0
    return f"{statistics.fmean(xs):.1f} ± {sd:.1f}"

  out_dir.mkdir(parents=True, exist_ok=True)
  csv_path = out_dir / "dr_ablation.csv"
  with csv_path.open("w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["variant", "seeds", *(f"{c}_{s}" for c in COLUMNS for s in ("mean", "std"))])
    for v in VARIANTS:
      row = [v, len(ckpt_names[v])]
      for c in COLUMNS:
        xs = rates[v][c]
        row += [f"{statistics.fmean(xs):.2f}" if xs else "",
                f"{statistics.pstdev(xs):.2f}" if len(xs) > 1 else ""]
      w.writerow(row)

  head = ["variant", "seeds", *COLUMNS]
  print("| " + " | ".join(head) + " |")
  print("|" + "---|" * len(head))
  for v in VARIANTS:
    print("| " + " | ".join([v, str(len(ckpt_names[v])), *(cell(rates[v][c]) for c in COLUMNS)]) + " |")
  print("\nSlice rate [%] on the fixed test set "
        f"({TEST_SET}), mean ± std over seeds; '-' = not scored yet.")

  tex = out_dir / "dr_ablation.tex"
  cols = "l" + "c" * len(COLUMNS)
  lines = [f"\\begin{{tabular}}{{{cols}}}", "\\toprule",
           "Training & " + " & ".join(c.replace("_", "\\_") for c in COLUMNS) + " \\\\",
           "\\midrule"]
  for v in VARIANTS:
    cells = [cell(rates[v][c]).replace("±", "$\\pm$") for c in COLUMNS]
    lines.append(v.replace("_", "\\_") + " & " + " & ".join(cells) + " \\\\")
  lines += ["\\bottomrule", "\\end{tabular}"]
  tex.write_text("\n".join(lines) + "\n")
  print(f"Wrote {csv_path} and {tex}")


def main() -> None:
  argv = sys.argv[1:]
  extra = argv[argv.index("--") + 1 :] if "--" in argv else []
  own = argv[: argv.index("--")] if "--" in argv else argv

  parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
  parser.add_argument("--index", type=int, help="job index (default: $SLURM_ARRAY_TASK_ID)")
  parser.add_argument("--list", action="store_true", help="print the jobs and exit")
  parser.add_argument("--dry-run", action="store_true", help="print the command only")
  parser.add_argument("--args", type=int, metavar="INDEX", help="print train args for a job")
  parser.add_argument("--eval-all", action="store_true", help="score every finished run")
  parser.add_argument("--force", action="store_true", help="with --eval-all: rescore all")
  parser.add_argument("--table", action="store_true", help="print the results table")
  parser.add_argument("--log-root", type=Path, default=LOG_ROOT)
  parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
  parser.add_argument("--test-set", type=Path, default=TEST_SET)
  args = parser.parse_args(own)

  all_jobs = jobs()
  if args.list:
    for i, (variant, seed) in enumerate(all_jobs):
      print(f"{i:>3} {run_name(variant, seed):<32} {' '.join(VARIANTS[variant])}")
    print(f"{len(all_jobs)} jobs -> use a job array of 0-{len(all_jobs) - 1}")
    return
  if args.eval_all:
    eval_all(args.log_root, args.out_dir, args.test_set, args.force)
    table(args.out_dir)
    return
  if args.table:
    table(args.out_dir)
    return
  if args.args is not None:
    print(" ".join(train_args(args.args) + extra))
    return

  index = args.index
  if index is None and "SLURM_ARRAY_TASK_ID" in os.environ:
    index = int(os.environ["SLURM_ARRAY_TASK_ID"])
  if index is None or not 0 <= index < len(all_jobs):
    parser.error(f"need --index in [0, {len(all_jobs) - 1}] (or SLURM_ARRAY_TASK_ID)")

  cmd = [sys.executable, "-m", "fruitninja_rl.scripts.train", *train_args(index), *extra]
  print("[dr_ablation]", " ".join(cmd), flush=True)
  if not args.dry_run:
    sys.exit(subprocess.call(cmd))


if __name__ == "__main__":
  main()
