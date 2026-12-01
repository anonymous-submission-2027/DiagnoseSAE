"""`diagnose-sae extract TASK.yaml` and `diagnose-sae ladder TASK.yaml` (runner.py)."""
from __future__ import annotations

import argparse
import sys

from .runner import extract, ladder, load_task


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="diagnose-sae", description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("extract", help="run the model; write <out>/npz/<arm>.npz")
    e.add_argument("task")
    e.add_argument("--arms", nargs="+", default=None)
    e.add_argument("--limit", type=int, default=0, help="first N items only (a smoke test)")
    e.add_argument("--model-dir", default=None, help="overrides model.dir of the task file")
    e.add_argument("--profile", default=None, help="overrides model.profile (models.PROFILES key)")
    e.add_argument("--device", default=None, help="overrides model.device")
    e.add_argument("--out", default=None, help="overrides out of the task file")
    e.add_argument("--n-miss", type=int, default=None)
    e.add_argument("--no-prefix-cache", action="store_true")
    l = sub.add_parser("ladder", help="the ladder on the stored npz; write <out>/results/<arm>.json")
    l.add_argument("task")
    l.add_argument("--arms", nargs="+", default=None)
    l.add_argument("--model-dir", default=None)
    l.add_argument("--out", default=None)
    l.add_argument("--out-name", default=None, help="file name of the result (one arm)")
    l.add_argument("--single", action="store_true", help="multi-label arm read with each item's first label only")
    l.add_argument("--n-perm", type=int, default=None)
    l.add_argument("--n-cov", type=int, default=None)
    l.add_argument("--n-gain-perm", type=int, default=None)
    l.add_argument("--seed", type=int, default=None)
    a = ap.parse_args(argv)
    task = load_task(a.task)
    if a.cmd == "extract":
        extract(task, a.arms, limit=a.limit, model_dir=a.model_dir, device=a.device, profile=a.profile, out=a.out,
                n_miss=a.n_miss, prefix_cache=False if a.no_prefix_cache else None)
    else:
        arms = a.arms or list(task.prompts())
        assert not (a.out_name and len(arms) > 1), "--out-name names one arm's result"
        for arm in arms:
            ladder(task, arm, model_dir=a.model_dir, out=a.out, out_name=a.out_name, single=a.single,
                   n_perm=a.n_perm, n_cov=a.n_cov, n_gain_perm=a.n_gain_perm, seed=a.seed)
    return 0


if __name__ == "__main__":
    sys.exit(main())
