import argparse
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--data-dir", default=None)
    ap.add_argument("--out", default="runs")
    ap.add_argument("--seeds", type=int, nargs="+", default=[43, 45, 47])
    args = ap.parse_args()
    extra = ["--data-dir", args.data_dir] if args.data_dir else []
    for seed in args.seeds:
        run = os.path.join(args.out, args.config, f"seed_{seed}")
        cfg = os.path.join(ROOT, "configs", f"{args.config}.json")
        subprocess.run([sys.executable, os.path.join(ROOT, "scripts", "train.py"), "--config", cfg, "--seed", str(seed), "--out", run] + extra, check=True)
        subprocess.run([sys.executable, os.path.join(ROOT, "scripts", "evaluate.py"), "--run-dir", run] + extra, check=True)


if __name__ == "__main__":
    main()
