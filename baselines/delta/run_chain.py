import argparse
import os
import subprocess
import sys


def stage(directory, script, env):
    subprocess.run([sys.executable, script], cwd=directory, env=env, check=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("--seed", type=int, default=43)
    args = ap.parse_args()
    directory = os.path.abspath(args.dir)
    env = dict(os.environ, SEED=str(args.seed), PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
    ckpt = os.path.join(directory, f"ckpt_s{args.seed}")
    for name in ("pretrain", "finetune"):
        done = os.path.join(ckpt, name, "DONE")
        if os.path.exists(done):
            continue
        stage(directory, f"{name}.py", env)
        os.makedirs(os.path.dirname(done), exist_ok=True)
        open(done, "w").close()
    stage(directory, "generate.py", env)


if __name__ == "__main__":
    main()
