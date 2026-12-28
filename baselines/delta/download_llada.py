import argparse

from huggingface_hub import snapshot_download

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
args = ap.parse_args()
snapshot_download("GSAI-ML/LLaDA-8B-Base", local_dir=args.out)
