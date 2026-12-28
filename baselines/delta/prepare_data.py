import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "common"))

from features import CACHE, build, prefix


def sentence_table(dataset):
    rows = []
    for split in ("train", "val", "test"):
        z = np.load(os.path.join(CACHE, f"{prefix(dataset)}sentence_{split}_raw.npz"), allow_pickle=True)
        rows += [{"eeg": f.astype(np.float32), "text": str(t), "split": split} for f, t in zip(z["feats"], z["texts"])]
    return pd.DataFrame(rows)


def word_tables(dataset):
    word_rows, sentence_rows = [], []
    for split in ("train", "val", "test"):
        z = np.load(os.path.join(CACHE, f"{prefix(dataset)}word_{split}_raw.npz"), allow_pickle=True)
        feats, lens, texts = z["feats"].astype(np.float32), z["lens"], z["texts"]
        offsets = np.concatenate([[0], np.cumsum(lens)])
        for i, text in enumerate(texts):
            v = feats[offsets[i]:offsets[i + 1]]
            sentence_rows.append({"eeg": [x for x in v] + [np.zeros(feats.shape[1], np.float32)],
                                  "text": [""] * len(v) + [str(text)], "split": split})
            if split != "test":
                word_rows += [{"eeg": x, "text": f"{split}-{i}-{j}", "split": split} for j, x in enumerate(v)]
    return pd.DataFrame(word_rows), pd.DataFrame(sentence_rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["zuco", "cofett"], default="zuco")
    ap.add_argument("--level", choices=["sentence", "word"], required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    for split in ("train", "val", "test"):
        build(args.level, split, 4, args.dataset)
    os.makedirs(os.path.join(args.out, "data"), exist_ok=True)
    if args.level == "sentence":
        sentence_table(args.dataset).to_parquet(os.path.join(args.out, "data", "sentence.parquet"), index=False)
    else:
        words, sentences = word_tables(args.dataset)
        words.to_parquet(os.path.join(args.out, "data", "word.parquet"), index=False)
        sentences.to_parquet(os.path.join(args.out, "data", "word-sentence.parquet"), index=False)


if __name__ == "__main__":
    main()
