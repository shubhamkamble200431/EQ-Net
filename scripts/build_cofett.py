import argparse
import hashlib
import os
import pickle
from glob import glob

import mne
import numpy as np
import openpyxl
import pandas as pd

READ, RECALL, REST = 65329, 65379, 65381


def read_sentences(stimuli, name):
    sheet = openpyxl.load_workbook(os.path.join(stimuli, name + ".xlsx")).active
    return [str(r[0]).strip() for r in list(sheet.iter_rows(values_only=True))[1:] if r[0]]


def split_of(text):
    h = int(hashlib.md5(text.encode()).hexdigest(), 16) % 100
    return "train" if h < 80 else "val" if h < 90 else "test"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bids", required=True)
    ap.add_argument("--stimuli", required=True)
    ap.add_argument("--out", default="data/cofett/sentence")
    ap.add_argument("--sfreq", type=float, default=250.0)
    args = ap.parse_args()
    mne.set_log_level("WARNING")

    out = {"train": [], "val": [], "test": []}
    for edf in sorted(glob(os.path.join(args.bids, "sub-*", "ses-*", "eeg", "*_eeg.edf"))):
        base = edf[: -len("_eeg.edf")]
        task, run = base.split("task-")[1].split("_run-")
        sentences = read_sentences(args.stimuli, f"text1-{int(run)}" if task == "para1" else "text2")
        events = pd.read_csv(base + "_events.tsv", sep="\t")
        events = events[events["value"].isin([READ, RECALL, REST])].reset_index(drop=True)
        assert len(events) == 3 * len(sentences)
        channels = pd.read_csv(base + "_channels.tsv", sep="\t")
        names = channels.loc[channels["type"] == "EEG", "name"].tolist()

        raw = mne.io.read_raw_edf(edf, preload=True, verbose="ERROR")
        raw.pick(names)
        raw.filter(0.5, 100.0, verbose="ERROR")
        raw.notch_filter(50.0, verbose="ERROR")
        raw.set_eeg_reference("average", verbose="ERROR")
        data = raw.get_data()
        fs_in = raw.info["sfreq"]
        for i, sentence in enumerate(sentences):
            start, stop = int(events.iloc[3 * i + 1]["sample"]), int(events.iloc[3 * i + 2]["sample"])
            segment = mne.filter.resample(data[:, start:stop].astype(np.float64), up=args.sfreq, down=fs_in, axis=-1)
            out[split_of(sentence)].append({"content": sentence, "eeg": (segment * 1e6).astype(np.float16)})

    os.makedirs(args.out, exist_ok=True)
    for split, items in out.items():
        with open(os.path.join(args.out, f"{split}_split.pkl"), "wb") as f:
            pickle.dump(items, f, protocol=4)


if __name__ == "__main__":
    main()
