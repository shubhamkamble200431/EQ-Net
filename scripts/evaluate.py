import argparse
import json
import os
import pickle
import sys

import numpy as np
import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from eqnet.config import load_run_config
from eqnet.data import EEGTextDataset, make_collate_fn
from eqnet.metrics import score
from eqnet.model import EEG2Text
from eqnet.noise import apply_input


def recording_length(samples, level, cfg):
    if level == "sentence":
        return np.array([np.asarray(s["eeg"]).shape[-1] for s in samples], float)
    return np.array([min(np.asarray(s["eeg"]).shape[0], cfg.get("max_words", 10 ** 9)) for s in samples], float)


def fit_target_length(cfg):
    with open(os.path.join(cfg["data_dir"], cfg["train_pkl"]), "rb") as f:
        samples = pickle.load(f)
    tok = AutoTokenizer.from_pretrained(cfg["decoder_name"])
    x = recording_length(samples, cfg["level"], cfg)
    y = np.array([len(tok(str(s["content"]).strip(), add_special_tokens=False)["input_ids"]) for s in samples], float)
    slope, intercept = np.linalg.lstsq(np.c_[x, np.ones_like(x)], y, rcond=None)[0]
    return float(slope), float(intercept)


def load_model(run_dir, cfg, device):
    model = EEG2Text(cfg).to(device).eval()
    ck = torch.load(os.path.join(run_dir, "best.pt"), map_location=device)
    missing, unexpected = model.load_state_dict(ck["model_state"], strict=False)
    assert not unexpected and all(k.startswith("decoder.") for k in missing)
    return model, ck["epoch"]


@torch.no_grad()
def evaluate_generation(model, loader, dataset, cfg, source, min_ratio, device):
    generator = torch.Generator(device=device)
    generator.manual_seed(1234)
    floor = None
    if min_ratio > 0:
        slope, intercept = fit_target_length(cfg)
        floor = slope * recording_length(dataset.samples, cfg["level"], cfg) + intercept
    preds, refs, offset = [], [], 0
    for batch in loader:
        B = batch["eeg"].shape[0]
        min_len = None
        if floor is not None:
            min_len = torch.tensor(np.round(min_ratio * floor[offset:offset + B]).clip(1, cfg["max_new_tokens"] - 2).astype(int))
        eeg = apply_input(batch["eeg"].to(device).float(), source, cfg["sfreq"], batch["lengths"].to(device), generator)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=not cfg.get("eval_fp32", False)):
            preds += model.decode(eeg, min_len)
        refs += batch["texts"]
        offset += B
    return preds, refs


@torch.no_grad()
def evaluate_teacher_forcing(model, loader, cfg, device):
    tok = model.tokenizer
    preds, refs = [], []
    for batch in loader:
        eeg = batch["eeg"].to(device).float()
        labels = batch["labels"].to(device)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=not cfg.get("eval_fp32", False)):
            _, prefix, token_mask = model.encode(eeg)
            logits = model.decoder.logits(prefix, labels, token_mask)
        ids = logits.argmax(-1)
        for row, lab in zip(ids, labels):
            text = tok.decode(row[lab != -100], skip_special_tokens=True)
            preds.append("".join(text.split()) if cfg.get("lang") == "zh" else text)
        refs += batch["texts"]
    return preds, refs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--data-dir", default=None)
    ap.add_argument("--split", choices=["val", "test"], default="test")
    ap.add_argument("--input", choices=["eeg", "gaussian", "pink", "emg"], default="eeg")
    ap.add_argument("--teacher-forcing", action="store_true")
    ap.add_argument("--min-length-ratio", type=float, default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--max-samples", type=int, default=None)
    args = ap.parse_args()

    cfg = load_run_config(args.run_dir, data_dir=args.data_dir)
    device = torch.device("cuda")
    model, epoch = load_model(args.run_dir, cfg, device)
    dataset = EEGTextDataset(os.path.join(cfg["data_dir"], cfg[f"{args.split}_pkl"]), cfg)
    if args.max_samples:
        dataset.samples = dataset.samples[: args.max_samples]
    loader = DataLoader(dataset, batch_size=cfg["batch_size"], shuffle=False,
                        collate_fn=make_collate_fn(model.tokenizer, cfg["max_text_len"]))
    if args.teacher_forcing:
        preds, refs = evaluate_teacher_forcing(model, loader, cfg, device)
        name = "teacher_forcing"
    else:
        ratio = cfg.get("min_length_ratio", 0.0) if args.min_length_ratio is None else args.min_length_ratio
        preds, refs = evaluate_generation(model, loader, dataset, cfg, args.input, ratio, device)
        name = "generation"
    metrics = {k: float(v) for k, v in score(preds, refs, cfg.get("lang", "en")).items()}
    metrics["epoch"] = epoch
    out = args.out or os.path.join(args.run_dir, f"{name}_{args.split}_{args.input}.json")
    with open(out, "w") as f:
        json.dump({"metrics": metrics, "predictions": preds, "references": refs}, f, indent=1, ensure_ascii=False)
    print(json.dumps(metrics, indent=1))


if __name__ == "__main__":
    main()
