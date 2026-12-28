import argparse
import json
import os
import random
import sys

import numpy as np
import torch
from torch.optim import AdamW
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import get_linear_schedule_with_warmup

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from eqnet.config import load_config, save_config
from eqnet.data import EEGTextDataset, make_collate_fn
from eqnet.lora import is_cross_attention_param, is_lora_param
from eqnet.model import EEG2Text
from eqnet.noise import apply_input


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def atomic_save(obj, path):
    tmp = path + ".tmp"
    torch.save(obj, tmp)
    os.replace(tmp, path)


def prepare_batch(batch, device, source, sfreq, generator=None):
    eeg = batch["eeg"].to(device).float()
    lengths = batch["lengths"].to(device)
    eeg = apply_input(eeg, source, sfreq, lengths, generator)
    return eeg, lengths, batch["input_ids"].to(device), batch["attn_mask"].to(device), batch["labels"].to(device)


@torch.no_grad()
def validate(model, loader, device, dtype, source, sfreq):
    model.eval()
    generator = torch.Generator(device=device)
    generator.manual_seed(0)
    total = 0.0
    for batch in loader:
        eeg, lengths, ids, mask, labels = prepare_batch(batch, device, source, sfreq, generator)
        with torch.autocast("cuda", dtype=dtype):
            total += model(eeg, ids, mask, labels, lengths)["loss"].item()
    return total / max(len(loader), 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--data-dir", default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--batch-size", type=int, default=None)
    ap.add_argument("--train-input", choices=["eeg", "gaussian", "pink", "emg"], default="eeg")
    ap.add_argument("--max-steps", type=int, default=None)
    args = ap.parse_args()

    cfg = load_config(args.config, data_dir=args.data_dir, seed=args.seed, epochs=args.epochs, batch_size=args.batch_size)
    cfg["train_input"] = args.train_input
    os.makedirs(args.out, exist_ok=True)
    save_config(cfg, args.out)

    set_seed(cfg["seed"])
    device = torch.device("cuda")
    model = EEG2Text(cfg).to(device)

    collate = make_collate_fn(model.tokenizer, cfg["max_text_len"])
    train_set = EEGTextDataset(os.path.join(cfg["data_dir"], cfg["train_pkl"]), cfg)
    val_set = EEGTextDataset(os.path.join(cfg["data_dir"], cfg["val_pkl"]), cfg)
    train_loader = DataLoader(train_set, batch_size=cfg["batch_size"], shuffle=True, collate_fn=collate,
                              num_workers=cfg["num_workers"], pin_memory=True, drop_last=cfg.get("drop_last", False))
    val_loader = DataLoader(val_set, batch_size=cfg["batch_size"], shuffle=False, collate_fn=collate,
                            num_workers=cfg["num_workers"], pin_memory=True)

    for name, p in model.decoder.model.named_parameters(prefix="decoder.model"):
        if is_cross_attention_param(name):
            p.requires_grad_(True)

    lora_ids = {id(p) for n, p in model.named_parameters() if is_lora_param(n)}
    params = model.trainable_params()
    decoder_ids = {id(p) for p in model.decoder.parameters()} - lora_ids
    groups = [{"params": [p for p in params if id(p) not in decoder_ids]}]
    decoder_params = [p for p in params if id(p) in decoder_ids]
    if decoder_params:
        groups.append({"params": decoder_params, "lr": cfg["decoder_lr"]})
    optimizer = AdamW(groups, lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    scheduler = get_linear_schedule_with_warmup(optimizer, cfg["warmup_steps"], cfg["epochs"] * len(train_loader))
    use_bf16 = cfg["amp_dtype"] == "bf16" and torch.cuda.is_bf16_supported()
    dtype = torch.bfloat16 if use_bf16 else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=dtype == torch.float16)

    trained_decoder = {n for n, p in model.named_parameters() if n.startswith("decoder.") and p.requires_grad}

    def trainable_state():
        return {k: v for k, v in model.state_dict().items() if not k.startswith("decoder.") or k in trained_decoder}

    best_path = os.path.join(args.out, "best.pt")
    last_path = os.path.join(args.out, "last.pt")
    done_path = os.path.join(args.out, "train_done.json")
    if os.path.exists(done_path):
        return
    best, log, start_epoch = float("inf"), [], 1
    if os.path.exists(last_path):
        ck = torch.load(last_path, map_location=device)
        model.load_state_dict(ck["model_state"], strict=False)
        optimizer.load_state_dict(ck["opt"])
        scheduler.load_state_dict(ck["sched"])
        scaler.load_state_dict(ck["scaler"])
        best, log, start_epoch = ck["best"], ck["log"], ck["epoch"] + 1

    for epoch in range(start_epoch, cfg["epochs"] + 1):
        model.train()
        running, count = {"gen": 0.0, "contra": 0.0, "push": 0.0}, 0
        for step, batch in enumerate(tqdm(train_loader, desc=f"epoch {epoch}/{cfg['epochs']}", leave=False)):
            if args.max_steps and step >= args.max_steps:
                break
            eeg, lengths, ids, mask, labels = prepare_batch(batch, device, args.train_input, cfg["sfreq"])
            optimizer.zero_grad()
            with torch.autocast("cuda", dtype=dtype):
                out = model(eeg, ids, mask, labels, lengths)
            if not torch.isfinite(out["loss"]):
                continue
            scaler.scale(out["loss"]).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(params, cfg["grad_clip"])
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            running["gen"] += out["gen_loss"]
            running["contra"] += out["contra_loss"]
            running["push"] += out["push_loss"]
            count += 1
        count = max(count, 1)
        val = validate(model, val_loader, device, dtype, args.train_input, cfg["sfreq"])
        record = {"epoch": epoch, **{k: v / count for k, v in running.items()}, "val_loss": val}
        log.append(record)
        print(json.dumps(record), flush=True)
        if val < best:
            best = val
            atomic_save({"epoch": epoch, "val_loss": val, "model_state": trainable_state()}, best_path)
        with open(os.path.join(args.out, "train_log.json"), "w") as f:
            json.dump(log, f, indent=1)
        if epoch < cfg["epochs"]:
            atomic_save({"epoch": epoch, "best": best, "log": log, "model_state": trainable_state(),
                         "opt": optimizer.state_dict(), "sched": scheduler.state_dict(),
                         "scaler": scaler.state_dict()}, last_path)
    with open(done_path, "w") as f:
        json.dump({"best_val_loss": best, "epochs": cfg["epochs"]}, f)
    if os.path.exists(last_path):
        os.remove(last_path)


if __name__ == "__main__":
    main()
