
import os, sys, json, time, math, argparse
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(os.path.dirname(HERE), "common"))
import numpy as np, torch, torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from features import load, prefix

MODELS = {"bart": "facebook/bart-large", "pegasus": "google/pegasus-xsum", "t5": "google-t5/t5-large"}

MODELS_ZH = {"bart": "fnlp/bart-base-chinese", "t5": "google/mt5-base", "pegasus": "IDEA-CCNL/Randeng-Pegasus-238M-Chinese"}
def get_tok(name, ds):
    if ds != "zuco" and name == "pegasus":
        import zh_pegasus; return zh_pegasus.load(model_id(name, ds))
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(model_id(name, ds))
def model_id(name, ds): return MODELS[name] if ds == "zuco" else MODELS_ZH[name]
MAXW = 56
def maxt(ds): return 56 if ds == "zuco" else 64

class FeatDS(Dataset):
    def __init__(self, level, split, kind=None, ds="zuco"):

        self.f, self.texts, self.sid = load("swin" if level == "sentence" else level, split, kind, ds); self.level = level
    def __len__(self): return len(self.texts)
    def __getitem__(self, i):
        return torch.from_numpy(self.f[i][:MAXW]), self.texts[i], self.sid[i]

def collate(tok, ds="zuco"):
    def fn(b):
        n = max(len(x[0]) for x in b)
        eeg = torch.zeros(len(b), n, b[0][0].shape[-1]); mask = torch.zeros(len(b), n, dtype=torch.long)
        for i, (f, _, _) in enumerate(b): eeg[i, :len(f)] = f; mask[i, :len(f)] = 1
        t = tok([x[1] for x in b], truncation=True, max_length=maxt(ds), padding=True, return_tensors="pt")
        lab = t["input_ids"].masked_fill(t["attention_mask"] == 0, -100)
        return eeg, mask, lab, [x[1] for x in b], torch.tensor([x[2] for x in b])
    return fn

class Translator(nn.Module):
    def __init__(self, name, ds="zuco", in_dim=840):
        super().__init__()
        from transformers import AutoModelForSeq2SeqLM
        self.pretrained = AutoModelForSeq2SeqLM.from_pretrained(model_id(name, ds), dtype=torch.float32)
        d_model = self.pretrained.config.d_model; self.ds = ds
        self.enc = nn.TransformerEncoder(nn.TransformerEncoderLayer(in_dim, 8, 2048, batch_first=True), 6)
        self.fc1 = nn.Linear(in_dim, d_model)

    def encode(self, eeg, mask):
        return torch.relu(self.fc1(self.enc(eeg, src_key_padding_mask=(mask == 0))))

    def forward(self, eeg, mask, labels):
        return self.pretrained(inputs_embeds=self.encode(eeg, mask), attention_mask=mask, labels=labels).loss

    @torch.no_grad()
    def generate(self, eeg, mask, **kw):
        return self.pretrained.generate(inputs_embeds=self.encode(eeg, mask), attention_mask=mask, max_length=maxt(self.ds), num_beams=5, do_sample=False,
                                        repetition_penalty=5.0, early_stopping=True, **kw)

def freeze_step1(m):
    for n, p in m.named_parameters():
        if "pretrained" in n and not (("shared" in n) or ("embed_positions" in n) or ("encoder.layers.0" in n)):
            p.requires_grad = False

def run_epochs(m, dl, dev, opt, sch, ep0, n, tag, rundir, state):
    for ep in range(ep0, n):
        t0 = time.time(); res = {}
        for ph in ("train", "dev"):
            m.train(ph == "train"); tot = k = 0
            for eeg, mask, lab, _, _ in dl[ph]:
                eeg, mask, lab = eeg.to(dev), mask.to(dev), lab.to(dev)
                with torch.set_grad_enabled(ph == "train"), torch.autocast("cuda", dtype=torch.bfloat16):
                    loss = m(eeg, mask, lab)
                if ph == "train":
                    opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
                tot += loss.item() * len(eeg); k += len(eeg)
            res[ph] = tot / k
            if ph == "train": sch.step()
        if res["dev"] < state["best"]:
            state["best"] = res["dev"]; torch.save(m.state_dict(), f"{rundir}/best.pt")
        state["log"].append({"step": tag, "epoch": ep, **res, "best": state["best"], "sec": time.time() - t0})
        print(json.dumps(state["log"][-1]), flush=True)
        json.dump(state["log"], open(f"{rundir}/train_log.json", "w"))
        torch.save({"m": m.state_dict(), "opt": opt.state_dict(), "sch": sch.state_dict(), "ep": ep + 1, "state": state, "tag": tag}, f"{rundir}/last.pt")

def train(name, level, seed, rundir, bs=32, e1=20, e2=30, lr1=1e-4, lr2=5e-5, ds="zuco"):
    from transformers import AutoTokenizer
    os.makedirs(rundir, exist_ok=True)
    torch.manual_seed(seed); np.random.seed(seed)
    dev = torch.device("cuda")
    tok = get_tok(name, ds)
    dl = {p: DataLoader(FeatDS(level, s, None, ds), batch_size=bs, shuffle=(p == "train"), collate_fn=collate(tok, ds), num_workers=2, drop_last=False)
          for p, s in (("train", "train"), ("dev", "val"))}
    in_dim = dl["train"].dataset.f[0].shape[-1]
    m = Translator(name, ds, in_dim).to(dev)
    state = {"best": 1e9, "log": []}
    ck = f"{rundir}/last.pt"; resume = torch.load(ck, map_location="cpu", weights_only=False) if os.path.exists(ck) else None
    if resume is not None: m.load_state_dict(resume["m"])
    if resume is None or resume["tag"] == "step1":
        freeze_step1(m)
        opt = torch.optim.SGD([p for p in m.parameters() if p.requires_grad], lr=lr1, momentum=0.9)
        sch = torch.optim.lr_scheduler.StepLR(opt, 20, 0.1); ep0 = 0
        if resume is not None and resume["tag"] == "step1":
            opt.load_state_dict(resume["opt"]); sch.load_state_dict(resume["sch"]); ep0 = resume["ep"]; state = resume["state"]
        run_epochs(m, dl, dev, opt, sch, ep0, e1, "step1", rundir, state); resume = None
        if os.path.exists(f"{rundir}/best.pt"): m.load_state_dict(torch.load(f"{rundir}/best.pt", map_location=dev))
    for p in m.parameters(): p.requires_grad = True
    opt = torch.optim.SGD(m.parameters(), lr=lr2, momentum=0.9); sch = torch.optim.lr_scheduler.StepLR(opt, 30, 0.1); ep0 = 0
    if resume is not None and resume["tag"] == "step2":
        opt.load_state_dict(resume["opt"]); sch.load_state_dict(resume["sch"]); ep0 = resume["ep"]; state = resume["state"]
    run_epochs(m, dl, dev, opt, sch, ep0, e2, "step2", rundir, state)
    open(f"{rundir}/train_done.json", "w").write(json.dumps({"best_dev": state["best"]}))

@torch.no_grad()
def predict(name, level, rundir, outdir, bs=16, ds="zuco"):
    from evalkit import report
    dev = torch.device("cuda")
    tok = get_tok(name, ds)
    test = FeatDS(level, "test", None, ds)
    m = Translator(name, ds, test.f[0].shape[-1]).to(dev)
    m.load_state_dict(torch.load(f"{rundir}/best.pt", map_location=dev))
    m.eval()
    loader = DataLoader(test, batch_size=bs, shuffle=False, collate_fn=collate(tok, ds))
    preds, refs = [], []
    for eeg, mask, _, texts, _ in loader:
        eeg, mask = eeg.to(dev), mask.to(dev)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = m.generate(eeg, mask)
        preds += [t.strip() for t in tok.batch_decode(out, skip_special_tokens=True)]
        refs += texts
    return report(outdir, name, level, preds, refs, "en" if ds == "zuco" else "zh")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=sorted(MODELS), required=True)
    ap.add_argument("--out", default="outputs")
    ap.add_argument("--level", default="word"); ap.add_argument("--seed", type=int, default=43); ap.add_argument("--dataset", default="zuco")
    ap.add_argument("--epochs1", type=int, default=20); ap.add_argument("--epochs2", type=int, default=30)
    ap.add_argument("--batch-size", type=int, default=32); ap.add_argument("--stage", default="all", choices=["train", "predict", "all"])
    a = ap.parse_args()
    name = a.model; tag = f"{prefix(a.dataset)}{a.level}_s{a.seed}"; rundir = f"{a.out}/{name}/{tag}"
    if a.stage in ("train", "all") and not os.path.exists(f"{rundir}/train_done.json"):
        train(name, a.level, a.seed, rundir, a.batch_size, a.epochs1, a.epochs2, ds=a.dataset)
    if a.stage in ("predict", "all"):
        predict(name, a.level, rundir, f"{rundir}/test", ds=a.dataset)


if __name__ == "__main__":
    main()
