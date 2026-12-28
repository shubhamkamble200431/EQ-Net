
import os, sys, json, time, argparse, pickle, math
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(os.path.dirname(HERE), "common"))
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
torch.set_num_threads(1)
from torch.utils.data import Dataset, DataLoader

DATA = os.environ.get("EQNET_DATA", "data")
CFG = {"zuco": dict(nch=105, fs=500, tfix=5500, lm="facebook/bart-large", lang="en", maxt=56, wdim=840, dir=DATA + "/zuco"),
       "cofett": dict(nch=124, fs=250, tfix=2750, lm="fnlp/bart-base-chinese", lang="zh", maxt=64, wdim=992, dir=DATA + "/cofett")}
D, K, BETA, BETA_SSL = 512, 2048, 0.2, 0.25
tag = lambda ds, level, seed: f"{'' if ds == 'zuco' else 'cofett_'}{level}_s{seed}"

class RawDS(Dataset):
    def __init__(self, ds, split):
        c = CFG[ds]; self.c = c
        raw = pickle.load(open(f"{c['dir']}/sentence/{split}_split.pkl", "rb"))
        self.s = [s for s in raw if s.get("eeg") is not None and s["eeg"].ndim == 2 and s["eeg"].shape[0] == c["nch"] and s["eeg"].shape[1] >= (200 if ds == "zuco" else 100) and str(s["content"]).strip()]
    def __len__(self): return len(self.s)
    def __getitem__(self, i):
        c = self.c; x = self.s[i]["eeg"][:, :c["tfix"]].astype(np.float32); x = (x - x.min()) / (x.max() - x.min() + 1e-8)
        out = np.zeros((c["nch"], c["tfix"]), np.float32); out[:, :x.shape[1]] = x; return out, int(x.shape[1]), str(self.s[i]["content"]).strip()
def raw_collate(tok, c):
    def fn(b):
        t = tok([y for _, _, y in b], truncation=True, max_length=c["maxt"], padding=True, return_tensors="pt")
        return torch.from_numpy(np.stack([x for x, _, _ in b])), torch.tensor([n for _, n, _ in b]), t["input_ids"].masked_fill(t["attention_mask"] == 0, -100), [y for _, _, y in b]
    return fn
def loaders(ds, level, tok, bs, kind=None, splits=(("train", "train"), ("dev", "val"))):
    c = CFG[ds]
    if level == "sentence":
        return {p: DataLoader(RawDS(ds, s), bs, shuffle=(p == "train"), collate_fn=raw_collate(tok, c), num_workers=2) for p, s in splits}
    from translator import FeatDS, collate
    def wcol(b):
        eeg, mask, lab, texts, _ = collate(tok, ds)(b); return eeg, mask, lab, texts
    return {p: DataLoader(FeatDS("word", s, kind if p == "test" else None, ds), bs, shuffle=(p == "train"), collate_fn=wcol, num_workers=2) for p, s in splits}

class ConformerLayer(nn.Module):

    def __init__(self, d=D, heads=8, ff=2048, kernel=31, p=0.1):
        super().__init__()
        mk = lambda: nn.Sequential(nn.LayerNorm(d), nn.Linear(d, ff), nn.SiLU(), nn.Dropout(p), nn.Linear(ff, d), nn.Dropout(p))
        self.ff1, self.ff2 = mk(), mk(); self.an = nn.LayerNorm(d); self.att = nn.MultiheadAttention(d, heads, dropout=p, batch_first=True); self.ad = nn.Dropout(p)
        self.cn = nn.LayerNorm(d); self.pw1 = nn.Conv1d(d, 2 * d, 1); self.dw = nn.Conv1d(d, d, kernel, padding=kernel // 2, groups=d); self.bn = nn.BatchNorm1d(d); self.pw2 = nn.Conv1d(d, d, 1)
        self.cd = nn.Dropout(p); self.fn = nn.LayerNorm(d)
    def forward(self, x, pad=None):
        x = x + 0.5 * self.ff1(x); h = self.an(x); x = x + self.ad(self.att(h, h, h, key_padding_mask=pad, need_weights=False)[0])
        h = self.cn(x)
        if pad is not None: h = h.masked_fill(pad.unsqueeze(-1), 0)
        h = F.glu(self.pw1(h.transpose(1, 2)), dim=1); h = self.pw2(F.silu(self.bn(self.dw(h)))); x = x + self.cd(h.transpose(1, 2))
        return self.fn(x + 0.5 * self.ff2(x))
class Conformer(nn.Module):
    def __init__(self, layers=6): super().__init__(); self.l = nn.ModuleList([ConformerLayer() for _ in range(layers)])
    def forward(self, x, pad=None):
        for l in self.l: x = l(x, pad)
        return x
def tf(layers=6): return nn.TransformerEncoder(nn.TransformerEncoderLayer(D, 8, 2048, 0.1, batch_first=True, norm_first=True), layers)

KS, ST = (10, 3, 3, 3, 2), (3, 2, 2, 2, 2)
class RawEnc(nn.Module):
    def __init__(self, nch, tfix):
        super().__init__()
        ch = [nch] + [D] * 5; self.convs = nn.ModuleList([nn.Conv1d(ch[i], ch[i + 1], KS[i], ST[i]) for i in range(5)])
        L = tfix
        for k, s in zip(KS, ST): L = (L - k) // s + 1
        self.L = L; self.pos = nn.Parameter(torch.zeros(1, L, D)); self.cf = Conformer(); self.ln = nn.LayerNorm(D)
    def forward(self, x, pad=None):
        for c in self.convs: x = F.gelu(c(x))
        return self.ln(self.cf(x.transpose(1, 2) + self.pos))
class RawDec(nn.Module):
    def __init__(self, nch, L):
        super().__init__(); self.pos = nn.Parameter(torch.zeros(1, L, D)); self.tf = tf()
        self.up = nn.ModuleList([nn.ConvTranspose1d(D, D if i < 4 else nch, KS[4 - i], ST[4 - i]) for i in range(5)])
    def forward(self, q, T):
        h = self.tf(q + self.pos).transpose(1, 2)
        for i, u in enumerate(self.up): h = u(h if i == 0 else F.gelu(h))
        return F.interpolate(h, size=T) if h.shape[-1] != T else h
class WordEnc(nn.Module):
    def __init__(self, wdim):
        super().__init__(); self.inp = nn.Linear(wdim, D); self.pos = nn.Parameter(torch.zeros(1, 56, D)); self.tf = tf(); self.ln = nn.LayerNorm(D)
    def forward(self, x, pad=None): return self.ln(self.tf(self.inp(x) + self.pos[:, :x.shape[1]], src_key_padding_mask=pad))
class WordDec(nn.Module):
    def __init__(self, wdim): super().__init__(); self.pos = nn.Parameter(torch.zeros(1, 56, D)); self.tf = tf(); self.out = nn.Linear(D, wdim)
    def forward(self, q, pad=None): return self.out(self.tf(q + self.pos[:, :q.shape[1]], src_key_padding_mask=pad))
class Codex(nn.Module):

    def __init__(self): super().__init__(); self.e = nn.Embedding(K, D); self.e.weight.data.normal_(0, 1)
    def forward(self, z):
        zf = z.float().reshape(-1, D); w = self.e.weight.float()
        d = zf.pow(2).sum(1, keepdim=True) - 2 * zf @ w.t() + w.pow(2).sum(1)[None]; idx = d.argmin(1); zq = self.e(idx).view_as(z).to(z.dtype)
        cb = F.mse_loss(zq, z.detach()); cm = F.mse_loss(z, zq.detach()); return z + (zq - z).detach(), cb, cm, idx.view(z.shape[:-1])

class DeWave(nn.Module):
    def __init__(self, ds, level):
        super().__init__()
        from transformers import AutoModelForSeq2SeqLM
        c = CFG[ds]; self.c, self.level = c, level
        self.enc = RawEnc(c["nch"], c["tfix"]) if level == "sentence" else WordEnc(c["wdim"])
        self.codex = Codex(); self.dec = RawDec(c["nch"], self.enc.L) if level == "sentence" else WordDec(c["wdim"])
        self.bart = AutoModelForSeq2SeqLM.from_pretrained(c["lm"], dtype=torch.float32); self.proj = nn.Linear(D, self.bart.config.d_model); self.norm = nn.LayerNorm(D)
    def tokens(self, x, mask=None):
        pad = None if (self.level == "sentence" or mask is None) else (mask == 0)
        h = self.enc(x, pad); q, cb, cm, idx = self.codex(h); return h, q, cb, cm, pad
    def ssl(self, x, mask=None):
        h, q, cb, cm, pad = self.tokens(x, mask)
        if self.level == "sentence": rec = self.dec(q, x.shape[-1]); err = (rec - x).pow(2).mean()
        else:
            rec = self.dec(q, pad); keep = (mask > 0).unsqueeze(-1); err = ((rec - x).pow(2) * keep).sum() / (keep.sum() * x.shape[-1] + 1)
        return err + cb + BETA_SSL * cm, err
    def embeds(self, x, mask=None):
        h, q, cb, cm, pad = self.tokens(x, mask); return h, q, self.proj(self.norm(q)), cb, cm
    def forward(self, x, mask, labels):
        h, q, e, cb, cm = self.embeds(x, mask)
        am = torch.ones(e.shape[:2], dtype=torch.long, device=e.device) if mask is None else mask
        return self.bart(inputs_embeds=e, attention_mask=am, labels=labels).loss + cb + BETA * cm

def batch(b, dev, level):
    if level == "sentence": x, ln, lab, texts = b; return x.to(dev), None, lab.to(dev), texts
    x, mask, lab, texts = b; return x.to(dev), mask.to(dev), lab.to(dev), texts

def run_stage(m, ds, level, rd, stage, epochs, lr, params, dl, loss_fn, dev, step_at=None):
    sf = f"{rd}/state.pt"; opt = torch.optim.SGD(params, lr=lr, momentum=0.9); sch = torch.optim.lr_scheduler.StepLR(opt, step_at, 0.1) if step_at else None
    ep0, best, log = 0, 1e9, []
    if os.path.exists(sf):
        c = torch.load(sf, map_location="cpu", weights_only=False)
        if c["stage"] == stage:
            m.load_state_dict(c["m"]); opt.load_state_dict(c["o"]); ep0, best, log = c["ep"], c["best"], c["log"]
            if sch: sch.load_state_dict(c["s"])
    for ep in range(ep0, epochs):
        t0 = time.time(); r = {}
        for ph in ("train", "dev"):
            m.train(ph == "train"); tot = k = 0
            for nb, b in enumerate(dl[ph]):
                if os.environ.get('SMOKE') and nb >= 12: break
                x, mask, lab, _ = batch(b, dev, level)
                with torch.set_grad_enabled(ph == "train"), torch.autocast("cuda", dtype=torch.bfloat16):
                    loss = loss_fn(m, x, mask, lab)
                if ph == "train":
                    if not torch.isfinite(loss): continue
                    opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(params, 1.0); opt.step()
                tot += loss.item() * len(x); k += len(x)
            r[ph] = tot / max(k, 1)
        if sch: sch.step()
        if r["dev"] < best:
            best = r["dev"]; torch.save({k: v for k, v in m.state_dict().items() if stage != "ssl" or not k.startswith("bart.")}, f"{rd}/{'ssl_best' if stage == 'ssl' else 'best'}.pt")
        log.append({"stage": stage, "epoch": ep, **r, "best": best, "sec": round(time.time() - t0)}); print(json.dumps(log[-1]), flush=True)
        json.dump(log, open(f"{rd}/log_{stage}.json", "w"))
        torch.save({"stage": stage, "m": m.state_dict(), "o": opt.state_dict(), "s": sch.state_dict() if sch else None, "ep": ep + 1, "best": best, "log": log}, sf)
    return best

def train(ds, level, seed, rd, bs, e_ssl, e1, e2, dev):
    from transformers import AutoTokenizer
    if os.path.exists(f"{rd}/train_done.json"): return
    torch.manual_seed(seed); np.random.seed(seed); tok = AutoTokenizer.from_pretrained(CFG[ds]["lm"]); dl = loaders(ds, level, tok, bs)
    m = DeWave(ds, level).to(dev)
    ssl_p = [p for n, p in m.named_parameters() if not n.startswith(("bart.", "proj.", "norm."))]
    if not os.path.exists(f"{rd}/ssl_done"):
        run_stage(m, ds, level, rd, "ssl", e_ssl, 5e-4, ssl_p, dl, lambda mm, x, mask, lab: mm.ssl(x, mask)[0], dev, step_at=20); open(f"{rd}/ssl_done", "w").write("1")
    m.load_state_dict(torch.load(f"{rd}/ssl_best.pt", map_location=dev), strict=False)
    for p in m.parameters(): p.requires_grad = True
    for p in m.bart.parameters(): p.requires_grad = False
    if not os.path.exists(f"{rd}/stage1_done"):
        run_stage(m, ds, level, rd, "stage1", e1, 5e-4, [p for p in m.parameters() if p.requires_grad], dl, lambda mm, x, mask, lab: mm(x, mask, lab), dev); open(f"{rd}/stage1_done", "w").write("1")
    sd = torch.load(f"{rd}/best.pt", map_location=dev); m.load_state_dict(sd)
    for p in m.parameters(): p.requires_grad = True
    best = run_stage(m, ds, level, rd, "stage2", e2, 5e-6, list(m.parameters()), dl, lambda mm, x, mask, lab: mm(x, mask, lab), dev)
    open(f"{rd}/train_done.json", "w").write(json.dumps({"best_dev": best}))

@torch.no_grad()
def predict(ds, level, seed, rd, outroot, dev, kind=None, limit=None):
    from transformers import AutoTokenizer
    from evalkit import report
    c = CFG[ds]; tok = AutoTokenizer.from_pretrained(c["lm"])
    m = DeWave(ds, level).to(dev); m.load_state_dict(torch.load(f"{rd}/best.pt", map_location=dev)); m.eval()
    if level == "sentence":
        dl = DataLoader(RawDS(ds, "test"), 8, shuffle=False, collate_fn=raw_collate(tok, c))
        if kind: from eqnet.noise import apply_input; gen = torch.Generator(device=dev); gen.manual_seed(1234)
    else: dl = loaders(ds, level, tok, 8, kind=kind, splits=(("test", "test"),))["test"]
    preds, tfp, refs = [], [], []
    for i, b in enumerate(dl):
        if limit and i >= limit: break
        x, mask, lab, texts = batch(b, dev, level)
        if kind and level == "sentence": x = apply_input(x, kind, c["fs"], b[1].to(dev), gen)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            _, _, e, _, _ = m.embeds(x, mask); am = torch.ones(e.shape[:2], dtype=torch.long, device=dev) if mask is None else mask
            out = m.bart.generate(inputs_embeds=e, attention_mask=am, max_length=c["maxt"], num_beams=5, do_sample=False, repetition_penalty=5.0, early_stopping=True)
            lg = m.bart(inputs_embeds=e, attention_mask=am, labels=lab).logits
        preds += [t.strip() for t in tok.batch_decode(out, skip_special_tokens=True)]; refs += texts
        tfi = lg.argmax(-1).masked_fill(lab == -100, tok.pad_token_id); tfp += [t.strip() for t in tok.batch_decode(tfi, skip_special_tokens=True)]
    od = f"{outroot}/{tag(ds, level, seed)}" + (f"/in-{kind}" if kind else "")
    report(od, "dewave", level, preds, refs, lang=c["lang"])
    from eqnet.metrics import score
    json.dump({"teacher_forcing": score(tfp, refs, c["lang"]), "tf_preds": tfp[:200]}, open(f"{od}/teacher_forcing.json", "w"))

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--dataset", default="zuco"); ap.add_argument("--out", default="outputs/dewave"); ap.add_argument("--level", default="sentence"); ap.add_argument("--seed", type=int, default=43)
    ap.add_argument("--batch-size", type=int, default=32); ap.add_argument("--ssl-epochs", type=int, default=35); ap.add_argument("--epochs1", type=int, default=35); ap.add_argument("--epochs2", type=int, default=30)
    ap.add_argument("--stage", default="all"); ap.add_argument("--noise", action="store_true"); ap.add_argument("--limit", type=int, default=None); ap.add_argument("--tag-suffix", default="")
    a = ap.parse_args(); dev = torch.device("cuda")
    rd = f"{a.out}/{tag(a.dataset, a.level, a.seed)}{a.tag_suffix}"; os.makedirs(rd, exist_ok=True)
    if a.stage in ("train", "all"): train(a.dataset, a.level, a.seed, rd, a.batch_size, a.ssl_epochs, a.epochs1, a.epochs2, dev)
    if a.stage in ("predict", "all"):
        for k in (("gaussian", "pink", "emg") if a.noise else ()): predict(a.dataset, a.level, a.seed, rd, f"{rd}/test", dev, kind=k, limit=a.limit)
        predict(a.dataset, a.level, a.seed, rd, f"{rd}/test", dev, limit=a.limit)
