import os, sys, json, time, argparse, pickle
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(os.path.dirname(HERE), "common"))
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
torch.set_num_threads(1)
from torch.utils.data import Dataset, DataLoader

DATA = os.environ.get("EQNET_DATA", "data")
GROUPS = {
 "prefrontal": [6, 12, 5, 11, 16, 15, 20, 118, 24, 124, 26, 2, 27, 123, 3, 4, 23, 19, 22, 9, 10, 18, 28, 33, 117, 122],
 "premotor": [129, 7, 106, 105, 104, 115, 114, 120, 110, 116, 121, 111, 112, 109, 13, 30],
 "broca": [29, 36, 35, 34], "auditory_assoc": [40, 38, 39, 43, 44, 46, 57, 58, 64],
 "motor": [31, 80, 55, 37, 87, 93, 103, 102, 108], "sensory": [54, 79, 61, 78, 62, 53, 86, 92, 98, 100, 101],
 "somatic": [67, 77, 71, 72, 76, 66, 84, 60, 85], "auditory": [59, 91, 97, 51], "wernicke": [41, 42, 52, 47, 45, 50],
 "visual": [65, 69, 70, 74, 75, 82, 83, 89, 90, 95, 96]}
_all = sorted(e for g in GROUPS.values() for e in g)
assert len(_all) == 105 and len(set(_all)) == 105, len(_all)
IDX = [[_all.index(e) for e in g] for g in GROUPS.values()]
MAXT, MAXTXT = 5500, 56
NCH, FS, LM, LANG, LEVEL, DSN, DIR = 105, 500, "facebook/bart-large", "en", "sentence", "zuco", DATA + "/zuco/sentence"
def configure(ds, level):

    global IDX, MAXT, MAXTXT, NCH, FS, LM, LANG, LEVEL, DSN, DIR
    LEVEL, DSN = level, ds
    if ds == "cofett":
        NCH, FS, LM, LANG, MAXT, MAXTXT = 124, 250, "fnlp/bart-base-chinese", "zh", 6400, 64
        IDX = [list(map(int, g)) for g in np.array_split(np.arange(124), 10)]; DIR = f"{DATA}/cofett/{level}"
    else:
        DIR = f"{DATA}/zuco/{level}"
tag = lambda seed: f"{'' if DSN == 'zuco' else DSN + '_'}{LEVEL}_s{seed}"

class DS(Dataset):
    def __init__(self, split):
        raw = pickle.load(open(f"{DIR}/{split}_split.pkl", "rb"))
        if LEVEL == "word":
            raw = [{**s, "eeg": np.concatenate(list(s["eeg"]), -1)} for s in raw if s.get("eeg") is not None and s["eeg"].ndim == 3 and s["eeg"].shape[1] == NCH]
        self.s = [s for s in raw if s.get("eeg") is not None and s["eeg"].ndim == 2 and s["eeg"].shape[0] == NCH and s["eeg"].shape[1] >= (200 if DSN == "zuco" else 100) and str(s["content"]).strip()]
    def __len__(self): return len(self.s)
    def __getitem__(self, i):
        x = self.s[i]["eeg"][:, :MAXT].astype(np.float32); x = (x - x.mean()) / (x.std() + 1e-6)
        return x, str(self.s[i]["content"]).strip()

def collate(tok):
    def fn(b):
        T = max(x.shape[1] for x, _ in b); eeg = np.zeros((len(b), NCH, T), np.float32); ln = torch.tensor([x.shape[1] for x, _ in b])
        for i, (x, _) in enumerate(b): eeg[i, :, :x.shape[1]] = x
        eeg = torch.from_numpy(eeg)
        t = tok([y for _, y in b], truncation=True, max_length=MAXTXT, padding=True, return_tensors="pt")
        return eeg, ln, t["input_ids"].masked_fill(t["attention_mask"] == 0, -100), [y for _, y in b]
    return fn

class ConvTransformer(nn.Module):

    def __init__(self, c, d=256, layers=2, heads=4):
        super().__init__()
        self.conv = nn.Sequential(nn.Conv1d(c, d, 32, 16, 8), nn.GELU(), nn.Conv1d(d, d, 8, 8), nn.GELU())
        self.pos = nn.Parameter(torch.zeros(1, 128, d)); self.mask_tok = nn.Parameter(torch.zeros(d))
        self.tf = nn.TransformerEncoder(nn.TransformerEncoderLayer(d, heads, 4 * d, 0.1, batch_first=True, norm_first=True), layers)
        self.dec = nn.Sequential(nn.ConvTranspose1d(d, d, 8, 8), nn.GELU(), nn.ConvTranspose1d(d, c, 32, 16, 8))
    def tokens(self, x): return self.conv(x).transpose(1, 2)
    def forward(self, x, pad=None, tmask=None):
        h = self.tokens(x)
        if tmask is not None: h = torch.where(tmask.unsqueeze(-1), self.mask_tok.to(h.dtype), h)
        return self.tf(h + self.pos[:, :h.shape[1]], src_key_padding_mask=pad)

class MultiView(nn.Module):
    def __init__(self, d=256, d_out=None):
        super().__init__(); d_out = d_out or (1024 if LM == "facebook/bart-large" else 768)
        self.views = nn.ModuleList([ConvTransformer(len(ix), d) for ix in IDX]); self.view_emb = nn.Parameter(torch.zeros(len(IDX), 1, 1, d))
        self.glob = nn.TransformerEncoder(nn.TransformerEncoderLayer(d, 8, 4 * d, 0.1, batch_first=True, norm_first=True), 2)
        self.proj = nn.Linear(d, d_out)
    def token_lens(self, ln): return (((ln - 1) // 16 + 1 - 8) // 8 + 1)
    def encode(self, eeg, ln):
        hs, masks = [], []
        for v, ix in enumerate(IDX):
            x = eeg[:, ix]; L = self.views[v].tokens(x).shape[1]
            tl = torch.clamp(self.token_lens(ln), max=L); pad = torch.arange(L, device=eeg.device)[None] >= tl[:, None]
            hs.append(self.views[v](x, pad) + self.view_emb[v]); masks.append(pad)
        h, pad = torch.cat(hs, 1), torch.cat(masks, 1)
        g = self.glob(h, src_key_padding_mask=pad)
        return self.proj(g), (~pad).long(), h, g, pad

def pretrain(seed, rundir, epochs, dev, bs=16):
    if os.path.exists(f"{rundir}/pretrain_done"): return
    torch.manual_seed(seed); mv = MultiView().to(dev)
    ck = f"{rundir}/pre_last.pt"; ep0 = 0
    opt = torch.optim.AdamW(mv.parameters(), lr=3e-4, weight_decay=1e-2)
    if os.path.exists(ck): c = torch.load(ck, map_location=dev); mv.load_state_dict(c["m"]); opt.load_state_dict(c["o"]); ep0 = c["ep"]
    dl = DataLoader(DS("train"), bs, shuffle=True, collate_fn=lambda b: collate_noTok(b), num_workers=2)
    for ep in range(ep0, epochs):
        tot = k = 0
        for eeg, ln in dl:
            eeg, ln = eeg.to(dev), ln.to(dev); loss = 0
            for v, ix in enumerate(IDX):
                x = eeg[:, ix]; m = mv.views[v]; L = m.tokens(x).shape[1]
                tm = torch.rand(x.shape[0], L, device=dev) < 0.15
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    h = m(x, None, tm); rec = m.dec(h.transpose(1, 2))
                T = min(rec.shape[-1], x.shape[-1]); sel = tm.repeat_interleave(128, 1)[:, :T]
                err = (rec[..., :T].float() - x[..., :T]) ** 2
                loss = loss + (err * sel.unsqueeze(1)).sum() / (sel.sum() * x.shape[1] + 1)
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(mv.parameters(), 1.0); opt.step()
            tot += loss.item(); k += 1
        print(json.dumps({"stage": "pretrain", "epoch": ep, "recon_loss": tot / k}), flush=True)
        torch.save({"m": mv.state_dict(), "o": opt.state_dict(), "ep": ep + 1}, ck)
    torch.save(mv.state_dict(), f"{rundir}/pretrained.pt"); open(f"{rundir}/pretrain_done", "w").write("ok")

def collate_noTok(b):
    T = max(x.shape[1] for x, _ in b); eeg = np.zeros((len(b), NCH, T), np.float32)
    for i, (x, _) in enumerate(b): eeg[i, :, :x.shape[1]] = x
    return torch.from_numpy(eeg), torch.tensor([x.shape[1] for x, _ in b])

class Model(nn.Module):
    def __init__(self):
        super().__init__()
        from transformers import AutoModelForSeq2SeqLM
        self.mv = MultiView(); self.bart = AutoModelForSeq2SeqLM.from_pretrained(LM, dtype=torch.float32)
    def forward(self, eeg, ln, labels):
        e, m, *_ = self.mv.encode(eeg, ln); return self.bart(inputs_embeds=e, attention_mask=m, labels=labels).loss

def finetune(seed, rundir, epochs, dev, bs=16):
    from transformers import AutoTokenizer
    if os.path.exists(f"{rundir}/train_done.json"): return
    tok = AutoTokenizer.from_pretrained(LM); torch.manual_seed(seed)
    m = Model().to(dev); m.mv.load_state_dict(torch.load(f"{rundir}/pretrained.pt", map_location=dev))
    opt = torch.optim.AdamW([{"params": m.mv.parameters(), "lr": 3e-4}, {"params": m.bart.parameters(), "lr": 3e-5}], weight_decay=1e-2)
    dl = {p: DataLoader(DS(s), bs, shuffle=(p == "train"), collate_fn=collate(tok), num_workers=2) for p, s in (("train", "train"), ("dev", "val"))}
    ep0, best, log = 0, 1e9, []
    ck = f"{rundir}/last.pt"
    if os.path.exists(ck):
        c = torch.load(ck, map_location=dev, weights_only=False); m.load_state_dict(c["m"]); opt.load_state_dict(c["o"]); ep0, best, log = c["ep"], c["best"], c["log"]
    for ep in range(ep0, epochs):
        t0 = time.time(); r = {}
        for ph in ("train", "dev"):
            m.train(ph == "train"); tot = k = 0
            for eeg, ln, lab, _ in dl[ph]:
                with torch.set_grad_enabled(ph == "train"), torch.autocast("cuda", dtype=torch.bfloat16):
                    loss = m(eeg.to(dev), ln.to(dev), lab.to(dev))
                if ph == "train": opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
                tot += loss.item() * len(eeg); k += len(eeg)
            r[ph] = tot / k
        if r["dev"] < best: best = r["dev"]; torch.save(m.state_dict(), f"{rundir}/best.pt")
        log.append({"stage": "finetune", "epoch": ep, **r, "best": best, "sec": time.time() - t0}); print(json.dumps(log[-1]), flush=True)
        json.dump(log, open(f"{rundir}/train_log.json", "w"))
        torch.save({"m": m.state_dict(), "o": opt.state_dict(), "ep": ep + 1, "best": best, "log": log}, ck)
    open(f"{rundir}/train_done.json", "w").write(json.dumps({"best_dev": best}))

@torch.no_grad()
def predict(seed, rundir, outroot, dev, limit=None, kind=None):
    from transformers import AutoTokenizer
    from evalkit import report
    tok = AutoTokenizer.from_pretrained(LM)
    m = Model().to(dev); m.load_state_dict(torch.load(f"{rundir}/best.pt", map_location=dev)); m.eval()
    dl = DataLoader(DS("test"), 8, shuffle=False, collate_fn=collate(tok)); preds, refs = [], []
    if kind:
        from eqnet.noise import apply_input
        gen = torch.Generator(device=dev); gen.manual_seed(1234)
    for i, (eeg, ln, _, texts) in enumerate(dl):
        if limit and i >= limit: break
        eeg, ln = eeg.to(dev), ln.to(dev)
        if kind: eeg = apply_input(eeg, kind, FS, ln, gen)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            e, mask, *_ = m.mv.encode(eeg, ln)
            out = m.bart.generate(inputs_embeds=e, attention_mask=mask, max_length=MAXTXT, num_beams=5, do_sample=False, repetition_penalty=5.0, early_stopping=True)
        preds += [t.strip() for t in tok.batch_decode(out, skip_special_tokens=True)]; refs += texts
    report(f"{outroot}/{tag(seed)}" + (f"/in-{kind}" if kind else ""), "multiview", LEVEL, preds, refs, lang=LANG)

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--seed", type=int, default=43); ap.add_argument("--pre-epochs", type=int, default=20)
    ap.add_argument("--epochs", type=int, default=40); ap.add_argument("--stage", default="all"); ap.add_argument("--dataset", default="zuco"); ap.add_argument("--out", default="outputs/multiview"); ap.add_argument("--level", default="sentence")
    ap.add_argument("--noise", action="store_true", help="also decode gaussian / pink / emg inputs"); a = ap.parse_args()
    configure(a.dataset, a.level)
    rd = f"{a.out}/{tag(a.seed)}"; os.makedirs(rd, exist_ok=True); dev = torch.device("cuda")
    pretrain(a.seed, rd, a.pre_epochs, dev); finetune(a.seed, rd, a.epochs, dev)
    for k in (("gaussian", "pink", "emg") if a.noise else ()): predict(a.seed, rd, f"{rd}/test", dev, kind=k)
    predict(a.seed, rd, f"{rd}/test", dev)
