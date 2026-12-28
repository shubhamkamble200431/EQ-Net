
import glob, os, torch
class ZhPegasusTok:
    def __init__(self, path):
        self.v = {l.rstrip("\n"): i for i, l in enumerate(open(os.path.join(path, "vocab.txt"), encoding="utf-8"))}
        self.inv = {i: t for t, i in self.v.items()}; self.unk = self.v["[UNK]"]; self.eos = 1; self.pad = 0
    def __call__(self, texts, truncation=True, max_length=64, padding=True, return_tensors="pt"):
        ids = [[self.v.get(c, self.unk) for c in "".join(t.split())][: max_length - 1] + [self.eos] for t in texts]
        n = max(map(len, ids))
        return {"input_ids": torch.tensor([x + [self.pad] * (n - len(x)) for x in ids]), "attention_mask": torch.tensor([[1] * len(x) + [0] * (n - len(x)) for x in ids])}
    def batch_decode(self, out, skip_special_tokens=True):
        res = []
        for row in out.tolist():
            s = []
            for i in row:
                if i == self.eos: break
                if i == self.pad or i not in self.inv or self.inv[i].startswith("[unused") or i == self.unk: continue
                s.append(self.inv[i])
            res.append("".join(s))
        return res
def load(model_id):
    from huggingface_hub import snapshot_download
    return ZhPegasusTok(snapshot_download(model_id))
