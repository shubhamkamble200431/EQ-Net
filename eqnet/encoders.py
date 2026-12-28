import torch
import torch.nn as nn
import torch.nn.functional as F


class TransformerHead(nn.Module):
    def __init__(self, d, n_tokens, heads, layers, dropout):
        super().__init__()
        self.cls_tok = nn.Parameter(torch.zeros(1, 1, d))
        nn.init.trunc_normal_(self.cls_tok, std=0.02)
        self.pos = nn.Embedding(n_tokens + 1, d)
        self.drop = nn.Dropout(dropout)
        layer = nn.TransformerEncoderLayer(d, heads, d * 4, dropout, activation="gelu", batch_first=True, norm_first=True)
        self.tf = nn.TransformerEncoder(layer, layers)
        self.norm = nn.LayerNorm(d)

    def forward(self, tokens, pad_mask=None):
        B = tokens.shape[0]
        x = torch.cat([self.cls_tok.expand(B, -1, -1), tokens], dim=1)
        x = self.drop(x + self.pos(torch.arange(x.shape[1], device=x.device)))
        if pad_mask is not None:
            pad_mask = torch.cat([pad_mask.new_zeros(B, 1), pad_mask], dim=1)
        x = self.norm(self.tf(x, src_key_padding_mask=pad_mask))
        return x[:, 0], x[:, 1:]


class ElectrodeQueryEncoder(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        d, heads, p = cfg["d_eeg"], cfg["n_eeg_heads"], cfg["dropout"]
        self.patch = cfg["eq_patch"]
        n_patches = -(-cfg["max_time"] // self.patch)
        self.embed = nn.Linear(self.patch, d)
        self.chan_emb = nn.Parameter(torch.randn(1, cfg["n_channels"], 1, d) * 0.02)
        self.time_emb = nn.Parameter(torch.randn(1, 1, n_patches, d) * 0.02)
        self.queries = nn.Parameter(torch.randn(1, cfg["n_tokens"], d) * 0.02)
        self.drop = nn.Dropout(p)
        self.norm_q, self.norm_mem = nn.LayerNorm(d), nn.LayerNorm(d)
        self.xattn = nn.MultiheadAttention(d, heads, dropout=p, batch_first=True)
        self.norm_ff = nn.LayerNorm(d)
        self.ff = nn.Sequential(nn.Linear(d, d * 4), nn.GELU(), nn.Dropout(p), nn.Linear(d * 4, d), nn.Dropout(p))
        layer = nn.TransformerEncoderLayer(d, heads, d * 4, p, activation="gelu", batch_first=True, norm_first=True)
        self.tf = nn.TransformerEncoder(layer, cfg["n_eeg_layers"])
        self.norm = nn.LayerNorm(d)

    def forward(self, x):
        B, C, T = x.shape
        x = F.pad(x, (0, -T % self.patch))
        patches = x.unfold(2, self.patch, self.patch)
        P = patches.shape[2]
        pad = patches.abs().amax(dim=(1, 3)) == 0
        pad = pad & ~pad.all(1, keepdim=True)
        mem = self.embed(patches) + self.chan_emb + self.time_emb[:, :, :P]
        mem = self.norm_mem(self.drop(mem)).reshape(B, C * P, -1)
        pad = pad.unsqueeze(1).expand(B, C, P).reshape(B, C * P)
        q = self.queries.expand(B, -1, -1)
        q = q + self.drop(self.xattn(self.norm_q(q), mem, mem, key_padding_mask=pad, need_weights=False)[0])
        q = q + self.ff(self.norm_ff(q))
        tok = self.norm(self.tf(q))
        return tok.mean(dim=1), tok


class WordLevelEncoder(nn.Module):
    def __init__(self, base, cfg):
        super().__init__()
        self.base = base
        self.k = cfg["n_tokens"]
        d = cfg["d_eeg"]
        self.word_pos = nn.Embedding(cfg["max_words"], d)
        self.head = TransformerHead(d, cfg["max_words"] * self.k, cfg["n_eeg_heads"], cfg["word_layers"], cfg["dropout"])
        self.token_mask = None

    def forward(self, eeg):
        B, W, C, T = eeg.shape
        valid = eeg.abs().flatten(2).amax(-1) > 0
        if not valid.any():
            valid = valid.clone()
            valid[:, 0] = True
        _, tok = self.base(eeg[valid])
        full = tok.new_zeros(B, W, self.k, tok.shape[-1])
        full[valid] = tok
        full = full + self.word_pos(torch.arange(W, device=eeg.device))[None, :, None, :]
        pad = (~valid).unsqueeze(-1).expand(B, W, self.k).reshape(B, W * self.k)
        self.token_mask = ~pad
        return self.head(full.reshape(B, W * self.k, -1), pad)


def build_encoder(cfg):
    base = ElectrodeQueryEncoder(cfg)
    return WordLevelEncoder(base, cfg) if cfg["level"] == "word" else base
