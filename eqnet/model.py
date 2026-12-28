import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import LogitsProcessor, LogitsProcessorList

from .decoder import BartDecoder
from .encoders import build_encoder
from .lora import apply_decoder_lora
from .noise import apply_input


class Bridge(nn.Module):
    def __init__(self, d_in, d_out):
        super().__init__()
        self.proj = nn.Sequential(nn.Linear(d_in, d_out), nn.LayerNorm(d_out))

    def forward(self, x):
        return self.proj(x)


def _mlp(i, o):
    return nn.Sequential(nn.Linear(i, o), nn.GELU(), nn.Linear(o, o), nn.LayerNorm(o))


class ContrastiveHead(nn.Module):
    def __init__(self, d_eeg, d_text, cfg):
        super().__init__()
        self.eeg_proj, self.txt_proj = _mlp(d_eeg, cfg["d_align"]), _mlp(d_text, cfg["d_align"])
        self.tau, self.hard_neg = cfg["infonce_temp"], cfg["hard_neg_weight"]

    def forward(self, z_eeg, z_text, z_noise=None):
        e = F.normalize(self.eeg_proj(z_eeg).float(), dim=-1)
        t = F.normalize(self.txt_proj(z_text).float(), dim=-1)
        logits = (e @ t.T / self.tau).clamp(-10, 10)
        y = torch.arange(e.shape[0], device=e.device)
        loss = (F.cross_entropy(logits, y) + F.cross_entropy(logits.T, y)) / 2
        if z_noise is not None:
            n = F.normalize(self.eeg_proj(z_noise).float(), dim=-1)
            loss = loss + self.hard_neg * F.relu((n * t).sum(-1) / self.tau).clamp(max=10).mean()
        return loss

    @torch.no_grad()
    def cosine_sim(self, z_eeg, z_text):
        e = F.normalize(self.eeg_proj(z_eeg).float(), dim=-1)
        t = F.normalize(self.txt_proj(z_text).float(), dim=-1)
        return (e * t).sum(-1)


class NoisePushLoss(nn.Module):
    def __init__(self, d, margin):
        super().__init__()
        self.margin, self.proj = margin, _mlp(d, d // 2)

    def forward(self, z_real, z_noise):
        r = F.normalize(self.proj(z_real).float(), dim=-1)
        n = F.normalize(self.proj(z_noise).float(), dim=-1)
        sim = (r * n).sum(-1)
        return F.relu(sim + self.margin).mean(), sim.mean().item()


class MinLength(LogitsProcessor):
    def __init__(self, min_len, eos_id, n_beams):
        self.min_len, self.eos, self.k = min_len, eos_id, n_beams

    def __call__(self, input_ids, scores):
        floor = self.min_len.repeat_interleave(self.k).to(scores.device)
        scores[(input_ids.shape[1] - 2) < floor, self.eos] = -float("inf")
        return scores


class EEG2Text(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.eeg_encoder = build_encoder(cfg)
        self.decoder = BartDecoder(cfg["decoder_name"], cfg.get("decoder_dropout", False))
        if cfg.get("lora"):
            apply_decoder_lora(self.decoder.model, cfg["lora"])
        self.tokenizer = self.decoder.tokenizer
        self.bridge = Bridge(cfg["d_eeg"], self.decoder.d_model)
        self.contra_head = ContrastiveHead(cfg["d_eeg"], self.decoder.d_model, cfg)
        self.noise_push = NoisePushLoss(cfg["d_eeg"], cfg["noise_margin"])

    def encode(self, eeg):
        cls, tokens = self.eeg_encoder(eeg)
        token_mask = getattr(self.eeg_encoder, "token_mask", None)
        return cls, self.bridge(tokens), token_mask

    def _noise(self, eeg, lengths):
        sfreq = self.cfg["sfreq"]
        if self.cfg.get("push_noise", "gaussian") != "mix":
            return apply_input(eeg, "gaussian", sfreq, lengths)
        kinds = torch.stack([apply_input(eeg, k, sfreq, lengths) for k in ("gaussian", "pink", "emg")])
        pick = torch.randint(0, 3, (eeg.shape[0],), device=eeg.device)
        return kinds[pick, torch.arange(eeg.shape[0], device=eeg.device)]

    def forward(self, eeg, input_ids, attn_mask, labels, lengths=None):
        cls, prefix, token_mask = self.encode(eeg)
        gen_loss = self.decoder.loss(prefix, labels, token_mask)
        z_text = self.decoder.text_embed(input_ids, attn_mask)
        if self.cfg["lambda_push"] == 0 and self.cfg["hard_neg_weight"] == 0:
            contra = self.contra_head(cls, z_text)
            push, cos = gen_loss.new_zeros(()), 0.0
        else:
            cls_noise, _ = self.eeg_encoder(self._noise(eeg, lengths))
            contra = self.contra_head(cls, z_text, cls_noise)
            push, cos = self.noise_push(cls, cls_noise)
        total = gen_loss + self.cfg["lambda_contra"] * contra + self.cfg["lambda_push"] * push
        return {"loss": total, "gen_loss": gen_loss.item(), "contra_loss": contra.item(),
                "push_loss": push.item(), "cos_sim": cos}

    @torch.no_grad()
    def candidates(self, eeg, min_len=None, length_penalty=1.2):
        B, k = eeg.shape[0], self.cfg["num_beams"]
        cls, prefix, token_mask = self.encode(eeg)
        processors = None
        if min_len is not None:
            processors = LogitsProcessorList([MinLength(min_len, self.tokenizer.eos_token_id, k)])
        cands = self.decoder.generate(prefix, self.cfg, k, token_mask, length_penalty, processors)
        if self.cfg.get("lang") == "zh":
            cands = ["".join(c.split()) for c in cands]
        enc = self.tokenizer(cands, return_tensors="pt", max_length=128, truncation=True, padding=True).to(eeg.device)
        z = self.decoder.text_embed(enc["input_ids"], enc["attention_mask"]).view(B, k, -1)
        cos = self.contra_head.cosine_sim(cls.unsqueeze(1).expand(-1, k, -1).reshape(B * k, -1), z.reshape(B * k, -1))
        return [cands[b * k:(b + 1) * k] for b in range(B)], cos.view(B, k).float().cpu()

    @torch.no_grad()
    def decode(self, eeg, min_len=None):
        cands, cos = self.candidates(eeg, min_len)
        return [c[int(cos[i].argmax())] for i, c in enumerate(cands)]

    def trainable_params(self):
        return [p for p in self.parameters() if p.requires_grad]
