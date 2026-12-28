import math

import torch
import torch.nn as nn


class LoRALinear(nn.Module):
    def __init__(self, base, r=8, alpha=16.0, dropout=0.05):
        super().__init__()
        self.base = base
        self.lora_A = nn.Linear(base.in_features, r, bias=False)
        self.lora_B = nn.Linear(r, base.out_features, bias=False)
        self.scale = alpha / r
        self.drop = nn.Dropout(dropout)
        nn.init.kaiming_uniform_(self.lora_A.weight, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B.weight)

    @property
    def weight(self):
        return self.base.weight

    @property
    def bias(self):
        return self.base.bias

    def forward(self, x):
        return self.base(x) + self.lora_B(self.lora_A(self.drop(x))) * self.scale


def quantize_frozen_linears(bart):
    import bitsandbytes as bnb

    for layer in bart.model.decoder.layers:
        for module, names in ((layer.self_attn, ("q_proj", "k_proj", "v_proj", "out_proj")), (layer, ("fc1", "fc2"))):
            for name in names:
                lin = getattr(module, name)
                q = bnb.nn.Linear4bit(lin.in_features, lin.out_features, bias=lin.bias is not None,
                                      compute_dtype=torch.float32,
                                      compress_statistics=True, quant_type="nf4")
                q.weight = bnb.nn.Params4bit(lin.weight.data.clone(), requires_grad=False,
                                             compress_statistics=True, quant_type="nf4")
                if lin.bias is not None:
                    q.bias = nn.Parameter(lin.bias.data.clone(), requires_grad=False)
                setattr(module, name, q)


def apply_decoder_lora(bart, cfg, targets=("q_proj", "v_proj")):
    if cfg.get("quantize", True):
        quantize_frozen_linears(bart)
    r, alpha, p = int(cfg.get("r", 8)), float(cfg.get("alpha", 16)), float(cfg.get("dropout", 0.05))
    for layer in bart.model.decoder.layers:
        for attn in (layer.self_attn, layer.encoder_attn):
            for name in targets:
                setattr(attn, name, LoRALinear(getattr(attn, name), r, alpha, p))


def is_lora_param(name):
    return ".lora_" in name


def is_cross_attention_param(name):
    return ".decoder.layers." in name and (".encoder_attn." in name or ".encoder_attn_layer_norm." in name)
