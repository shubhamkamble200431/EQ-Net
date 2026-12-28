import torch
import torch.nn as nn
from transformers import AutoTokenizer, BartForConditionalGeneration
from transformers.modeling_outputs import BaseModelOutput


class BartDecoder(nn.Module):
    def __init__(self, name, train_mode=False):
        super().__init__()
        self.tokenizer = AutoTokenizer.from_pretrained(name)
        self.model = BartForConditionalGeneration.from_pretrained(name)
        self.d_model = self.model.config.d_model
        self.train_mode = train_mode
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.model.eval()

    def train(self, mode=True):
        super().train(mode)
        self.model.train(bool(mode and self.train_mode))
        return self

    @staticmethod
    def encoder_mask(prefix, token_mask):
        if token_mask is None:
            return torch.ones(prefix.shape[:2], dtype=torch.long, device=prefix.device)
        return token_mask.long()

    def loss(self, prefix, labels, token_mask=None):
        return self.model(encoder_outputs=BaseModelOutput(last_hidden_state=prefix),
                          attention_mask=self.encoder_mask(prefix, token_mask), labels=labels).loss

    def logits(self, prefix, labels, token_mask=None):
        return self.model(encoder_outputs=BaseModelOutput(last_hidden_state=prefix),
                          attention_mask=self.encoder_mask(prefix, token_mask), labels=labels).logits

    @torch.no_grad()
    def generate(self, prefix, cfg, n_return, token_mask=None, length_penalty=1.2, logits_processor=None):
        kwargs = dict(num_beams=cfg["num_beams"], num_return_sequences=n_return, max_new_tokens=cfg["max_new_tokens"],
                      no_repeat_ngram_size=3, repetition_penalty=cfg["repetition_penalty"], early_stopping=True,
                      length_penalty=length_penalty)
        if logits_processor is not None:
            kwargs["logits_processor"] = logits_processor
        out = self.model.generate(encoder_outputs=BaseModelOutput(last_hidden_state=prefix),
                                  attention_mask=self.encoder_mask(prefix, token_mask), **kwargs)
        return self.tokenizer.batch_decode(out, skip_special_tokens=True)

    @torch.no_grad()
    def text_embed(self, input_ids, attn_mask):
        h = self.model.get_encoder()(input_ids=input_ids, attention_mask=attn_mask).last_hidden_state
        m = attn_mask.unsqueeze(-1).to(h.dtype)
        return ((h * m).sum(1) / m.sum(1).clamp(min=1)).float()
