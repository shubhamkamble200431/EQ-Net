import pickle

import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset


class EEGTextDataset(Dataset):
    def __init__(self, path, cfg):
        with open(path, "rb") as f:
            raw = pickle.load(f)
        self.word_level = cfg["level"] == "word"
        self.max_time = cfg["max_time"]
        self.max_words = cfg.get("max_words", 0)
        if self.word_level:
            def valid(e):
                return e.ndim == 3 and e.shape[1] == cfg["n_channels"] and e.shape[0] >= 1
        else:
            def valid(e):
                return e.ndim == 2 and e.shape[0] == cfg["n_channels"] and e.shape[1] >= cfg["min_time"]
        self.samples = [s for s in raw if s.get("eeg") is not None and valid(s["eeg"]) and str(s.get("content", "")).strip()]

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        s = self.samples[i]
        eeg = torch.from_numpy(s["eeg"].astype("float32"))
        eeg = (eeg - eeg.mean()) / (eeg.std() + 1e-6)
        if self.word_level:
            eeg = eeg[: self.max_words, :, : self.max_time]
        else:
            eeg = eeg[:, : self.max_time]
        return {"eeg": eeg, "text": str(s["content"]).strip()}


def make_collate_fn(tokenizer, max_text_len):
    def collate(batch):
        if batch[0]["eeg"].ndim == 3:
            eegs = [b["eeg"] for b in batch]
            lengths = torch.tensor([e.shape[0] for e in eegs])
            eeg = pad_sequence(eegs, batch_first=True)
        else:
            eegs = [b["eeg"].transpose(0, 1) for b in batch]
            lengths = torch.tensor([e.shape[0] for e in eegs])
            eeg = pad_sequence(eegs, batch_first=True).transpose(1, 2)
        texts = [b["text"] for b in batch]
        tok = tokenizer(texts, truncation=True, max_length=max_text_len, padding=True, return_tensors="pt")
        ids, mask = tok["input_ids"], tok["attention_mask"]
        return {"eeg": eeg, "lengths": lengths, "input_ids": ids, "attn_mask": mask,
                "labels": ids.masked_fill(mask == 0, -100), "texts": texts}

    return collate
