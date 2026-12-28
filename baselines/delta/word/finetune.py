import os as _os, sys as _sys
HERE = _os.path.dirname(_os.path.abspath(__file__))
_os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
from transformers import PreTrainedModel as _PTM
if not hasattr(_PTM, "all_tied_weights_keys"): _PTM.all_tied_weights_keys = {}
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, Subset
from transformers import AutoModelForCausalLM, AutoConfig, BitsAndBytesConfig, AutoTokenizer
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training,PeftModel ,TaskType
import pandas as pd
import shutil
import os
import numpy as np
from torch.nn import CrossEntropyLoss
from torch.utils.data import random_split
import random
import itertools
import gc
import nltk
from rouge_score import rouge_scorer
import jiwer
from sklearn.model_selection import train_test_split
import time
from tqdm import tqdm
from pydantic import BaseModel, Field
from typing import Optional, Dict, Any, List
import math
from pathlib import Path
import csv
from safetensors.torch import load_file

SEED = int(_os.environ.get("SEED", 43))
CKPT_ROOT = f"/ckpt_s{SEED}"
def set_seeds(seed_value):
    random.seed(seed_value)
    np.random.seed(seed_value)
    torch.manual_seed(seed_value)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed_value)
        torch.cuda.manual_seed_all(seed_value)

set_seeds(SEED)
print(f"모든 라이브러리의 시드가 {SEED}로 고정되었습니다.")

class EEGDataset(Dataset):
    def __init__(self, data_dir=HERE + "/data/word-sentence.parquet"):
        df = pd.read_parquet(data_dir)
        raw = df["eeg"].tolist()

        word_arrays = []
        for idx, x in enumerate(raw):

            vecs = x[:-1] if len(x) > 1 else x

            words = []
            for v in vecs:
                arr = np.asarray(v, dtype=np.float32).ravel()
                assert arr.ndim == 1, f"벡터 차원 오류: {arr.shape}"
                words.append(arr)
            stacked = np.stack(words, axis=0)
            word_arrays.append(stacked)

        all_words = np.vstack(word_arrays)

        all_words = np.nan_to_num(
            all_words, nan=0.0, posinf=0.0, neginf=0.0
        )
        self.split = df["split"].to_numpy()
        _trw = np.vstack([w for w, p in zip(word_arrays, self.split) if p == "train"])
        mu  = _trw.mean(axis=0, keepdims=True)
        std = _trw.std(axis=0, keepdims=True) + 1e-8

        self.eeg_seqs = []
        for idx, arr in enumerate(word_arrays):
            normed = (arr - mu) / std
            self.eeg_seqs.append(torch.from_numpy(normed))

        self.texts = [
            toks[-1] if isinstance(toks, (list, np.ndarray)) else toks
            for toks in df["text"].tolist()
        ]

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        return self.eeg_seqs[idx], self.texts[idx]

class ConvEEGEncoder(nn.Module):

    def __init__(self, input_dim=840, latent_dim=128, hidden=256):
        super().__init__()
        self.conv_stack = nn.Sequential(
            nn.Conv1d(1, hidden, kernel_size=3, padding=1), nn.ReLU(),
            nn.Conv1d(hidden, latent_dim, kernel_size=3, padding=1), nn.ReLU()
        )
        self.pool = nn.AdaptiveAvgPool1d(1)

    def forward(self, x):
        x = x.unsqueeze(1)
        z = self.conv_stack(x)
        z = self.pool(z).squeeze(-1)
        return z

class RVQ(nn.Module):
    def __init__(self, num_quantizers, num_embeddings, embedding_dim, commitment_cost=0.25):
        super().__init__()
        self.num_quantizers = num_quantizers
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.commitment_cost = commitment_cost

        self.codebooks = nn.ModuleList([
            nn.Embedding(self.num_embeddings, self.embedding_dim) for _ in range(self.num_quantizers)
        ])

        for i, codebook in enumerate(self.codebooks):
            nn.init.uniform_(codebook.weight, -1.0 / self.num_embeddings, 1.0 / self.num_embeddings)

    def forward(self, z_e):
        B, L, D = z_e.shape
        z_e_flat = z_e.reshape(-1, D)

        all_quantized_stages = []
        all_indices = []
        residual = z_e_flat

        for i in range(self.num_quantizers):
            codebook = self.codebooks[i]

            distances = torch.sum(residual**2, dim=1, keepdim=True) \
                        - 2 * torch.matmul(residual, codebook.weight.t()) \
                        + torch.sum(codebook.weight**2, dim=1, keepdim=True).t()

            current_indices = torch.argmin(distances, dim=1)
            all_indices.append(current_indices)

            quantized_vector = codebook(current_indices)

            all_quantized_stages.append(quantized_vector.reshape(B, L, D))

            residual = residual - quantized_vector.detach()

        final_quantized_output = torch.stack(all_quantized_stages, dim=0).sum(dim=0)

        stacked_indices = torch.stack(all_indices, dim=1).reshape(B, L, self.num_quantizers)

        return final_quantized_output, stacked_indices

class RVQTokenizer(nn.Module):
    def __init__(self,
                 feat=840,
                 latent=128,
                 n_q=12,
                 n_emb=512,
                 hidden=256,
                 TOKENIZER_CHECKPOINT_PATH = HERE + "/model/rvq_best_model_word_12_512.pt"
                 ):
        super().__init__()
        self.n_q = n_q
        self.n_emb = n_emb

        self.enc = ConvEEGEncoder(feat, latent, hidden)
        self.rvq = RVQ(num_quantizers=n_q, num_embeddings=n_emb, embedding_dim=latent)

        checkpoint = torch.load(TOKENIZER_CHECKPOINT_PATH, map_location="cpu")
        self.enc.load_state_dict(checkpoint["encoder"])
        for i, cb_weight_tensor in enumerate(checkpoint["codebooks"]):
            self.rvq.codebooks[i].weight.data = cb_weight_tensor

    @torch.no_grad()
    def forward(self, x):
        z = self.enc(x)
        quantized_vector, token_indices = self.rvq(z.unsqueeze(1))
        zq = quantized_vector
        indices = token_indices

        return zq, indices

class UnifiedEEGTextTokenizer:
    def __init__(self,
                rvq_tokenizer_instance,
                llada_text_tokenizer_instance,
                max_seq_length,
                v_text_original,
                eeg_token_length,
                ):

        self.rvq_tokenizer = rvq_tokenizer_instance
        self.llada_text_tokenizer = llada_text_tokenizer_instance
        self.max_seq_length = max_seq_length
        self.v_text_original = v_text_original
        self.eeg_token_length = eeg_token_length

        self.bos_token_id = torch.tensor([self.llada_text_tokenizer.bos_token_id], dtype=torch.long, device=config.system.DEVICE)
        self.eos_token_id = torch.tensor([self.llada_text_tokenizer.eos_token_id], dtype=torch.long, device=config.system.DEVICE)
        self.pad_token_id = self.llada_text_tokenizer.pad_token_id if self.llada_text_tokenizer.pad_token_id is not None else self.llada_text_tokenizer.eos_token_id

        self.user_prompt_intro_ids = self.llada_text_tokenizer.encode(
                "<start_id>user<end_id>\n",
                add_special_tokens=False,
                return_tensors="pt"
            ).squeeze(0).to(config.system.DEVICE)

        self.assistant_prompt_intro_ids = self.llada_text_tokenizer.encode(
                "<eot_id><start_id>assistant<end_id>\n",
                add_special_tokens=False,
                return_tensors="pt"
            ).squeeze(0).to(config.system.DEVICE)

        print(f"Unified Tokenizer Initialized:")
        print(f"  BOS ID: {self.bos_token_id.item()}")
        print(f"  EOS ID: {self.eos_token_id.item()}")
        print(f"  PAD ID: {self.pad_token_id}")
        print(f"  User Prompt Intro IDs ({len(self.user_prompt_intro_ids)} tokens): {self.user_prompt_intro_ids.tolist()}")
        print(f"  Assistant Prompt Intro IDs ({len(self.assistant_prompt_intro_ids)} tokens): {self.assistant_prompt_intro_ids.tolist()}")

    def process_single_sample(self, eeg_seq, assistant_response_text):

        device = config.system.DEVICE

        local_indices = []
        with torch.no_grad():
            for w in eeg_seq.to(device):
                _, idx = self.rvq_tokenizer(w.unsqueeze(0))
                local_indices.append(idx.squeeze(0).squeeze(0))

        local_indices = torch.cat(local_indices, dim=0)

        global_eeg_ids = (local_indices + self.v_text_original).to(device)

        fixed_len = (
            len(self.bos_token_id)
          + len(self.user_prompt_intro_ids)
          + len(self.assistant_prompt_intro_ids)
          + len(self.eos_token_id)
        )

        max_resp = self.max_seq_length - fixed_len - global_eeg_ids.numel()
        if max_resp < 1:

            global_eeg_ids = global_eeg_ids[: self.max_seq_length - fixed_len - 1]
            max_resp = 1

        tok = self.llada_text_tokenizer(
            assistant_response_text,
            max_length=max_resp,
            truncation=True,
            add_special_tokens=False,
            return_tensors="pt"
        )
        assistant_ids = tok.input_ids.squeeze(0).to(device)

        input_ids = torch.cat([
            self.bos_token_id,
            self.user_prompt_intro_ids,
            global_eeg_ids,
            self.assistant_prompt_intro_ids,
            assistant_ids,
            self.eos_token_id
        ], dim=0)

        prompt_len = (
            len(self.bos_token_id)
          + len(self.user_prompt_intro_ids)
          + global_eeg_ids.numel()
          + len(self.assistant_prompt_intro_ids)
        )

        labels = input_ids.clone()
        labels[:prompt_len] = -100

        cur_len = input_ids.numel()
        if cur_len < self.max_seq_length:
            pad_len = self.max_seq_length - cur_len
            pad = torch.full((pad_len,), self.pad_token_id, dtype=torch.long, device=device)
            input_ids    = torch.cat([input_ids, pad], dim=0)
            labels       = torch.cat([labels, torch.full((pad_len,), -100, dtype=torch.long, device=device)], dim=0)
            attn_mask    = torch.cat([torch.ones(cur_len, dtype=torch.long, device=device),
                                      torch.zeros(pad_len, dtype=torch.long, device=device)], dim=0)
        else:
            input_ids    = input_ids[:self.max_seq_length]
            labels       = labels[:self.max_seq_length]
            attn_mask    = torch.ones(self.max_seq_length, dtype=torch.long, device=device)

        return {
            "input_ids": input_ids,
            "attention_mask": attn_mask,
            "labels": labels,
            "prompt_lengths": torch.tensor(prompt_len, dtype=torch.long, device=device)
        }

    def build_chat_template_prompt(self, eeg_seq):
        device = config.system.DEVICE

        local_indices = []
        with torch.no_grad():
            for w in eeg_seq.to(device):
                _, idx = self.rvq_tokenizer(w.unsqueeze(0))
                local_indices.append(idx.squeeze(0).squeeze(0))
        global_eeg_ids = (torch.cat(local_indices, dim=0) + self.v_text_original).to(device)

        input_ids = torch.cat([
            self.bos_token_id,
            self.user_prompt_intro_ids,
            global_eeg_ids,
            self.assistant_prompt_intro_ids
        ], dim=0)

        return {
            "input_ids": input_ids.unsqueeze(0),
            "attention_mask": torch.ones_like(input_ids).unsqueeze(0),
            "prompt_len": input_ids.numel()
        }

class DataCollatorForEEGTextSFT:
    def __init__(self, unified_tokenizer_instance):
        self.unified_tokenizer = unified_tokenizer_instance

    def __call__(self, batch_of_samples):
        processed_samples = []
        for eeg_tensor, assistant_response_text in batch_of_samples:
            if eeg_tensor is None or assistant_response_text is None:
                continue
            processed_samples.append(self.unified_tokenizer.process_single_sample(eeg_tensor, assistant_response_text))

        if not processed_samples:

            return None

        batched_input_ids = torch.stack([s["input_ids"] for s in processed_samples])
        batched_attention_mask = torch.stack([s["attention_mask"] for s in processed_samples])
        batched_labels = torch.stack([s["labels"] for s in processed_samples])
        batched_prompt_lengths = torch.stack([s["prompt_lengths"] for s in processed_samples])

        return {
            "input_ids": batched_input_ids,
            "attention_mask": batched_attention_mask,
            "labels": batched_labels,
            "prompt_lengths": batched_prompt_lengths
        }

def forward_process(input_ids, llada_mask_token_id=126336, eps=1e-3):

    b, l = input_ids.shape
    t = torch.rand(b, device=input_ids.device)
    p_mask = (1 - eps) * t + eps
    p_mask_expanded = p_mask[:, None].repeat(1, l)

    masked_indices_bool = torch.rand((b, l), device=input_ids.device) < p_mask_expanded

    noisy_batch = torch.where(masked_indices_bool, llada_mask_token_id, input_ids)

    return noisy_batch, masked_indices_bool, p_mask_expanded

class EEGTextLLaDA(nn.Module):
    def __init__(self,
                 llada_model_name=(HERE + "/llada_local"),
                 rvq_n_emb=512,
                 use_qlora=True,
                 qlora_r=16, qlora_alpha=32, qlora_dropout=0.05,
                 qlora_target_modules=("q_proj", "v_proj"),
                 pretrained_adapter_path=HERE + CKPT_ROOT + "/pretrain/overall_best_model/qlora_adapter"):
        super().__init__()

        bnb_cfg = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True
        ) if use_qlora else None

        self.llada_model = AutoModelForCausalLM.from_pretrained(
            llada_model_name,
            quantization_config=bnb_cfg,
            torch_dtype="auto",
            trust_remote_code=True,
        )

        v_text = self.llada_model.config.vocab_size
        new_vocab = v_text + rvq_n_emb + 1
        self.llada_model.resize_token_embeddings(new_vocab)
        self.global_eeg_mask_token_id = v_text + rvq_n_emb

        if use_qlora:
            self.llada_model = prepare_model_for_kbit_training(
                self.llada_model, use_gradient_checkpointing=False
            )

            if pretrained_adapter_path:
                print("Loading LoRA:", pretrained_adapter_path)
                self.llada_model = PeftModel.from_pretrained(
                    self.llada_model, pretrained_adapter_path, is_trainable=True
                )
            else:
                lora_cfg = LoraConfig(
                    r=qlora_r, lora_alpha=qlora_alpha, lora_dropout=qlora_dropout,
                    target_modules=list(qlora_target_modules),
                    bias="none", task_type=TaskType.CAUSAL_LM,
                )
                self.llada_model = get_peft_model(self.llada_model, lora_cfg)

            inp_emb = self.llada_model.base_model.model.model.transformer.wte
            inp_emb.weight.requires_grad_(True)

            for n, p in self.llada_model.named_parameters():
                if n.endswith("transformer.ff_out.weight"):
                    p.requires_grad = True

            pass

            print("\nTrainable flags (should be True)")
            for n, p in self.llada_model.named_parameters():
                if "wte" in n or n.endswith("ff_out.weight") or "lora_" in n:
                    print(f"{n:65} {p.requires_grad}")

            for n, p in self.llada_model.named_parameters():
                if n.endswith("transformer.ff_out.weight"):
                    p.requires_grad_(True)

            for n, p in self.llada_model.named_parameters():
                if n in (
                    "base_model.model.model.transformer.wte.weight",
                    "base_model.model.model.transformer.ff_out.weight",
                ):
                    assert p.requires_grad, f"{n} is frozen!"

    def forward(self, input_ids, attention_mask=None, labels=None):
        outputs = self.llada_model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=labels,
            return_dict=True
        )
        return outputs

def train_loop(
    model, train_dataloader, optimizer, device,
    current_epoch, total_epochs,
    llada_mask_token_id, forward_process_fn,
    gradient_accumulation_steps=1, max_grad_norm=1.0,
    scheduler=None, log_interval=10
):
    model.train()
    total_epoch_loss = 0
    num_batches      = 0

    bar = tqdm(train_dataloader,
               desc=f"Epoch {current_epoch}/{total_epochs} [Train]",
               leave=False)

    for step, batch in enumerate(bar):
        if batch is None:
            continue

        input_ids  = batch["input_ids"].to(device)
        attn_mask  = batch["attention_mask"].to(device)
        pr_lengths = batch["prompt_lengths"].to(device)

        B, S = input_ids.shape

        noisy, mask_bool, p_mask = forward_process_fn(
            input_ids, llada_mask_token_id)

        prompt_bool = torch.arange(S, device=device)[None, :] < pr_lengths[:, None]
        resp_bool   = ~prompt_bool

        noisy = torch.where(prompt_bool, input_ids, noisy)
        loss_mask_bool = mask_bool & resp_bool

        outputs = model(noisy, attention_mask=attn_mask)
        logits  = outputs.logits

        loss = calculate_llada_custom_loss(
                logits, input_ids,
                loss_mask_bool, p_mask,
                device)

        loss_scaled = loss / gradient_accumulation_steps
        loss_scaled.backward()

        total_epoch_loss += loss.item()
        num_batches      += 1

        if (step + 1) % gradient_accumulation_steps == 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
            optimizer.step(); optimizer.zero_grad()
            if scheduler: scheduler.step()

        if (step + 1) % log_interval == 0:
            bar.set_postfix({'train_loss': f"{loss.item():.4f}"})

    return total_epoch_loss / max(num_batches, 1)

def validation_loop(model, val_dataloader, device,
                    forward_process_fn, llada_mask_token_id):

    model.eval()
    tot_loss, n_batches = 0.0, 0

    with torch.no_grad():
        for batch in tqdm(val_dataloader, desc="Val", leave=False):
            if batch is None:
                continue

            input_ids      = batch["input_ids"].to(device)
            attn_mask      = batch["attention_mask"].to(device)
            prompt_lengths = batch["prompt_lengths"].to(device)

            B, S = input_ids.shape

            noisy, mask_bool, p_mask = forward_process_fn(
                input_ids, llada_mask_token_id)

            prm_bool  = torch.arange(S, device=device)[None, :] < prompt_lengths[:, None]
            rsp_bool  = ~prm_bool
            noisy     = torch.where(prm_bool, input_ids, noisy)
            loss_bool = mask_bool & rsp_bool

            outputs = model(noisy, attention_mask=attn_mask)
            logits  = outputs.logits

            loss = calculate_llada_custom_loss(
                    logits, input_ids,
                    loss_bool, p_mask,
                    device)

            tot_loss += loss.item()
            n_batches += 1

    return tot_loss / max(n_batches, 1)

def quick_generate(model, tokenizer_wrap, eeg_tensor, gen_len=128,
                   steps=128, block=32, temp=0, cfg=0):

    prompt_pack = tokenizer_wrap.build_chat_template_prompt(eeg_tensor)
    prompt_ids  = prompt_pack["input_ids"].to(model.device)
    prompt_len  = prompt_pack["prompt_len"]

    out_ids = generate(model,
                       prompt=prompt_ids,
                       steps=steps, gen_length=gen_len,
                       block_length=block,
                       temperature=temp, cfg_scale=cfg)

    txt = tokenizer_wrap.llada_text_tokenizer.decode(
            out_ids[0, prompt_len:], skip_special_tokens=True)
    return txt.strip()

def add_gumbel_noise(logits, temperature):

    if temperature == 0:
        return logits
    logits = logits.to(torch.float64)
    noise = torch.rand_like(logits, dtype=torch.float64)
    gumbel_noise = (- torch.log(noise)) ** temperature
    return logits.exp() / gumbel_noise

def get_num_transfer_tokens(mask_index, steps):

    mask_num = mask_index.sum(dim=1, keepdim=True)

    base = mask_num // steps
    remainder = mask_num % steps

    num_transfer_tokens = torch.zeros(mask_num.size(0), steps, device=mask_index.device, dtype=torch.int64) + base

    for i in range(mask_num.size(0)):
        num_transfer_tokens[i, :remainder[i]] += 1

    return num_transfer_tokens

@ torch.no_grad()
def generate(model, prompt, steps=128, gen_length=128, block_length=128, temperature=0.,
             cfg_scale=0., remasking='low_confidence', mask_id=126336):

    x = torch.full((1, prompt.shape[1] + gen_length), mask_id, dtype=torch.long).to(model.device)
    x[:, :prompt.shape[1]] = prompt.clone()

    prompt_index = (x != mask_id)

    assert gen_length % block_length == 0
    num_blocks = gen_length // block_length

    assert steps % num_blocks == 0
    steps = steps // num_blocks

    for num_block in range(num_blocks):
        block_mask_index = (x[:, prompt.shape[1] + num_block * block_length: prompt.shape[1] + (num_block + 1) * block_length:] == mask_id)
        num_transfer_tokens = get_num_transfer_tokens(block_mask_index, steps)
        for i in range(steps):
            mask_index = (x == mask_id)
            if cfg_scale > 0.:
                un_x = x.clone()
                un_x[prompt_index] = mask_id
                x_ = torch.cat([x, un_x], dim=0)
                logits = model(x_).logits
                logits, un_logits = torch.chunk(logits, 2, dim=0)
                logits = un_logits + (cfg_scale + 1) * (logits - un_logits)
            else:
                logits = model(x).logits

            logits_with_noise = add_gumbel_noise(logits, temperature=temperature)
            x0 = torch.argmax(logits_with_noise, dim=-1)

            if remasking == 'low_confidence':
                p = F.softmax(logits.to(torch.float64), dim=-1)
                x0_p = torch.squeeze(
                    torch.gather(p, dim=-1, index=torch.unsqueeze(x0, -1)), -1)
            elif remasking == 'random':
                x0_p = torch.rand((x0.shape[0], x0.shape[1]), device=x0.device)
            else:
                raise NotImplementedError(remasking)

            x0_p[:, prompt.shape[1] + (num_block + 1) * block_length:] = -np.inf

            x0 = torch.where(mask_index, x0, x)
            confidence = torch.where(mask_index, x0_p, -np.inf)

            transfer_index = torch.zeros_like(x0, dtype=torch.bool, device=x0.device)
            for j in range(confidence.shape[0]):
                _, select_index = torch.topk(confidence[j], k=num_transfer_tokens[j, i])
                transfer_index[j, select_index] = True
            x[transfer_index] = x0[transfer_index]

    return x

def calculate_llada_custom_loss(
        logits, input_ids, final_mask_bool,
        p_mask_expanded,
        device):

    logits_masked = logits[final_mask_bool]
    labels_masked = input_ids[final_mask_bool]
    pvals_masked  = p_mask_expanded[final_mask_bool]

    loss_tok = F.cross_entropy(
        logits_masked, labels_masked,
        reduction="none"
    )

    weighted = loss_tok / pvals_masked.clamp_min(1e-8)

    sample_ids = torch.nonzero(final_mask_bool, as_tuple=False)[:,0]
    B = logits.size(0)
    sum_per = torch.zeros(B, device=device).index_add_(0, sample_ids, weighted)
    cnt_per = torch.zeros(B, device=device).index_add_(0, sample_ids,
                                                       torch.ones_like(weighted))
    return (sum_per / cnt_per.clamp_min(1)).mean()

def save_embedding_and_lm_head(peft_model: PeftModel, save_path: Path):
    save_path.mkdir(parents=True, exist_ok=True)

    torch.save(
        peft_model.get_input_embeddings().state_dict(),
        save_path / "wte.pth"
    )

    llada_core = peft_model.base_model.model.model
    lm_head = llada_core.transformer.ff_out
    torch.save(lm_head.state_dict(), save_path / "lm_head.pth")

class SystemConfig(BaseModel):
    SEED: int = 42
    DEVICE: str = "cuda" if torch.cuda.is_available() else "cpu"
    NUM_WORKERS: int = 0

class PathsConfig(BaseModel):
    DATASET_PATH: str = HERE + "/data/word-sentence.parquet"
    TOKENIZER_CHECKPOINT_PATH: str = HERE + "/model/rvq_best_model_word_12_512.pt"
    MODEL_SAVE_DIR: str = HERE + CKPT_ROOT + "/saved_models"
    BEST_MODEL_FILENAME: str = "eeg_llada_sft_best_model.pth"

class EEGEncoderConfig(BaseModel):
    INPUT_DIM: int = 840
    LATENT_DIM: int = 128
    HIDDEN_DIM: int = 256

class RVQConfig(BaseModel):
    NUM_QUANTIZERS: int = 12
    NUM_EMBEDDINGS: int = 512
    EMBEDDING_DIM: int = 128
    COMMITMENT_COST: float = 0.25

class TokenizerConfig(BaseModel):

    MAX_SEQ_LENGTH: int = 1024
    V_TEXT_ORIGINAL: int = 32000

    LLM_MODEL_NAME: str = (HERE + "/llada_local")

class ModelConfig(BaseModel):
    LLM_MODEL_NAME: str = (HERE + "/llada_local")
    USE_QLORA: bool = True
    LORA_R: int = 16
    LORA_ALPHA: int = 32
    LORA_DROPOUT: float = 0.05
    LORA_BIAS: str = "none"

class TrainingConfig(BaseModel):
    BATCH_SIZE: int = 1
    NUM_EPOCHS: int = 10
    START_EPOCH: int = 0
    LEARNING_RATE: float = 1e-4
    GRADIENT_ACCUMULATION_STEPS: int = 16
    MAX_GRAD_NORM: float = 1.0

    TRAIN_LOG_INTERVAL: int = 1
    PATIENCE_EARLY_STOPPING: int = 3

class GenerationConfig(BaseModel):
    RUN_TEST_LOOP_EACH_EPOCH: bool = False
    USE_LLADA_SAMPLING_FOR_GENERATION: bool = True
    MAX_GEN_TOKENS: int = 64
    NUM_SAMPLING_STEPS_GEN: int = 10
    REMASKING_STRATEGY_GEN: str = "low_confidence"
    REMASKING_RATIO_GEN: float = 0.25
    TEMPERATURE_GEN: float = 0.7
    TOP_K_GEN: int = 50
    TOP_P_GEN: float = 0.9
    HF_NUM_BEAMS_GEN: int = 1

class ExperimentConfig(BaseModel):
    system: SystemConfig = Field(default_factory=SystemConfig)
    paths: PathsConfig = Field(default_factory=PathsConfig)
    eeg_encoder: EEGEncoderConfig = Field(default_factory=EEGEncoderConfig)
    rvq: RVQConfig = Field(default_factory=RVQConfig)
    tokenizer: TokenizerConfig = Field(default_factory=TokenizerConfig)
    model: ModelConfig = Field(default_factory=ModelConfig)
    training: TrainingConfig = Field(default_factory=TrainingConfig)
    generation: GenerationConfig = Field(default_factory=GenerationConfig)

config = ExperimentConfig()

llada_txt_tokenizer = AutoTokenizer.from_pretrained(config.model.LLM_MODEL_NAME)
rvq_eeg_tokenizer = RVQTokenizer()
rvq_eeg_tokenizer = rvq_eeg_tokenizer.to(config.system.DEVICE)
rvq_eeg_tokenizer.eval()

v_original = llada_txt_tokenizer.vocab_size
eeg_seq_len = 12
model_max_len = 512

unified_eeg_text_tokenizer = UnifiedEEGTextTokenizer(
    rvq_tokenizer_instance=rvq_eeg_tokenizer,
    llada_text_tokenizer_instance=llada_txt_tokenizer,
    max_seq_length=model_max_len,
    v_text_original=v_original,
    eeg_token_length=eeg_seq_len
)

eeg_llada_sft_model = EEGTextLLaDA(
    rvq_n_emb=rvq_eeg_tokenizer.n_emb,
    use_qlora=True
)

n_train = sum(p.numel() for p in eeg_llada_sft_model.parameters() if p.requires_grad)
print(f"Trainable params: {n_train/1e6:.2f} M")

def collate_fn_for_evaluation(batch):
    eeg_data_list = [item[0] for item in batch]
    reference_texts_list = [item[1] for item in batch]

    return {
        "batched_eeg_data": eeg_data_list,
        "batched_reference_texts": reference_texts_list
    }

eeg_dataset = EEGDataset(data_dir=config.paths.DATASET_PATH)
eeg_dataset = eeg_dataset
num_total_samples = len(eeg_dataset)
indices = list(range(num_total_samples))

_sp = eeg_dataset.split
train_indices = list(np.where(_sp == "train")[0]); val_indices = list(np.where(_sp == "val")[0]); test_indices = list(np.where(_sp == "test")[0])

train_dataset = Subset(eeg_dataset, train_indices)
val_dataset = Subset(eeg_dataset, val_indices)
test_dataset = Subset(eeg_dataset, test_indices)

print(f"전체 데이터셋 크기: {num_total_samples}")
print(f"학습 세트 크기: {len(train_dataset)} (전체의 {len(train_dataset)/num_total_samples:.2%})")
print(f"검증 세트 크기: {len(val_dataset)} (전체의 {len(val_dataset)/num_total_samples:.2%})")
print(f"테스트 세트 크기: {len(test_dataset)} (전체의 {len(test_dataset)/num_total_samples:.2%})")

data_collator = DataCollatorForEEGTextSFT(unified_eeg_text_tokenizer)

train_dataloader = DataLoader(
    train_dataset,
    batch_size=config.training.BATCH_SIZE,
    collate_fn=data_collator,
    shuffle=True,
    num_workers=config.system.NUM_WORKERS,
    pin_memory= False
)

val_dataloader = DataLoader(
    val_dataset,
    batch_size=config.training.BATCH_SIZE,
    collate_fn=data_collator,
    shuffle=False,
    num_workers=config.system.NUM_WORKERS,
    pin_memory= False
)

test_dataloader = DataLoader(
    test_dataset,
    batch_size=config.training.BATCH_SIZE,
    collate_fn=collate_fn_for_evaluation,
    shuffle=False,
    num_workers=config.system.NUM_WORKERS,
    pin_memory= False
)

print(f"\n학습 데이터로더 배치 수: {len(train_dataloader)}")
print(f"검증 데이터로더 배치 수: {len(val_dataloader)}")
print(f"테스트 데이터로더 배치 수: {len(test_dataloader)}")

optimizer = optim.AdamW(
    filter(lambda p: p.requires_grad, eeg_llada_sft_model.parameters()),
    lr=config.training.LEARNING_RATE
)

for g in optimizer.param_groups:
    for n, p in eeg_llada_sft_model.named_parameters():
        if any(p is param for param in g["params"]):
            if "wte" in n or n.endswith("ff_out.weight"):
                print("✅ optimizer 에 포함:", n)

print("\n데이터 로딩 및 분할 (config 기반) 완료.")

print("--- 간단 Main Loop 시작 ---")

NUM_EPOCHS_TO_RUN = 20
START_EPOCH_NUM = config.training.START_EPOCH
LLADA_MASK_TOKEN_ID = 126336

scheduler = None

CKPT_DIR = Path(config.paths.CKPT_DIR if hasattr(config, 'paths') and hasattr(config.paths, 'CKPT_DIR') else HERE + CKPT_ROOT + "/finetune")
CKPT_DIR.mkdir(parents=True, exist_ok=True)

BEST_FINETUNED_MODEL_SAVE_DIR = CKPT_DIR / (config.paths.BEST_MODEL_COMPONENTS_DIR if hasattr(config, 'paths') and hasattr(config.paths, 'BEST_MODEL_COMPONENTS_DIR') else "best_finetuned_model_components")
BEST_MODEL_ADAPTER_SAVE_PATH = BEST_FINETUNED_MODEL_SAVE_DIR / "adapters"
BEST_MODEL_TRAINING_CHECKPOINT_SAVE_PATH = BEST_FINETUNED_MODEL_SAVE_DIR / "training_checkpoint.pt"

CSV_PATH   = CKPT_DIR / "loss_history.csv"
CSV_HEADER = ["epoch", "train_loss", "val_loss"]

peft = eeg_llada_sft_model.llada_model
pass

if not CSV_PATH.exists():
    with CSV_PATH.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(CSV_HEADER)

best_val_loss = float("inf")

for epoch_idx in range(START_EPOCH_NUM, START_EPOCH_NUM + NUM_EPOCHS_TO_RUN):
    import gc; gc.collect(); torch.cuda.empty_cache()
    current_epoch_display_num = epoch_idx + 1
    print(f"\n=== Epoch {current_epoch_display_num}/{START_EPOCH_NUM + NUM_EPOCHS_TO_RUN} ===")
    epoch_start_time = time.time()

    print("--- Training Phase --- ")
    train_loss = train_loop(
        model=eeg_llada_sft_model,
        train_dataloader=train_dataloader,
        optimizer=optimizer,
        device=config.system.DEVICE,
        current_epoch=current_epoch_display_num,
        total_epochs=START_EPOCH_NUM + NUM_EPOCHS_TO_RUN,
        llada_mask_token_id=LLADA_MASK_TOKEN_ID,
        forward_process_fn=forward_process,
        gradient_accumulation_steps=config.training.GRADIENT_ACCUMULATION_STEPS,
        max_grad_norm=config.training.MAX_GRAD_NORM,
        scheduler=scheduler,
        log_interval=config.training.TRAIN_LOG_INTERVAL
    )

    emb_grad = eeg_llada_sft_model.llada_model.get_input_embeddings().weight.grad
    print("emb grad ‖", None if emb_grad is None else emb_grad.norm())

    lm_head = (
        eeg_llada_sft_model
            .llada_model
            .base_model.model.model
            .transformer.ff_out
    )
    lm_grad = lm_head.weight.grad
    print("ff_out grad ‖", None if lm_grad is None else lm_grad.norm())

    if math.isnan(train_loss):
        print(f"ERROR: Epoch {current_epoch_display_num} - 학습 손실이 NaN입니다. 중단합니다.")
        break

    print("--- Validation Phase --- ")
    val_loss = validation_loop(
        model=eeg_llada_sft_model,
        val_dataloader=val_dataloader,
        llada_mask_token_id=LLADA_MASK_TOKEN_ID,
        forward_process_fn=forward_process,
        device=config.system.DEVICE
    )

    if math.isnan(val_loss):
        print(f"ERROR: Epoch {current_epoch_display_num} - 검증 손실이 NaN입니다. 중단합니다.")
        break

    epoch_duration = time.time() - epoch_start_time
    print(f"Epoch {current_epoch_display_num} 완료: 학습 손실 = {train_loss:.4f}, 검증 손실 = {val_loss:.4f}, 소요 시간 = {epoch_duration:.2f}s")

    if val_loss < best_val_loss:
        best_val_loss = val_loss
        print(f"New best validation loss: {best_val_loss:.4f}. Saving model components to {BEST_FINETUNED_MODEL_SAVE_DIR}...")

        BEST_MODEL_ADAPTER_SAVE_PATH.mkdir(parents=True, exist_ok=True)

        model = eeg_llada_sft_model.llada_model

        model.save_pretrained(str(BEST_MODEL_ADAPTER_SAVE_PATH), safe_serialization=True)
        print(f"  PEFT adapters saved to: {BEST_MODEL_ADAPTER_SAVE_PATH}")
        save_embedding_and_lm_head(model, BEST_FINETUNED_MODEL_SAVE_DIR)
        wte_path = BEST_FINETUNED_MODEL_SAVE_DIR / "wte.pth"
        lm_head_path = BEST_FINETUNED_MODEL_SAVE_DIR / "lm_head.pth"

        if wte_path.exists():
            wte_state = torch.load(wte_path, map_location="cpu")
            print(f"[wte.pth] ✅ 저장 확인 - 파라미터 수: {len(wte_state)}")
            print("  예시 키:", list(wte_state.keys())[:3])
        else:
            print("[wte.pth] ❌ 저장되지 않음")

        if lm_head_path.exists():
            lm_head_state = torch.load(lm_head_path, map_location="cpu")
            print(f"[lm_head.pth] ✅ 저장 확인 - 파라미터 수: {len(lm_head_state)}")
            print("  예시 키:", list(lm_head_state.keys())[:3])
        else:
            print("[lm_head.pth] ❌ 저장되지 않음")

        config_to_save = config.model_dump() if hasattr(config, 'model_dump') else None
        torch.save(
            {
                "epoch": current_epoch_display_num,
                "optimizer_state_dict": optimizer.state_dict(),
                "val_loss": val_loss,
                "config_dump": config_to_save
            },
            str(BEST_MODEL_TRAINING_CHECKPOINT_SAVE_PATH),
        )
        print(f"  Training checkpoint saved to: {BEST_MODEL_TRAINING_CHECKPOINT_SAVE_PATH}")

        config_to_save = None
        if 'config' in locals() and hasattr(config, 'model_dump'):
            config_to_save = config.model_dump()
        elif 'config' in globals() and hasattr(config, 'model_dump'):
             config_to_save = config.model_dump()
        else:
            print("Warning: Pydantic 'config' object not found in local or global scope for saving.")

        torch.save(
            {
                "epoch": current_epoch_display_num,
                "optimizer_state_dict": optimizer.state_dict(),
                "val_loss": val_loss,
                "config_dump": config_to_save
            },
            str(BEST_MODEL_TRAINING_CHECKPOINT_SAVE_PATH),
        )
        print(f"  Training checkpoint saved to: {BEST_MODEL_TRAINING_CHECKPOINT_SAVE_PATH}")
        print(f"  [✓] Best model components updated at epoch {current_epoch_display_num}")

    eeg_llada_sft_model.eval()
    max_samples = 2

    gen_texts, ref_texts = [], []

    with torch.no_grad():
        for i, batch in enumerate(test_dataloader, 1):
            eeg_list = batch["batched_eeg_data"]
            refs     = batch["batched_reference_texts"]

            for eeg_tensor, ref in zip(eeg_list, refs):
                gen = quick_generate(
                    model          = eeg_llada_sft_model.llada_model,
                    tokenizer_wrap = unified_eeg_text_tokenizer,
                    eeg_tensor     = eeg_tensor.to(config.system.DEVICE),
                    gen_len   = 128,
                    steps     = 128,
                    block     = 32,
                    temp      = 1.0,
                    cfg       = 2.0,
                )

                print("🔹GT :", ref)
                print("🔸GEN:", gen)
                print("-"*60)

                gen_texts.append(gen); ref_texts.append(ref)

            if i >= max_samples:
                break

    with CSV_PATH.open("a", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([current_epoch_display_num, train_loss, val_loss])

    print(f"Epoch {current_epoch_display_num:03d} | train {train_loss:.4f} | val {val_loss:.4f}")

print("\n--- 간단 Main Loop 종료 ---")
