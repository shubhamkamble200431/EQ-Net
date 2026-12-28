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
import json

print("Available devices:", torch.cuda.device_count())
print("Device name:", torch.cuda.get_device_name(0))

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

def collate_fn_for_evaluation(batch):
    eeg_data_list = [item[0] for item in batch]
    reference_texts_list = [item[1] for item in batch]

    return {
        "batched_eeg_data": eeg_data_list,
        "batched_reference_texts": reference_texts_list
    }

import numpy as np
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction

def calculate_bleu_scores(references, hypotheses):

    smooth_fn = SmoothingFunction().method1

    weight_dict = {
        "BLEU-1": (1.0, 0.0, 0.0, 0.0),
        "BLEU-2": (0.5, 0.5, 0.0, 0.0),
        "BLEU-3": (1/3, 1/3, 1/3, 0.0),
        "BLEU-4": (0.25, 0.25, 0.25, 0.25),
    }

    results = {}
    for name, weights in weight_dict.items():
        scores = []
        for refs, hyp in zip(references, hypotheses):

            if not refs or not refs[0] or not hyp:
                scores.append(0.0)
                continue
            score = sentence_bleu(
                refs,
                hyp,
                weights=weights,
                smoothing_function=smooth_fn
            )
            scores.append(score)

        results[name] = float(np.mean(scores)) if scores else 0.0

    return results

def calculate_rouge_scores(references, hypotheses):
    scorer = rouge_scorer.RougeScorer(['rouge1', 'rouge2', 'rougeL'], use_stemmer=True)
    all_scores = {'rouge1': [], 'rouge2': [], 'rougeL': []}

    for ref, hyp in zip(references, hypotheses):
        if not ref or not hyp:

            for key in all_scores:
                all_scores[key].append(0.0)
            continue
        scores = scorer.score(ref, hyp)
        all_scores['rouge1'].append(scores['rouge1'].fmeasure)
        all_scores['rouge2'].append(scores['rouge2'].fmeasure)
        all_scores['rougeL'].append(scores['rougeL'].fmeasure)

    avg_scores = {key: np.mean(values) if values else 0.0 for key, values in all_scores.items()}
    return avg_scores

def calculate_wer(references, hypotheses):

    if not references or not hypotheses or len(references) != len(hypotheses):
        return 1.0

    return jiwer.process_words(references, hypotheses).wer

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

def load_finetuned_eeg_llada(
        base_ckpt: str = (HERE + "/llada_local"),
        comp_dir: Path = Path(
            HERE + CKPT_ROOT + "/finetune/best_finetuned_model_components"
        ),
        rvq_n_emb: int = 512,
        device: str = "cuda",
        load_in_4bit: bool = True,
):

    bnb_cfg = (BitsAndBytesConfig(
        load_in_4bit=True, bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True)
        if load_in_4bit else None)

    base = AutoModelForCausalLM.from_pretrained(
        base_ckpt, quantization_config=bnb_cfg, torch_dtype="auto",
        trust_remote_code=True).to(device)

    v_txt = base.config.vocab_size
    base.resize_token_embeddings(v_txt + rvq_n_emb + 1)

    wte_path = comp_dir / "wte.pth"
    lm_path = comp_dir / "lm_head.pth"

    llada_core = getattr(base, "model", base)
    llada_core = getattr(llada_core, "model", llada_core)

    transformer = getattr(llada_core, "transformer", llada_core)

    if wte_path.exists():
        base.get_input_embeddings().load_state_dict(torch.load(wte_path, map_location="cpu"))
        print("✔ wte restored")

    if lm_path.exists():
        transformer.ff_out.load_state_dict(torch.load(lm_path, map_location="cpu"))
        print("✔ lm_head (ff_out) restored")

    adapter_dir = comp_dir / "adapters"
    if adapter_dir.exists():
        model = PeftModel.from_pretrained(base, adapter_dir, is_trainable=False)
        print("✔ LoRA adapter loaded")
    else:
        model = base
        print("⚠ LoRA adapter not found, base model only")

    model.eval()
    return model

class SystemConfig(BaseModel):
    SEED: int = 42
    DEVICE: str = "cuda" if torch.cuda.is_available() else "cpu"
    NUM_WORKERS: int = 0

class PathsConfig(BaseModel):
    DATASET_PATH: str = HERE + "/data/word-sentence.parquet"
    TOKENIZER_CHECKPOINT_PATH: str = HERE + "/model/rvq_best_model_word_12_512.pt"
    MODEL_SAVE_DIR: str = "./saved_models"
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
    BATCH_SIZE: int = 4
    NUM_EPOCHS: int = 10
    START_EPOCH: int = 0
    LEARNING_RATE: float = 1e-4
    GRADIENT_ACCUMULATION_STEPS: int = 4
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

comp_dir = Path(HERE + CKPT_ROOT + "/finetune/best_finetuned_model_components")
model = load_finetuned_eeg_llada(
            base_ckpt=(HERE + "/llada_local"),
            comp_dir=comp_dir,
            rvq_n_emb=512,
            device="cuda")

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
    collate_fn=collate_fn_for_evaluation,
    shuffle=True,
    num_workers=config.system.NUM_WORKERS,
    pin_memory= False
)

val_dataloader = DataLoader(
    val_dataset,
    batch_size=config.training.BATCH_SIZE,
    collate_fn=collate_fn_for_evaluation,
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

print("\n데이터 로딩 및 분할 (config 기반) 완료.")

GEN_STEPS   = 64
GEN_LEN     = 128
BLOCK_LEN   = 64
TEMP        = 0.3
CFG_SCALE   = 0.9
REMASKING   = "low_confidence"

device = next(model.parameters()).device

model.eval()
all_hyp, all_ref = [], []
Z_enc, Z_br, Z_dec = [], [], []

out_dir      = Path(HERE + "/results/raw")
out_dir.mkdir(parents=True, exist_ok=True)
csv_path     = out_dir / "eeg_gen_results.csv"
metrics_path = out_dir / "final_metrics.json"
_cached = [r[1] for r in csv.reader(open(csv_path, encoding="utf-8"))] if csv_path.exists() else []

with torch.no_grad():
    for batch in tqdm(test_dataloader, desc="🔮  Generating from EEG"):
        eeg_list = batch["batched_eeg_data"]
        ref_list = batch["batched_reference_texts"]

        for eeg_tensor, ref_text in zip(eeg_list, ref_list):

            prompt_pack = unified_eeg_text_tokenizer.build_chat_template_prompt(eeg_tensor)
            prompt_ids  = prompt_pack["input_ids"].to(device)
            prompt_len  = prompt_pack["prompt_len"]
            _x = eeg_tensor.to(config.system.DEVICE).float()
            _zq, _ = unified_eeg_text_tokenizer.rvq_tokenizer(_x)
            Z_enc.append(unified_eeg_text_tokenizer.rvq_tokenizer.enc(_x).float().mean(0).cpu().numpy()); Z_br.append(_zq.reshape(len(_x), -1).float().mean(0).cpu().numpy()[:128])
            Z_dec.append(model(input_ids=prompt_ids, output_hidden_states=True).hidden_states[-1][0, :prompt_len].float().mean(0).cpu().numpy())

            out_ids = None if len(_cached) > len(all_hyp) else generate(
                model,
                prompt = prompt_ids,
                steps  = GEN_STEPS,
                gen_length = GEN_LEN,
                block_length = BLOCK_LEN,
                temperature = TEMP,
                cfg_scale   = CFG_SCALE,
                remasking   = REMASKING
            )

            gen_txt = _cached[len(all_hyp)] if out_ids is None else unified_eeg_text_tokenizer.llada_text_tokenizer.batch_decode(
                out_ids[:, prompt_len:], skip_special_tokens=True
            )[0].strip()

            if out_ids is not None:
                with open(csv_path, "a", newline="", encoding="utf-8") as f:
                    csv.writer(f).writerow([ref_text, gen_txt])

            all_ref.append(ref_text)
            all_hyp.append(gen_txt)

    bleu  = calculate_bleu_scores(all_ref, all_hyp)
    rouge = calculate_rouge_scores(all_ref, all_hyp)
    wer   = calculate_wer(all_ref, all_hyp)
    metrics = {"BLEU": bleu, "ROUGE": rouge, "WER": wer}
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)

    print("📝  finished! metrics saved →", metrics_path)

_sys.path.insert(0, HERE + "/../../common")
from evalkit import report
report(HERE + f"/results/word_s{SEED}", "delta", "word", [h.strip() for h in all_hyp], all_ref)
