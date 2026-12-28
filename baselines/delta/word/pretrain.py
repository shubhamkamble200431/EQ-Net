import os as _os, sys as _sys
HERE = _os.path.dirname(_os.path.abspath(__file__))
_os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
from transformers import PreTrainedModel as _PTM
if not hasattr(_PTM, "all_tied_weights_keys"): _PTM.all_tied_weights_keys = {}
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from transformers import AutoModelForCausalLM, AutoConfig, BitsAndBytesConfig
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training, TaskType
import pandas as pd
import shutil
import os
import numpy as np
from torch.nn import CrossEntropyLoss
from torch.utils.data import random_split
import random
import itertools
import gc
from tqdm import tqdm
import time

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

class EEGDataset(Dataset):
    def __init__(self,
                 data_dir = HERE + "/data/word.parquet"):
        df = pd.read_parquet(data_dir)
        eeg_vecs = df["eeg"].to_numpy()

        arr = np.stack(eeg_vecs).astype(np.float32)
        arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
        self.split = df["split"].to_numpy(); _tr = self.split == "train"
        mu, std = arr[_tr].mean(0, keepdims=True), arr[_tr].std(0, keepdims=True)+1e-8
        self.eeg_arr = (arr - mu) / std
        self.text_arr = df["text"].to_numpy()
        self.data = list(zip(torch.tensor(self.eeg_arr), self.text_arr))

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        return self.data[idx]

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

def forward_process_eeg(original_eeg_ids, mask_eeg_token_id = 126336, eps=1e-3):

    b, l = original_eeg_ids.shape

    t_per_sample = torch.rand(b, device=original_eeg_ids.device)

    p_mask_per_sample = (1 - eps) * t_per_sample + eps

    p_mask_for_tokens = p_mask_per_sample.unsqueeze(-1).repeat(1, l)

    noise_for_masking = torch.rand((b, l), device=original_eeg_ids.device)
    masked_indices = noise_for_masking < p_mask_for_tokens

    masked_eeg_ids_for_input = torch.where(masked_indices, mask_eeg_token_id, original_eeg_ids)

    return masked_eeg_ids_for_input, masked_indices

class EEG_LLaDA_MLM(nn.Module):
    def __init__(self, llada_model_name, rvq_n_emb, use_qlora=True, qlora_config_params=None):
        super().__init__()
        self.rvq_n_emb = rvq_n_emb
        self.llada_model_name = llada_model_name

        bnb_config = None
        if use_qlora:
            bnb_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.bfloat16,
                bnb_4bit_use_double_quant=True,
            )

        self.llada_model = AutoModelForCausalLM.from_pretrained(
            llada_model_name,
            quantization_config=bnb_config if use_qlora else None,
            torch_dtype=torch.bfloat16 if use_qlora and bnb_config else "auto",
            trust_remote_code=True,

        )
        self.llada_hidden_size = self.llada_model.config.hidden_size
        model_dtype = self.llada_model.dtype

        self.v_text = self.llada_model.config.vocab_size
        num_new_eeg_tokens = self.rvq_n_emb + 1
        new_total_vocab_size = self.v_text + num_new_eeg_tokens
        print(f"Original vocab size: {self.v_text}")
        print(f"Resizing token embeddings to: {new_total_vocab_size}")
        self.llada_model.resize_token_embeddings(new_total_vocab_size)
        self.global_mask_eeg_token_id = self.v_text + self.rvq_n_emb

        if use_qlora:

            default_target_modules = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
            if qlora_config_params and "target_modules" in qlora_config_params:
                target_modules = qlora_config_params["target_modules"]
            else:
                target_modules = default_target_modules

            lora_config = LoraConfig(
                r=qlora_config_params.get("r", 16) if qlora_config_params else 16,
                lora_alpha=qlora_config_params.get("lora_alpha", 32) if qlora_config_params else 32,
                target_modules=target_modules,
                lora_dropout=qlora_config_params.get("lora_dropout", 0.05) if qlora_config_params else 0.05,
                bias="none",
                task_type=TaskType.CAUSAL_LM,
            )
            self.llada_model = get_peft_model(self.llada_model, lora_config)
            print("QLoRA applied to LLaDA model.")

            print("Making input embeddings trainable for newly added tokens...")
            if hasattr(self.llada_model, 'base_model'):
                embedding_layer = self.llada_model.base_model.get_input_embeddings()
            else:
                embedding_layer = self.llada_model.get_input_embeddings()

            for param in embedding_layer.parameters():
                param.requires_grad = True
            print("Input embeddings are now trainable.")

            self.llada_model.print_trainable_parameters()

        self.mlm_head = nn.Linear(self.llada_hidden_size, self.rvq_n_emb, dtype=model_dtype)

    def forward(self, masked_global_eeg_ids_for_input, attention_mask=None, mlm_labels=None):
        model_outputs = self.llada_model(
            input_ids=masked_global_eeg_ids_for_input,
            attention_mask=attention_mask,
            output_hidden_states=True,
            return_dict=True
        )

        all_hidden_states = model_outputs.hidden_states
        sequence_output = all_hidden_states[-1]

        mlm_logits = self.mlm_head(sequence_output)

        loss = None
        if mlm_labels is not None:
            loss_fct = CrossEntropyLoss(ignore_index=-100)
            loss = loss_fct(mlm_logits.view(-1, self.rvq_n_emb), mlm_labels.view(-1))

        return {
            "loss": loss,
            "logits": mlm_logits,

        }

def evaluate_model(model, dataloader, device, rvq_tokenizer):
    model.eval()
    total_val_loss = 0

    with torch.no_grad():
        for batch_eeg_tensors in dataloader:
            batch_eeg_tensors = batch_eeg_tensors.to(device)

            _, local_eeg_indices_batch = rvq_tokenizer(batch_eeg_tensors)
            original_local_eeg_ids = local_eeg_indices_batch.squeeze(1)

            global_original_eeg_ids = original_local_eeg_ids + model.v_text

            masked_global_eeg_ids_for_input, masked_indices = forward_process_eeg(
                global_original_eeg_ids,
                model.global_mask_eeg_token_id
            )

            mlm_labels = original_local_eeg_ids.clone()
            mlm_labels[~masked_indices] = -100

            attention_mask = torch.ones_like(original_local_eeg_ids, dtype=torch.float32, device=device)

            outputs = model(
                masked_global_eeg_ids_for_input=masked_global_eeg_ids_for_input,
                attention_mask=attention_mask,
                mlm_labels=mlm_labels
            )
            loss = outputs["loss"]
            if loss is not None:
                total_val_loss += loss.item()
            else:
                print("검증 중 손실이 None입니다.")

    avg_val_loss = total_val_loss / len(dataloader)
    model.train()
    return avg_val_loss

def collate_fn_eeg_mlm(batch):
    eeg_tensors = [item[0] for item in batch]
    return torch.stack(eeg_tensors)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
LLADA_MODEL_NAME = (HERE + "/llada_local")
RVQ_N_EMB = 512
RVQ_N_Q = 12
BATCH_SIZE = 64
INIT_LR = 1e-4
NUM_EPOCHS = 10
VALIDATION_SPLIT = 0.1
max_grad_norm = 1.0
model_save_path_base = HERE + CKPT_ROOT + "/pretrain_model"
grid_search_results = []

GRID_SEARCH_BASE_DIR = HERE + CKPT_ROOT + "/pretrain"
os.makedirs(GRID_SEARCH_BASE_DIR, exist_ok=True)
OVERALL_BEST_MODEL_DIR = os.path.join(GRID_SEARCH_BASE_DIR, "overall_best_model")
if os.path.exists(OVERALL_BEST_MODEL_DIR):
    shutil.rmtree(OVERALL_BEST_MODEL_DIR)
os.makedirs(OVERALL_BEST_MODEL_DIR, exist_ok=True)

print(f"사용 디바이스: {DEVICE}")

rvq_tokenizer = RVQTokenizer(
    feat=840,
    latent=128,
    n_q=RVQ_N_Q,
    n_emb=RVQ_N_EMB,
    hidden=256,
    TOKENIZER_CHECKPOINT_PATH=HERE + "/model/rvq_best_model_word_12_512.pt"
).to(DEVICE)
rvq_tokenizer.eval()

eeg_dataset_full = EEGDataset(data_dir=HERE + "/data/word.parquet")

param_grid = {
    'learning_rate': [1e-4],
    'lora_r': [16],
    'lora_alpha': [16],
    'batch_size': [64],
    'validation_split' : [0.1]
}

keys, values = zip(*param_grid.items())
hyperparameter_combinations = [dict(zip(keys, v)) for v in itertools.product(*values)]

print(f"총 {len(hyperparameter_combinations)}개의 하이퍼파라미터 조합으로 그리드 서치를 수행합니다.")

all_epoch_logs_list = []
overall_best_val_loss = float('inf')

combo_pbar = tqdm(enumerate(hyperparameter_combinations),
                  total=len(hyperparameter_combinations),
                  desc="Grid Search Progress",
                  unit="combo")

for combo_idx, params in combo_pbar:
    combo_id_str = f"combo_{combo_idx+1:03d}_lr_{params['learning_rate']}_r_{params['lora_r']}_alpha_{params['lora_alpha']}_bs_{params['batch_size']}"

    combo_pbar.set_description(f"Combo {combo_idx+1}/{len(hyperparameter_combinations)}")
    combo_pbar.set_postfix({
        'lr': f"{params['learning_rate']:.2e}",
        'r': params['lora_r'],
        'alpha': params['lora_alpha'],
        'bs': params['batch_size']
    })

    print(f"\n--- 그리드 서치 조합 {combo_idx+1}/{len(hyperparameter_combinations)} ({combo_id_str}) 시작 ---")
    print(f"현재 하이퍼파라미터: {params}")

    current_combo_save_dir = os.path.join(GRID_SEARCH_BASE_DIR, combo_id_str)
    os.makedirs(current_combo_save_dir, exist_ok=True)

    current_lr = params['learning_rate']
    current_lora_r = params['lora_r']
    current_lora_alpha = params['lora_alpha']
    current_batch_size = params['batch_size']
    current_validation_slplit = params['validation_split']

    set_seeds(SEED)

    dataset_size = len(eeg_dataset_full)
    val_size = int(dataset_size * current_validation_slplit)
    train_size = dataset_size - val_size

    print(f"전체 데이터셋 크기: {dataset_size}")
    print(f"학습 데이터셋 크기: {train_size}")
    print(f"검증 데이터셋 크기: {val_size}")

    from torch.utils.data import Subset
    train_dataset = Subset(eeg_dataset_full, list(np.where(eeg_dataset_full.split == "train")[0]))
    val_dataset = Subset(eeg_dataset_full, list(np.where(eeg_dataset_full.split == "val")[0]))

    train_dataloader = DataLoader(train_dataset, batch_size=current_batch_size, shuffle=True, collate_fn=collate_fn_eeg_mlm, worker_init_fn=None)
    val_dataloader = DataLoader(val_dataset, batch_size=current_batch_size, shuffle=False, collate_fn=collate_fn_eeg_mlm, worker_init_fn=None)

    print(f"학습 데이터로더 크기: {len(train_dataloader)}")
    print(f"검증 데이터로더 크기: {len(val_dataloader)}")

    qlora_params_config = {
        "r": current_lora_r,
        "lora_alpha": current_lora_alpha,
        "lora_dropout": 0.05,
        "target_modules": ["q_proj", "v_proj"]
    }
    model = EEG_LLaDA_MLM(
        llada_model_name=LLADA_MODEL_NAME,
        rvq_n_emb=RVQ_N_EMB,
        use_qlora=True,
        qlora_config_params=qlora_params_config
    ).to(DEVICE)

    params_to_optimize = []
    print("\n옵티마이저를 위한 파라미터 수집 중:")
    for name, param in model.llada_model.named_parameters():
        if param.requires_grad:
            params_to_optimize.append(param)

    for name, param in model.mlm_head.named_parameters():
        if param.requires_grad:
            params_to_optimize.append(param)

    if not params_to_optimize:
        raise ValueError("학습할 파라미터가 없습니다. 모델 설정을 확인하세요.")
    print(f"옵티마이저를 위한 총 파라미터 그룹 수: {len(params_to_optimize)}")

    optimizer = optim.AdamW(params_to_optimize, lr=current_lr)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=2)

    print("\n옵티마이저 및 스케줄러 설정 완료.")

    best_val_loss_this_combo = float('inf')

    epoch_pbar = tqdm(range(NUM_EPOCHS),
                      desc=f"Epochs (Combo {combo_idx+1})",
                      leave=False,
                      unit="epoch")

    for epoch in epoch_pbar:
        model.train()
        total_train_loss_epoch = 0
        epoch_start_time = time.time()

        train_pbar = tqdm(train_dataloader,
                         desc=f"Training Epoch {epoch+1}",
                         leave=False,
                         unit="batch")

        for step, batch_eeg_tensors in enumerate(train_pbar):
            batch_eeg_tensors = batch_eeg_tensors.to(DEVICE)
            with torch.no_grad():
                _, local_eeg_indices_batch = rvq_tokenizer(batch_eeg_tensors)
                original_local_eeg_ids = local_eeg_indices_batch.squeeze(1)
            global_original_eeg_ids = original_local_eeg_ids + model.v_text
            masked_global_eeg_ids_for_input, masked_indices = forward_process_eeg(
                global_original_eeg_ids, model.global_mask_eeg_token_id)
            mlm_labels = original_local_eeg_ids.clone()
            mlm_labels[~masked_indices] = -100
            attention_mask = torch.ones_like(original_local_eeg_ids, dtype=torch.float32, device=DEVICE)
            optimizer.zero_grad()
            outputs = model(masked_global_eeg_ids_for_input=masked_global_eeg_ids_for_input,
                            attention_mask=attention_mask, mlm_labels=mlm_labels)
            loss = outputs["loss"]
            if loss is None: continue
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params_to_optimize, max_grad_norm)
            optimizer.step()
            total_train_loss_epoch += loss.item()

            current_avg_loss = total_train_loss_epoch / (step + 1)
            train_pbar.set_postfix({'loss': f'{current_avg_loss:.4f}'})

        train_pbar.close()

        avg_train_loss_epoch = total_train_loss_epoch / len(train_dataloader)

        print(f"  검증 중...")
        avg_val_loss_epoch = evaluate_model(model, val_dataloader, DEVICE, rvq_tokenizer)

        epoch_end_time = time.time()
        epoch_duration = epoch_end_time - epoch_start_time

        epoch_pbar.set_postfix({
            'train_loss': f'{avg_train_loss_epoch:.4f}',
            'val_loss': f'{avg_val_loss_epoch:.4f}',
            'lr': f'{optimizer.param_groups[0]["lr"]:.2e}',
            'time': f'{epoch_duration:.1f}s'
        })

        print(f"  조합 {combo_idx+1}, 에폭 {epoch+1}: Train Loss={avg_train_loss_epoch:.4f}, Val Loss={avg_val_loss_epoch:.4f}, LR={optimizer.param_groups[0]['lr']:.2e}")
        scheduler.step(avg_val_loss_epoch)

        epoch_log_entry = params.copy()
        epoch_log_entry['combo_id_str'] = combo_id_str
        epoch_log_entry['combo_idx'] = combo_idx + 1
        epoch_log_entry['epoch'] = epoch + 1
        epoch_log_entry['train_loss'] = avg_train_loss_epoch
        epoch_log_entry['validation_loss'] = avg_val_loss_epoch
        epoch_log_entry['current_lr_epoch_end'] = optimizer.param_groups[0]['lr']
        all_epoch_logs_list.append(epoch_log_entry)

        epoch_model_save_dir = os.path.join(current_combo_save_dir, f"epoch_{epoch+1}")
        os.makedirs(epoch_model_save_dir, exist_ok=True)
        model.llada_model.save_pretrained(os.path.join(epoch_model_save_dir, "qlora_adapter"))
        torch.save(model.mlm_head.state_dict(), os.path.join(epoch_model_save_dir, "mlm_head.pth"))
        print(f"    에폭 {epoch+1} 모델 저장 완료: {epoch_model_save_dir}")

        if avg_val_loss_epoch < best_val_loss_this_combo:
            best_val_loss_this_combo = avg_val_loss_epoch
            combo_best_model_save_dir = os.path.join(current_combo_save_dir, "best_model_in_combo")
            os.makedirs(combo_best_model_save_dir, exist_ok=True)
            model.llada_model.save_pretrained(os.path.join(combo_best_model_save_dir, "qlora_adapter"))
            torch.save(model.mlm_head.state_dict(), os.path.join(combo_best_model_save_dir, "mlm_head.pth"))
            print(f"    조합 내 베스트 모델 갱신 (에폭 {epoch+1}), Val Loss: {best_val_loss_this_combo:.4f}. 저장 완료: {combo_best_model_save_dir}")

        if avg_val_loss_epoch < overall_best_val_loss:
            overall_best_val_loss = avg_val_loss_epoch
            print(f"    ✨ 전체 베스트 모델 갱신 (조합 {combo_idx+1}, 에폭 {epoch+1}), Val Loss: {overall_best_val_loss:.4f}. 저장 중...")

            model.llada_model.save_pretrained(os.path.join(OVERALL_BEST_MODEL_DIR, "qlora_adapter"))
            torch.save(model.mlm_head.state_dict(), os.path.join(OVERALL_BEST_MODEL_DIR, "mlm_head.pth"))

            with open(os.path.join(OVERALL_BEST_MODEL_DIR, "best_model_info.txt"), "w") as f:
                f.write(f"Best model from combination: {combo_id_str}\n")
                f.write(f"Epoch: {epoch+1}\n")
                f.write(f"Validation Loss: {overall_best_val_loss:.4f}\n")
                f.write(f"Hyperparameters: {params}\n")
            print(f"    ✨ 전체 베스트 모델 저장 완료: {OVERALL_BEST_MODEL_DIR}")

    epoch_pbar.close()
    print(f"--- 그리드 서치 조합 {combo_idx+1} 완료. 이 조합의 최저 검증 손실: {best_val_loss_this_combo:.4f} ---")

    print(f"조합 {combo_idx+1}에 사용된 객체들의 메모리 해제를 시도합니다...")

    del model
    del optimizer
    del scheduler

    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        print("GPU 캐시를 비웠습니다.")

    collected_count = gc.collect()
    print(f"가비지 컬렉터가 {collected_count}개의 객체를 수거했습니다.")

combo_pbar.close()
print(f"\n🎉 전체 그리드 서치 완료! 최종 베스트 검증 손실: {overall_best_val_loss:.4f}")
