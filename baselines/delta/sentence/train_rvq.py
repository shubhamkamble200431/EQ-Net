
import os, sys, random
import numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F
HERE = os.path.dirname(os.path.abspath(__file__)); OUT = f"{HERE}/model"; os.makedirs(OUT, exist_ok=True)
SEED = int(os.environ.get("SEED", 43)); torch.manual_seed(SEED); np.random.seed(SEED); random.seed(SEED)
class _Kmeans:
    def __init__(self, d, k, niter=20, verbose=False): self.d, self.k, self.niter = d, k, niter
    def train(self, x):
        x = torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32)).cuda(); c = x[torch.randperm(len(x))[: self.k]].clone()
        for _ in range(self.niter):
            a = torch.cdist(x, c).argmin(1)
            for j in range(self.k):
                m = a == j
                if m.any(): c[j] = x[m].mean(0)
        self.centroids = c.cpu().numpy()
class faiss: Kmeans = _Kmeans
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import numpy as np
import os

LATENT_DIM = 128
N_Q        = 12
N_EMB      = 64
CODEBOOK_SIZE = 512

class RVQ(nn.Module):

    def __init__(self, num_quantizers=N_Q, num_embeddings=N_EMB, embedding_dim=LATENT_DIM):
        super().__init__()
        self.num_quantizers = num_quantizers
        self.embedding_dim = embedding_dim
        self.codebooks = nn.ModuleList(
            [nn.Embedding(num_embeddings, embedding_dim) for _ in range(num_quantizers)]
        )

    def forward(self, z):

        residual = z
        quantized = torch.zeros_like(z)
        all_indices = []
        for codebook in self.codebooks:
            weight = codebook.weight

            dist = ((residual.unsqueeze(2) - weight.unsqueeze(0).unsqueeze(0))**2).sum(-1)
            indices = dist.argmin(-1)
            all_indices.append(indices)
            q = F.embedding(indices, weight)
            quantized += q
            residual = 0.93 * (residual - q)

        return quantized, all_indices

class ConvEEGEncoder(nn.Module):

    def __init__(self, input_dim=840, latent_dim=LATENT_DIM, hidden=256):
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

class ConvEEGDecoder(nn.Module):

    def __init__(self, output_dim=840, latent_dim=LATENT_DIM, hidden=256):
        super().__init__()
        self.start_len = 105
        self.fc = nn.Linear(latent_dim, latent_dim * self.start_len)

        self.deconv = nn.Sequential(
            nn.ConvTranspose1d(latent_dim, hidden, kernel_size=4, stride=2, padding=1),
            nn.ReLU(),
            nn.ConvTranspose1d(hidden, hidden, kernel_size=4, stride=2, padding=1),
            nn.ReLU(),
            nn.ConvTranspose1d(hidden, 1, kernel_size=4, stride=2, padding=1)
        )

    def forward(self, zq):
        h = self.fc(zq).view(zq.size(0), -1, self.start_len)
        x_hat = self.deconv(h)
        return x_hat.squeeze(1)

class ConvRVQAutoEncoder(nn.Module):
    def __init__(self, feat=840, latent=LATENT_DIM, n_q=N_Q, n_emb=CODEBOOK_SIZE, hidden=256):
        super().__init__()
        self.enc = ConvEEGEncoder(feat, latent, hidden)
        self.rvq = RVQ(num_quantizers=n_q, num_embeddings=n_emb, embedding_dim=latent)
        self.dec = ConvEEGDecoder(feat, latent, hidden)

    def forward(self, x):
        z = self.enc(x)
        zq, indices = self.rvq(z.unsqueeze(1))
        zq = zq.squeeze(1)
        x_hat = self.dec(zq)
        return x_hat, z, zq, indices

def rvq_loss(x, x_hat, z, z_q, beta=0.05):

    reconstruction_loss = F.mse_loss(x_hat, x)

    codebook_loss = F.mse_loss(z.detach(), z_q)

    commitment_loss = F.mse_loss(z, z_q.detach())

    return reconstruction_loss, codebook_loss, beta * commitment_loss

import glob
import pandas as pd
from torch.utils.data import Dataset, DataLoader

class EEGVecDataset(Dataset):

    def __init__(self, np_array):
        mu, std = np_array.mean(0, keepdims=True), np_array.std(0, keepdims=True)+1e-8
        self.data = (np_array - mu) / std
    def __len__(self):
        return len(self.data)
    def __getitem__(self, idx):
        return torch.from_numpy(self.data[idx])

import random
from torch.utils.data import Sampler

class UniqueFirstSampler(Sampler):

    def __init__(self, uniq_idx, dup_idx, shuffle=True):
        self.uniq_idx = uniq_idx
        self.dup_idx  = dup_idx
        self.shuffle  = shuffle

    def __iter__(self):
        if self.shuffle:
            random.shuffle(self.uniq_idx)
            random.shuffle(self.dup_idx)

        full_order = self.uniq_idx + self.dup_idx
        return iter(full_order)

    def __len__(self):
        return len(self.uniq_idx) + len(self.dup_idx)

data_dir   = f"{HERE}/data/sentence.parquet"
df = pd.read_parquet(data_dir); df = df[df["split"] == "train"].reset_index(drop=True)
eeg_vecs = df["eeg"].to_numpy()

arr = np.stack(eeg_vecs).astype(np.float32)
arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)

print(arr.shape, arr.dtype)

unique_mask = ~df["text"].duplicated(keep="first")
unique_indices     = np.where(unique_mask)[0].tolist()
duplicate_indices  = np.where(~unique_mask)[0].tolist()

print(f"unique {len(unique_indices)}, duplicate {len(duplicate_indices)}")

dataset = EEGVecDataset(arr)

device = "cuda" if torch.cuda.is_available() else "cpu"
device

def kmeans_init(model, dataloader, k=CODEBOOK_SIZE, max_samples=30000):

    buf = []
    with torch.no_grad():
        for x in dataloader:
            buf.append(model.enc(x.to(device)))
            if len(torch.cat(buf)) >= max_samples:
                break
    latent = torch.cat(buf).cpu().numpy()
    n_train = latent.shape[0]

    if n_train < k * 40:
        k_new = max(8, n_train // 40)
        print(f"⚠️  samples({n_train}) ≪ {k}×40,  k→{k_new}")
        k = k_new

    km = faiss.Kmeans(d=latent.shape[1], k=k, niter=20, verbose=False)
    km.train(latent)

    return torch.tensor(km.centroids).float()

def usage_loss(idx_list, num_emb, lam_vec):
    losses = []
    for idx, lam in zip(idx_list, lam_vec):
        flat = idx.view(-1)
        hist = torch.bincount(flat, minlength=num_emb).float()
        p = hist / hist.sum()
        entropy = -(p[p>0] * torch.log(p[p>0])).sum()
        losses.append(-lam * entropy)
    return sum(losses)

model = ConvRVQAutoEncoder().to(device)

tmp_loader = DataLoader(dataset, batch_size=256, shuffle=True, num_workers=0)

with torch.no_grad():
    for t in range(N_Q):

        buf = []
        for x in tmp_loader:
            z = model.enc(x.to(device))
            buf.append(z)
            if len(torch.cat(buf)) >= 20000:
                break
        latent = torch.cat(buf).cpu().numpy()

        k = min(CODEBOOK_SIZE, latent.shape[0] // 40) or 8
        km = faiss.Kmeans(d=latent.shape[1], k=k, niter=15, verbose=False)
        km.train(latent)
        centroids = torch.tensor(km.centroids).float()

        cb = model.rvq.codebooks[t].weight
        kk = min(cb.size(0), centroids.size(0))
        cb[:kk].copy_(centroids[:kk].to(device))
print("✔ all codebooks initialised (K-means per level)")

STAGE_EPOCH = 5
LAMBDA_USAGE = 0.05
RECON_THR  = 0.98
USAGE_THR  = -0.30
SIGMA = 0.05
DEAD_THRESH = 0.03

import torch.optim as optim
import csv
import os

init_lr   = 5e-4
optimizer = optim.AdamW(model.parameters(), lr=init_lr)
scheduler = optim.lr_scheduler.ReduceLROnPlateau(
    optimizer,
    mode='min',
    factor=0.7,
    patience=1,
    min_lr=5e-5
)

log_path = f"{OUT}/rvq.log"

best_loss = float('inf')
best_model_path = f"{OUT}/rvq_best_model_sen_512.pt"

for epoch in range(30):
    cum_loss   = 0.0
    cum_recon  = 0.0
    cum_code   = 0.0
    cum_commit = 0.0
    cum_usage  = 0.0
    steps = 0

    cur_stage = min(epoch // STAGE_EPOCH, N_Q - 1)
    for l, cb in enumerate(model.rvq.codebooks):
        cb.weight.requires_grad_(l <= cur_stage)

    enc_grad = epoch >= 2
    for p in model.enc.parameters():
        p.requires_grad = enc_grad

    sampler = UniqueFirstSampler(unique_indices.copy(),
                                 duplicate_indices.copy(),
                                 shuffle=True)

    loader = DataLoader(dataset, batch_size=256, sampler=sampler, num_workers=0)

    active_sets = [set() for _ in range(N_Q)]

    for x in loader:
        steps += 1
        x = x.to(device)

        optimizer.zero_grad()
        x_hat, z, z_q, idx_list = model(x)

        for l, idx in enumerate(idx_list):
            active_sets[l].update(idx.view(-1).tolist())

        recon_loss, codebook_loss, commit_loss = rvq_loss(x, x_hat, z, z_q)

        lam_vec = [0.05,0.06,0.07,0.08,0.08,0.08,0.07,0.06,0.05,0.04,0.03,0.02]
        u_loss = usage_loss(idx_list, CODEBOOK_SIZE, lam_vec)

        loss = recon_loss + codebook_loss + commit_loss + u_loss
        loss.backward()
        optimizer.step()

        cum_loss   += loss.item()
        cum_recon  += recon_loss.item()
        cum_code   += codebook_loss.item()
        cum_commit += commit_loss.item()
        cum_usage  += u_loss.item()

        if steps % 30 == 0:
            avg_loss  = cum_loss   / steps
            avg_recon = cum_recon  / steps
            avg_code  = cum_code   / steps
            avg_commit= cum_commit / steps
            avg_usage = cum_usage  / steps
            with open(log_path, "a") as f:
                f.write(f"[Epoch {epoch} | Step {steps}] avg loss {avg_loss:.4f}, recon {avg_recon:.4f}, code {avg_code:.4f}, commit {avg_commit:.4f}, usage {avg_usage:.4f}\n")

    avg_loss   = cum_loss   / steps
    avg_recon  = cum_recon  / steps
    avg_code   = cum_code   / steps
    avg_commit = cum_commit / steps
    avg_usage  = cum_usage  / steps

    with torch.no_grad():
        for l, cb in enumerate(model.rvq.codebooks):
            used = len(active_sets[l])
            usage_ratio = used / CODEBOOK_SIZE
            if usage_ratio < DEAD_THRESH:

                cb.weight.uniform_(-SIGMA, SIGMA)
                print(f"[Epoch {epoch}] level {l} dead-code reset "
                      f"(usage {usage_ratio:.2%})\n")

    scheduler.step(avg_recon)
    current_lr = optimizer.param_groups[0]['lr']

    with open(log_path, "a") as f:
        f.write(f"=== Epoch {epoch} === avg loss {avg_loss:.4f}, recon {avg_recon:.4f}, code {avg_code:.4f}, commit {avg_commit:.4f}, usage {avg_usage:.4f}, lr {current_lr:.2e}\n")

    save_cond = (avg_recon < RECON_THR) and (avg_usage < USAGE_THR)

    if save_cond and avg_loss > 0:
        best_loss = avg_loss
        ckpt = {
            "encoder": model.enc.state_dict(),
            "codebooks": [cb.weight.detach().cpu() for cb in model.rvq.codebooks]
        }
        torch.save(ckpt, best_model_path)
        with open(log_path, "a") as f:
            f.write(
                f"New best model saved! "
                f"loss {best_loss:.4f}, recon {avg_recon:.4f}, usage {avg_usage:.4f}\n"
            )

ck = {"encoder": model.enc.state_dict(), "codebooks": [cb.weight.detach().cpu() for cb in model.rvq.codebooks]}
torch.save(ck, f"{OUT}/rvq_last.pt")
if not os.path.exists(best_model_path): torch.save(ck, best_model_path)
print("done", flush=True)
