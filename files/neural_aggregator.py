"""
AdaptiRec - Neural Meta-Aggregator (MLP Fusion Layer)
=======================================================
Paper: Section IV-G — Neural Meta-Aggregator

Architecture (Equations 9–12):
  Input:  z = [r̂_CF; r̂_CB; r̂_MF; e_u; e_i] ∈ R^67
                ↑ 3 scalars + 32-dim user emb + 32-dim item emb

  h1 = ReLU(W1 z + b1),    W1 ∈ R^{128×67}     (Eq. 10)
  h2 = ReLU(W2 h1 + b2),   W2 ∈ R^{64×128}     (Eq. 11)
  r̂   = σ(W3 h2 + b3),     W3 ∈ R^{1×64}       (Eq. 12)

  Dropout(0.20) after each hidden layer.

Loss (Eq. 13) — Weighted Binary Cross-Entropy with PU learning:
  L = -Σ w_ui [ r_ui log r̂_ui + (1-r_ui) * π_ui * log(1-r̂_ui) ]

  Confidence-aware negative sampling (Eq. 8):
  π_ui = 1 - exp(-β * pop(i)),  β = 0.5

Optimiser: Adam (η=1e-3, β1=0.9, β2=0.999), batch=512, epochs=50,
           early stopping (patience=5) on val NDCG@10
"""

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import scipy.sparse as sp
from typing import Callable, Optional


# ─────────────────────────────────────────────────────────
# DATASET
# ─────────────────────────────────────────────────────────
class AdaptiRecDataset(Dataset):
    """
    Mini-batch dataset for AdaptiRec training.
    Each sample: (user, pos_item, neg_item)
    Confidence-aware negative sampling: sample proportional to π_ui.
    Paper: Section IV-F, Eq. 8.
    """

    def __init__(self,
                 R: sp.csr_matrix,
                 item_popularity: np.ndarray,
                 beta: float = 0.5,
                 n_neg: int = 1):
        """
        Args:
            R               : binary interaction matrix (m × n)
            item_popularity : pop(i) = |{u: r_ui=1}| / m, shape (n,)
            beta            : β for π_ui = 1 - exp(-β * pop(i))
            n_neg           : number of negative samples per positive
        """
        self.R = R.tolil()
        self.n_users, self.n_items = R.shape
        self.beta = beta
        self.n_neg = n_neg

        # π_ui = 1 - exp(-β * pop(i))   (Eq. 8)
        self.pi = 1 - np.exp(-beta * item_popularity)
        self.pi = self.pi / (self.pi.sum() + 1e-10)  # normalise to sampling distribution

        # Build list of (user, pos_item) pairs
        coo = R.tocoo()
        self.pairs = list(zip(coo.row, coo.col))

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        user, pos_item = self.pairs[idx]

        # Sample negatives proportional to π_ui (confidence-aware)
        pos_set = set(self.R.rows[user])
        for _ in range(100):  # rejection sampling
            neg_item = np.random.choice(self.n_items, p=self.pi)
            if neg_item not in pos_set:
                break

        return (torch.tensor(user, dtype=torch.long),
                torch.tensor(pos_item, dtype=torch.long),
                torch.tensor(neg_item, dtype=torch.long))


# ─────────────────────────────────────────────────────────
# MLP META-AGGREGATOR
# ─────────────────────────────────────────────────────────
class NeuralMetaAggregator(nn.Module):
    """
    Two-layer MLP that learns to fuse CF, CBF, and MF scores.
    Conditioned on user and item embeddings for adaptive weighting.

    Paper: Section IV-G, Equations 9–12.

    Input dim: 3 (scores) + 32 (user emb) + 32 (item emb) = 67
    """

    def __init__(self,
                 n_scores: int = 3,
                 emb_dim: int = 32,
                 hidden1: int = 128,
                 hidden2: int = 64,
                 dropout: float = 0.20):
        """
        Args:
            n_scores : number of specialist module scores (CF, CB, MF = 3)
            emb_dim  : user/item embedding size (32)
            hidden1  : first hidden layer size (128)
            hidden2  : second hidden layer size (64)
            dropout  : dropout rate (0.20)
        """
        super().__init__()

        input_dim = n_scores + 2 * emb_dim  # 3 + 32 + 32 = 67

        # W1: 128 × 67
        self.layer1 = nn.Sequential(
            nn.Linear(input_dim, hidden1),   # W1 ∈ R^{128×67}
            nn.ReLU(),
            nn.Dropout(dropout)
        )
        # W2: 64 × 128
        self.layer2 = nn.Sequential(
            nn.Linear(hidden1, hidden2),     # W2 ∈ R^{64×128}
            nn.ReLU(),
            nn.Dropout(dropout)
        )
        # W3: 1 × 64
        self.output = nn.Linear(hidden2, 1)  # W3 ∈ R^{1×64}
        self.sigmoid = nn.Sigmoid()

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, r_cf, r_cb, r_mf, e_u, e_i):
        """
        Forward pass.

        Args:
            r_cf : CF scores    (batch,) or (batch, 1)
            r_cb : CBF scores   (batch,) or (batch, 1)
            r_mf : MF scores    (batch,) or (batch, 1)
            e_u  : user embeddings (batch, 32)
            e_i  : item embeddings (batch, 32)

        Returns:
            r_hat : predicted scores (batch,) ∈ [0, 1]
        """
        # Fusion input: z = [r̂_CF; r̂_CB; r̂_MF; e_u; e_i] ∈ R^67  (Eq. 9)
        scores = torch.stack([r_cf, r_cb, r_mf], dim=1)   # (batch, 3)
        z = torch.cat([scores, e_u, e_i], dim=1)           # (batch, 67)

        h1 = self.layer1(z)          # (batch, 128)   Eq. 10
        h2 = self.layer2(h1)         # (batch, 64)    Eq. 11
        out = self.sigmoid(self.output(h2)).squeeze(-1)    # (batch,)  Eq. 12

        return out


# ─────────────────────────────────────────────────────────
# ADAPTIREC FULL MODEL
# ─────────────────────────────────────────────────────────
class AdaptiRec(nn.Module):
    """
    Full AdaptiRec model combining:
      - ALS-MF (pre-trained, frozen embeddings used as features)
      - User-Based CF scores (pre-computed)
      - TF-IDF Content-Based scores (pre-computed)
      - Neural Meta-Aggregator (trained end-to-end)

    User/item embeddings e_u, e_i (dim=32) are learned jointly
    with the MLP aggregator.

    Paper: Section IV, Algorithm 1.
    """

    def __init__(self,
                 n_users: int,
                 n_items: int,
                 emb_dim: int = 32,
                 hidden1: int = 128,
                 hidden2: int = 64,
                 dropout: float = 0.20):
        super().__init__()

        # Learnable user & item embeddings for MLP conditioning
        self.user_emb = nn.Embedding(n_users, emb_dim)
        self.item_emb = nn.Embedding(n_items, emb_dim)

        nn.init.normal_(self.user_emb.weight, std=0.01)
        nn.init.normal_(self.item_emb.weight, std=0.01)

        # Neural meta-aggregator
        self.aggregator = NeuralMetaAggregator(
            n_scores=3,
            emb_dim=emb_dim,
            hidden1=hidden1,
            hidden2=hidden2,
            dropout=dropout
        )

    def forward(self, user_ids, item_ids, cf_scores, cb_scores, mf_scores):
        """
        Args:
            user_ids  : (batch,) LongTensor
            item_ids  : (batch,) LongTensor
            cf_scores : (batch,) FloatTensor — pre-computed CF scores
            cb_scores : (batch,) FloatTensor — pre-computed CBF scores
            mf_scores : (batch,) FloatTensor — pre-computed MF scores

        Returns:
            r_hat : (batch,) predicted relevance ∈ [0,1]
        """
        e_u = self.user_emb(user_ids)   # (batch, 32)
        e_i = self.item_emb(item_ids)   # (batch, 32)

        r_hat = self.aggregator(cf_scores, cb_scores, mf_scores, e_u, e_i)
        return r_hat


# ─────────────────────────────────────────────────────────
# TRAINER
# ─────────────────────────────────────────────────────────
class AdaptiRecTrainer:
    """
    End-to-end trainer for AdaptiRec.
    Implements Algorithm 1 from the paper.
    """

    def __init__(self,
                 model: AdaptiRec,
                 cf_model,
                 cbf_model,
                 als_model,
                 device: str = "cuda" if torch.cuda.is_available() else "cpu",
                 lr: float = 1e-3,
                 batch_size: int = 512,
                 n_epochs: int = 50,
                 patience: int = 5):
        """
        Args:
            model      : AdaptiRec model
            cf_model   : UserBasedCF (already fitted)
            cbf_model  : ContentBasedFilter (already fitted)
            als_model  : ALSMatrixFactorization (already fitted)
            device     : torch device
            lr         : Adam learning rate η = 1e-3
            batch_size : mini-batch size = 512
            n_epochs   : max epochs = 50
            patience   : early stopping patience = 5
        """
        self.model = model.to(device)
        self.cf_model = cf_model
        self.cbf_model = cbf_model
        self.als_model = als_model
        self.device = device

        # Adam: η=1e-3, β1=0.9, β2=0.999 (paper Section IV-G)
        self.optimizer = optim.Adam(model.parameters(), lr=lr, betas=(0.9, 0.999))
        self.batch_size = batch_size
        self.n_epochs = n_epochs
        self.patience = patience

        self.best_ndcg = 0.0
        self.best_state = None
        self.history = []

    # ─────────────────────────────────────────
    # Weighted BCE Loss: Eq. 13
    # L = -Σ w_ui [r_ui log r̂ + (1-r_ui)*π_ui*log(1-r̂)]
    # ─────────────────────────────────────────
    @staticmethod
    def weighted_bce(r_hat, r_ui, pi_neg):
        """
        Confidence-weighted binary cross-entropy loss.

        Args:
            r_hat  : predicted scores (batch,)
            r_ui   : ground-truth labels (batch,) ∈ {0,1}
            pi_neg : π_ui values for negative samples (batch,)

        Returns:
            scalar loss
        """
        eps = 1e-7
        r_hat = r_hat.clamp(eps, 1 - eps)
        pos_loss = r_ui * torch.log(r_hat)
        neg_loss = (1 - r_ui) * pi_neg * torch.log(1 - r_hat)
        return -(pos_loss + neg_loss).mean()

    # ─────────────────────────────────────────
    # Batch score computation
    # ─────────────────────────────────────────
    def _get_batch_scores(self, user_ids_np, item_ids_np):
        """Pre-compute CF/CBF/MF scores for a batch."""
        cf_scores, cb_scores, mf_scores = [], [], []

        for u, i in zip(user_ids_np, item_ids_np):
            cf_scores.append(float(self.cf_model.predict(int(u), np.array([int(i)]))[0]))
            cb_scores.append(float(self.cbf_model.predict(int(u), np.array([int(i)]))[0]))
            mf_scores.append(float(self.als_model.predict(int(u), np.array([int(i)]))[0]))

        return (torch.tensor(cf_scores, dtype=torch.float32),
                torch.tensor(cb_scores, dtype=torch.float32),
                torch.tensor(mf_scores, dtype=torch.float32))

    # ─────────────────────────────────────────
    # Training Loop — Algorithm 1
    # ─────────────────────────────────────────
    def train(self,
              R_train: sp.csr_matrix,
              item_popularity: np.ndarray,
              eval_fn: Optional[Callable] = None,
              beta: float = 0.5):
        """
        Train AdaptiRec for n_epochs with early stopping.

        Args:
            R_train        : training interaction matrix
            item_popularity: pop(i) per item
            eval_fn        : optional callable(model, trainer) → ndcg@10
            beta           : β for confidence-aware negative sampling
        """
        dataset = AdaptiRecDataset(R_train, item_popularity, beta=beta)
        loader = DataLoader(dataset, batch_size=self.batch_size, shuffle=True,
                            num_workers=0, pin_memory=(self.device == "cuda"))

        # π_ui for all items (for loss weighting)
        pi_all = torch.tensor(1 - np.exp(-beta * item_popularity),
                              dtype=torch.float32).to(self.device)

        no_improve = 0
        print(f"[AdaptiRec] Training on {self.device}. "
              f"Batches/epoch: {len(loader)}, max epochs: {self.n_epochs}")

        for epoch in range(1, self.n_epochs + 1):
            self.model.train()
            epoch_loss = 0.0

            for user_ids, pos_items, neg_items in loader:
                # Combine positive and negative pairs
                all_users = torch.cat([user_ids, user_ids])   # (2B,)
                all_items = torch.cat([pos_items, neg_items]) # (2B,)
                labels = torch.cat([
                    torch.ones(len(user_ids)),
                    torch.zeros(len(neg_items))
                ])

                # π_ui for loss weighting
                pi_batch = pi_all[all_items]

                # Pre-compute specialist scores (step 7 of Algorithm 1)
                cf_s, cb_s, mf_s = self._get_batch_scores(
                    all_users.numpy(), all_items.numpy()
                )

                all_users = all_users.to(self.device)
                all_items = all_items.to(self.device)
                labels    = labels.to(self.device)
                pi_batch  = pi_batch.to(self.device)
                cf_s = cf_s.to(self.device)
                cb_s = cb_s.to(self.device)
                mf_s = mf_s.to(self.device)

                self.optimizer.zero_grad()
                r_hat = self.model(all_users, all_items, cf_s, cb_s, mf_s)
                loss = self.weighted_bce(r_hat, labels, pi_batch)
                loss.backward()
                self.optimizer.step()

                epoch_loss += loss.item()

            avg_loss = epoch_loss / len(loader)
            self.history.append(avg_loss)

            # Validation (step 11 of Algorithm 1)
            ndcg = 0.0
            if eval_fn is not None:
                ndcg = eval_fn(self.model, self)
                print(f"Epoch {epoch:3d}/{self.n_epochs} | Loss: {avg_loss:.4f} | Val NDCG@10: {ndcg:.4f}")

                if ndcg > self.best_ndcg:
                    self.best_ndcg = ndcg
                    self.best_state = {k: v.clone() for k, v in self.model.state_dict().items()}
                    no_improve = 0
                else:
                    no_improve += 1

                # Early stopping (patience=5): Algorithm 1 lines 11-13
                if no_improve >= self.patience:
                    print(f"[AdaptiRec] Early stopping at epoch {epoch}. Best NDCG@10: {self.best_ndcg:.4f}")
                    break
            else:
                print(f"Epoch {epoch:3d}/{self.n_epochs} | Loss: {avg_loss:.4f}")

        # Restore best model
        if self.best_state is not None:
            self.model.load_state_dict(self.best_state)

        print("[AdaptiRec] Training complete.\n")

    def save(self, path: str):
        torch.save({
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'best_ndcg': self.best_ndcg,
            'history': self.history,
        }, path)
        print(f"[AdaptiRec] Model saved to {path}")

    def load(self, path: str):
        ckpt = torch.load(path, map_location=self.device)
        self.model.load_state_dict(ckpt['model_state_dict'])
        self.optimizer.load_state_dict(ckpt['optimizer_state_dict'])
        self.best_ndcg = ckpt.get('best_ndcg', 0.0)
        self.history = ckpt.get('history', [])
        print(f"[AdaptiRec] Model loaded from {path}")
