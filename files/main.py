"""
AdaptiRec - Main Inference Engine & Full Pipeline
===================================================
Paper: Algorithm 1 — Complete AdaptiRec Training & Inference

This file ties together all modules:
  1. Data Preprocessing
  2. ALS-MF training
  3. UserCF + CBF fitting
  4. Neural Meta-Aggregator (MLP) training
  5. MMR post-processing
  6. Inference / Recommendation generation
  7. Evaluation

Usage:
------
  # With your own data
  from main import AdaptiRecPipeline
  pipeline = AdaptiRecPipeline()
  pipeline.fit(interaction_df, item_df)
  recs = pipeline.recommend(user_id="u_123", K=10)

  # Demo with synthetic data
  python main.py
"""

import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch
import os

from data_preprocessing import preprocess
from als_mf import ALSMatrixFactorization
from cf_cbf import UserBasedCF, ContentBasedFilter
from neural_aggregator import AdaptiRec, AdaptiRecTrainer
from evaluation import MMRReRanker, AdaptiRecEvaluator


class AdaptiRecPipeline:
    """
    Full AdaptiRec pipeline: train all modules and serve recommendations.
    """

    def __init__(self,
                 n_factors: int = 64,
                 emb_dim: int = 32,
                 als_epochs: int = 20,
                 mlp_epochs: int = 50,
                 batch_size: int = 512,
                 lr: float = 1e-3,
                 patience: int = 5,
                 k_neighbours: int = 30,
                 lambda_mmr: float = 0.7,
                 tfidf_features: int = 5000,
                 K: int = 10,
                 device: str = "auto"):
        """
        Args match paper hyperparameters throughout.
        """
        self.n_factors = n_factors
        self.emb_dim = emb_dim
        self.als_epochs = als_epochs
        self.mlp_epochs = mlp_epochs
        self.batch_size = batch_size
        self.lr = lr
        self.patience = patience
        self.k_neighbours = k_neighbours
        self.lambda_mmr = lambda_mmr
        self.tfidf_features = tfidf_features
        self.K = K
        self.device = ("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else device

        # Components (populated after fit)
        self.R = None
        self.C = None
        self.user2idx = {}
        self.item2idx = {}
        self.idx2item = {}
        self.item_popularity = None

        self.als = None
        self.cf = None
        self.cbf = None
        self.model = None
        self.trainer = None
        self.mmr = MMRReRanker(lambda_mmr=lambda_mmr)
        self.evaluator = AdaptiRecEvaluator(K=K)

        self.train_df = None
        self.val_df = None
        self.test_df = None

    # ─────────────────────────────────────────────────────
    # FIT
    # ─────────────────────────────────────────────────────
    def fit(self, interaction_df: pd.DataFrame, item_df: pd.DataFrame,
            text_col: str = "text", rating_col: str = "rating"):
        """
        Train the full AdaptiRec pipeline.

        Args:
            interaction_df : [user_id, item_id, rating?, timestamp?]
            item_df        : [item_id, text] — combined title + description
            text_col       : column with item text
            rating_col     : column with ratings (optional)
        """
        # ── STEP 1: Preprocessing ──────────────────────
        (self.R, self.C, self.user2idx, self.item2idx,
         self.train_df, self.val_df, self.test_df, self.vectorizer) = preprocess(
            interaction_df, item_df,
            text_col=text_col,
            rating_col=rating_col,
            tfidf_features=self.tfidf_features
        )
        self.idx2item = {v: k for k, v in self.item2idx.items()}
        self.idx2user = {v: k for k, v in self.user2idx.items()}
        n_users, n_items = self.R.shape

        # item_popularity = |{u: r_ui=1}| / m
        self.item_popularity = np.array(self.R.sum(axis=0)).flatten() / n_users

        # Map val/test to index-based format for evaluation
        def add_idx_cols(df):
            df = df.copy()
            df['user_idx'] = df['user_id'].map(self.user2idx)
            df['item_idx'] = df['item_id'].map(self.item2idx)
            df = df.dropna(subset=['user_idx', 'item_idx'])
            df['user_idx'] = df['user_idx'].astype(int)
            df['item_idx'] = df['item_idx'].astype(int)
            return df

        self.train_df = add_idx_cols(self.train_df)
        self.val_df = add_idx_cols(self.val_df)
        self.test_df = add_idx_cols(self.test_df)

        # ── STEP 2: ALS-MF ────────────────────────────
        print("\n[Pipeline] Training ALS Matrix Factorization...")
        self.als = ALSMatrixFactorization(
            n_factors=self.n_factors,
            n_epochs=self.als_epochs,
            alpha=40.0,
            reg=0.01
        )
        # Build R from training split only
        R_train = self._build_split_matrix(self.train_df, n_users, n_items)
        self.als.fit(R_train)

        # ── STEP 3: User CF ───────────────────────────
        print("[Pipeline] Fitting User-Based CF...")
        self.cf = UserBasedCF(k=self.k_neighbours, popularity_gamma=0.5)
        self.cf.fit(R_train)

        # ── STEP 4: Content-Based Filtering ──────────
        print("[Pipeline] Fitting Content-Based Filter...")
        self.cbf = ContentBasedFilter()
        if sp.issparse(self.C):
            C_dense = self.C.toarray().astype(np.float32)
        else:
            C_dense = self.C.astype(np.float32)
        self.cbf.fit(R_train, C_dense)
        self.C_dense = C_dense   # keep for MMR & ILD

        # ── STEP 5: Neural Meta-Aggregator ────────────
        print("[Pipeline] Training Neural Meta-Aggregator (MLP)...")
        self.model = AdaptiRec(
            n_users=n_users,
            n_items=n_items,
            emb_dim=self.emb_dim
        )
        self.trainer = AdaptiRecTrainer(
            model=self.model,
            cf_model=self.cf,
            cbf_model=self.cbf,
            als_model=self.als,
            device=self.device,
            lr=self.lr,
            batch_size=self.batch_size,
            n_epochs=self.mlp_epochs,
            patience=self.patience
        )
        self.trainer.train(
            R_train=R_train,
            item_popularity=self.item_popularity,
        )

        print("[Pipeline] All modules trained successfully.\n")
        return self

    # ─────────────────────────────────────────────────────
    # RECOMMEND (inference for a single user)
    # ─────────────────────────────────────────────────────
    @torch.no_grad()
    def recommend(self,
                  user_id=None,
                  user_idx: int = None,
                  K: int = None,
                  exclude_seen: bool = True,
                  apply_mmr: bool = True) -> list:
        """
        Generate top-K recommendations for a user.

        Args:
            user_id      : raw user ID (mapped via user2idx)
            user_idx     : integer user index (use instead of user_id)
            K            : number of recommendations
            exclude_seen : remove items the user already interacted with
            apply_mmr    : apply MMR diversity re-ranking

        Returns:
            list of (item_id, score) tuples, ranked by AdaptiRec score
        """
        if K is None:
            K = self.K

        if user_idx is None:
            if user_id not in self.user2idx:
                raise ValueError(f"Unknown user_id: {user_id}")
            user_idx = self.user2idx[user_id]

        n_items = self.R.shape[1]
        all_items = np.arange(n_items)

        # Exclude already-seen items
        if exclude_seen:
            seen = set(self.R[user_idx].indices)
            candidate_items = np.array([i for i in all_items if i not in seen])
        else:
            candidate_items = all_items

        if len(candidate_items) == 0:
            return []

        # Compute specialist scores
        cf_scores  = self.cf.predict(user_idx, candidate_items)     # (C,)
        cb_scores  = self.cbf.predict(user_idx, candidate_items)    # (C,)
        mf_scores  = self.als.predict(user_idx, candidate_items)    # (C,)

        # Neural meta-aggregator forward pass
        self.model.eval()
        u_tensor = torch.tensor([user_idx] * len(candidate_items), dtype=torch.long)
        i_tensor = torch.tensor(candidate_items, dtype=torch.long)
        cf_t = torch.tensor(cf_scores, dtype=torch.float32)
        cb_t = torch.tensor(cb_scores, dtype=torch.float32)
        mf_t = torch.tensor(mf_scores, dtype=torch.float32)

        # Batch inference to avoid OOM
        BATCH = 4096
        all_scores = []
        for start in range(0, len(candidate_items), BATCH):
            end = start + BATCH
            r_hat = self.model(
                u_tensor[start:end].to(self.device),
                i_tensor[start:end].to(self.device),
                cf_t[start:end].to(self.device),
                cb_t[start:end].to(self.device),
                mf_t[start:end].to(self.device)
            ).cpu().numpy()
            all_scores.append(r_hat)

        final_scores = np.concatenate(all_scores)

        # Map back to full item space
        item_score_map = np.zeros(n_items, dtype=np.float32)
        item_score_map[candidate_items] = final_scores

        # MMR post-processing (Algorithm 1, line 15)
        if apply_mmr:
            top_k_idx = self.mmr.rerank(item_score_map, self.C_dense, K=K)
        else:
            top_k_idx = np.argpartition(item_score_map, -K)[-K:]
            top_k_idx = top_k_idx[np.argsort(item_score_map[top_k_idx])[::-1]]

        return [(self.idx2item[i], float(item_score_map[i])) for i in top_k_idx]

    # ─────────────────────────────────────────────────────
    # EVALUATE on test set
    # ─────────────────────────────────────────────────────
    def evaluate(self) -> dict:
        """Run full evaluation on test split and print results."""

        def recommend_fn(user_idx, candidate_items):
            """Return ranked candidate_items for LOO evaluation."""
            cf_s  = self.cf.predict(user_idx, candidate_items)
            cb_s  = self.cbf.predict(user_idx, candidate_items)
            mf_s  = self.als.predict(user_idx, candidate_items)

            self.model.eval()
            with torch.no_grad():
                u_t = torch.tensor([user_idx]*len(candidate_items), dtype=torch.long).to(self.device)
                i_t = torch.tensor(candidate_items, dtype=torch.long).to(self.device)
                scores = self.model(
                    u_t, i_t,
                    torch.tensor(cf_s, dtype=torch.float32).to(self.device),
                    torch.tensor(cb_s, dtype=torch.float32).to(self.device),
                    torch.tensor(mf_s, dtype=torch.float32).to(self.device)
                ).cpu().numpy()

            return candidate_items[np.argsort(scores)[::-1]]

        R_train = self._build_split_matrix(
            self.train_df, self.R.shape[0], self.R.shape[1]
        )
        results = self.evaluator.evaluate(
            recommend_fn=recommend_fn,
            test_df=self.test_df,
            R_train=R_train,
            item_content=self.C_dense,
            item_popularity=self.item_popularity
        )
        AdaptiRecEvaluator.print_results(results)
        return results

    # ─────────────────────────────────────────────────────
    # COLD-START: new user with no history
    # ─────────────────────────────────────────────────────
    def recommend_cold_start(self, item_ids_seen: list, K: int = None) -> list:
        """
        Recommend for a new user with no interaction history.
        Falls back entirely to CBF (r̂_CF = r̂_MF = 0).
        Paper: Section IV-D, cold-start fallback.
        """
        if K is None:
            K = self.K

        # Build temporary user profile from seen items
        n_items = self.R.shape[1]
        item_indices = [self.item2idx[i] for i in item_ids_seen if i in self.item2idx]

        if not item_indices:
            # Pure popularity fallback
            top = np.argsort(self.item_popularity)[::-1][:K]
            return [(self.idx2item[i], float(self.item_popularity[i])) for i in top]

        # Weighted average of seen item content vectors
        content_vecs = self.C_dense[item_indices]
        profile = content_vecs.mean(axis=0)
        norm = np.linalg.norm(profile)
        if norm > 0:
            profile /= norm

        # Cosine similarity with all items
        cb_scores = self.C_dense @ profile  # (n_items,)
        cb_scores[item_indices] = -1.0      # exclude seen

        top_k = np.argpartition(cb_scores, -K)[-K:]
        top_k = top_k[np.argsort(cb_scores[top_k])[::-1]]

        return [(self.idx2item[i], float(cb_scores[i])) for i in top_k]

    # ─────────────────────────────────────────────────────
    # Save / Load
    # ─────────────────────────────────────────────────────
    def save(self, directory: str):
        os.makedirs(directory, exist_ok=True)
        if self.trainer:
            self.trainer.save(os.path.join(directory, "adaptirec_model.pt"))
        np.save(os.path.join(directory, "P.npy"), self.als.P)
        np.save(os.path.join(directory, "Q.npy"), self.als.Q)
        np.save(os.path.join(directory, "C_dense.npy"), self.C_dense)
        np.save(os.path.join(directory, "item_popularity.npy"), self.item_popularity)
        print(f"[Pipeline] Saved to {directory}/")

    # ─────────────────────────────────────────────────────
    # Helpers
    # ─────────────────────────────────────────────────────
    def _build_split_matrix(self, df, n_users, n_items):
        """Build sparse matrix from a dataframe split."""
        if df is None or len(df) == 0:
            return sp.csr_matrix((n_users, n_items), dtype=np.float32)

        rows = df['user_idx'].astype(int).values
        cols = df['item_idx'].astype(int).values
        data = df.get('interaction', pd.Series(np.ones(len(df)))).values
        return sp.csr_matrix((data, (rows, cols)),
                             shape=(n_users, n_items), dtype=np.float32)


# ═══════════════════════════════════════════════════════════════
# DEMO — Synthetic Data
# ═══════════════════════════════════════════════════════════════
def generate_synthetic_data(n_users=500, n_items=300, n_interactions=4000,
                             random_state=42):
    """
    Generate small synthetic dataset for a quick demo.
    """
    rng = np.random.RandomState(random_state)

    user_ids = [f"u_{i}" for i in range(n_users)]
    item_ids = [f"i_{j}" for j in range(n_items)]

    categories = ["Electronics", "Laptops", "Phones", "Audio", "Gaming",
                  "Cameras", "Wearables", "Accessories"]
    brands = ["Sony", "Apple", "Samsung", "LG", "Bose", "Canon", "Razer", "Anker"]
    adjectives = ["Ultra", "Pro", "Lite", "Max", "Plus", "Neo", "Air", "Super"]

    item_records = []
    for j, iid in enumerate(item_ids):
        cat   = categories[j % len(categories)]
        brand = brands[j % len(brands)]
        adj   = adjectives[j % len(adjectives)]
        text = (f"{brand} {adj} {cat} wireless bluetooth noise cancelling "
                f"premium high performance device model {j} "
                f"featuring advanced technology {cat.lower()} grade")
        item_records.append({"item_id": iid, "text": text})

    item_df = pd.DataFrame(item_records)

    # Simulate power-law popularity (popular items get more interactions)
    item_probs = np.array([1.0 / (j + 1) for j in range(n_items)])
    item_probs /= item_probs.sum()

    interaction_records = []
    for _ in range(n_interactions):
        uid = rng.choice(user_ids)
        iid = rng.choice(item_ids, p=item_probs)
        rating = rng.choice([3, 4, 5], p=[0.2, 0.4, 0.4])
        ts = rng.randint(1_600_000_000, 1_700_000_000)
        interaction_records.append({
            "user_id": uid, "item_id": iid,
            "rating": rating, "timestamp": ts
        })

    interaction_df = pd.DataFrame(interaction_records).drop_duplicates(
        subset=["user_id", "item_id"]
    )
    return interaction_df, item_df


# ─────────────────────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("=" * 60)
    print("  AdaptiRec — Full Pipeline Demo")
    print("  Goyal, Verma & Devyani · Chandigarh University")
    print("=" * 60 + "\n")

    # Generate synthetic data (replace with real Amazon Electronics data)
    print("[Demo] Generating synthetic e-commerce interaction data...")
    interaction_df, item_df = generate_synthetic_data(
        n_users=600, n_items=400, n_interactions=6000
    )
    print(f"[Demo] {interaction_df['user_id'].nunique()} users, "
          f"{interaction_df['item_id'].nunique()} items, "
          f"{len(interaction_df)} interactions\n")

    # Initialise and train pipeline
    pipeline = AdaptiRecPipeline(
        n_factors=32,       # reduced for demo speed (paper uses 64)
        emb_dim=16,         # reduced for demo speed (paper uses 32)
        als_epochs=5,       # reduced for demo speed (paper uses 20)
        mlp_epochs=3,       # reduced for demo speed (paper uses 50)
        batch_size=256,
        tfidf_features=500, # reduced for demo (paper uses 5000)
        K=10
    )
    pipeline.fit(interaction_df, item_df)

    # Recommend for a sample user
    sample_user = list(pipeline.user2idx.keys())[0]
    print(f"\n[Demo] Top-10 Recommendations for user '{sample_user}':")
    print("-" * 50)
    recs = pipeline.recommend(user_id=sample_user, K=10)
    for rank, (item_id, score) in enumerate(recs, 1):
        print(f"  #{rank:2d}  {item_id:<12}  score: {score:.4f}")

    # Cold-start example
    print("\n[Demo] Cold-Start Recommendations (new user, 3 seed items):")
    print("-" * 50)
    seed_items = list(pipeline.item2idx.keys())[:3]
    cold_recs = pipeline.recommend_cold_start(seed_items, K=5)
    for rank, (item_id, score) in enumerate(cold_recs, 1):
        print(f"  #{rank:2d}  {item_id:<12}  score: {score:.4f}")

    # Evaluate
    print("\n[Demo] Running Evaluation on Test Split...")
    results = pipeline.evaluate()

    print("[Demo] AdaptiRec pipeline complete.")
