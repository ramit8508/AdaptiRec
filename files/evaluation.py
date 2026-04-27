"""
AdaptiRec - MMR Post-Processing & Evaluation Metrics
======================================================
Paper: Section IV-H (MMR), Section V-C (Evaluation Protocol)

──────────────────────────────────────────────────────────────
MMR Re-Ranking (Section IV-H, Eq. 14):
  Maximal Marginal Relevance over top-50 candidates.

  i* = argmax [ λ_MMR * r̂_ui - (1 - λ_MMR) * max_{j ∈ S} sim(c_i, c_j) ]

  λ_MMR = 0.7  (cross-validated)
  C is top-50 candidate set; S is already-selected items.

──────────────────────────────────────────────────────────────
Evaluation Metrics (Section V-C):
  At cutoff K=10:
    - Precision@K  (P@K)
    - Recall@K     (R@K)
    - F1@K
    - NDCG@K
    - MRR
    - HR@K
    - ILD@K  (Intra-List Diversity)
    - EPC@K  (Expected Popularity Complement)
    - COV    (Catalogue Coverage)

  Protocol: Leave-One-Out (LOO), 99 random unobserved negatives,
            macro-averaged over all users.
"""

import numpy as np
import scipy.sparse as sp
from typing import List, Optional


# ═══════════════════════════════════════════════════════════
# MMR POST-PROCESSING
# ═══════════════════════════════════════════════════════════
class MMRReRanker:
    """
    Maximal Marginal Relevance (MMR) for top-K diversity-aware re-ranking.
    Paper: Section IV-H, Equation 14.
    """

    def __init__(self, lambda_mmr: float = 0.7, candidate_size: int = 50):
        """
        Args:
            lambda_mmr     : λ_MMR = 0.7 (cross-validated)
            candidate_size : top-C candidates to re-rank (C=50)
        """
        self.lambda_mmr = lambda_mmr
        self.candidate_size = candidate_size

    def rerank(self,
               item_scores: np.ndarray,
               item_content: np.ndarray,
               K: int = 10) -> np.ndarray:
        """
        Apply MMR re-ranking to top candidate items.

        Args:
            item_scores  : relevance scores for all items (n,)
            item_content : normalised content vectors (n, d)
            K            : final list length

        Returns:
            selected_indices : top-K item indices after MMR re-ranking
        """
        if len(item_scores) == 0 or K <= 0:
            return np.array([], dtype=int)

        K = min(K, len(item_scores))

        # Take top-C candidates by raw score
        C = min(self.candidate_size, len(item_scores))
        candidate_idx = np.argpartition(item_scores, -C)[-C:]
        candidate_idx = candidate_idx[np.argsort(item_scores[candidate_idx])[::-1]]

        selected = []
        remaining = list(candidate_idx)

        for _ in range(K):
            if not remaining:
                break

            if not selected:
                # First item: pure relevance
                best = remaining[0]
            else:
                # Eq. 14: i* = argmax [ λ * r̂_ui - (1-λ) * max_{j∈S} sim(c_i, c_j) ]
                selected_content = item_content[selected]  # (|S|, d)

                best_score = -np.inf
                best = None

                for i in remaining:
                    relevance = item_scores[i]
                    # max_{j ∈ S} cosine_sim(c_i, c_j)
                    sims = item_content[i] @ selected_content.T  # (|S|,)
                    max_sim = sims.max() if len(sims) > 0 else 0.0

                    mmr_score = (self.lambda_mmr * relevance
                                 - (1 - self.lambda_mmr) * max_sim)

                    if mmr_score > best_score:
                        best_score = mmr_score
                        best = i

            selected.append(best)
            remaining.remove(best)

        return np.array(selected)


# ═══════════════════════════════════════════════════════════
# EVALUATION METRICS
# ═══════════════════════════════════════════════════════════
class AdaptiRecEvaluator:
    """
    All evaluation metrics reported in the paper.
    Paper: Section V-C.
    """

    def __init__(self, K: int = 10):
        self.K = K

    # ─────────────────────────────────────────
    # Accuracy Metrics
    # ─────────────────────────────────────────
    def precision_at_k(self, recommended: list, relevant: set) -> float:
        """P@K: fraction of recommended items that are relevant."""
        hits = sum(1 for i in recommended[:self.K] if i in relevant)
        return hits / self.K

    def recall_at_k(self, recommended: list, relevant: set) -> float:
        """R@K: fraction of relevant items that are recommended."""
        if not relevant:
            return 0.0
        hits = sum(1 for i in recommended[:self.K] if i in relevant)
        return hits / len(relevant)

    def f1_at_k(self, recommended: list, relevant: set) -> float:
        """F1@K: harmonic mean of P@K and R@K."""
        p = self.precision_at_k(recommended, relevant)
        r = self.recall_at_k(recommended, relevant)
        return (2 * p * r) / (p + r + 1e-10)

    def ndcg_at_k(self, recommended: list, relevant: set) -> float:
        """
        NDCG@K: Normalised Discounted Cumulative Gain.
        Binary relevance: gain = 1 if relevant, else 0.
        """
        dcg = sum(
            1.0 / np.log2(rank + 2)
            for rank, item in enumerate(recommended[:self.K])
            if item in relevant
        )
        # Ideal DCG: all relevant items at top positions
        ideal_hits = min(len(relevant), self.K)
        idcg = sum(1.0 / np.log2(rank + 2) for rank in range(ideal_hits))
        return dcg / (idcg + 1e-10)

    def mrr(self, recommended: list, relevant: set) -> float:
        """MRR: Mean Reciprocal Rank — 1/rank of first relevant item."""
        for rank, item in enumerate(recommended[:self.K]):
            if item in relevant:
                return 1.0 / (rank + 1)
        return 0.0

    def hit_rate_at_k(self, recommended: list, relevant: set) -> float:
        """HR@K: 1 if any of top-K items is relevant, else 0."""
        return float(any(i in relevant for i in recommended[:self.K]))

    # ─────────────────────────────────────────
    # Beyond-Accuracy Metrics
    # ─────────────────────────────────────────
    def ild_at_k(self, recommended: list, item_content: np.ndarray) -> float:
        """
        ILD@K: Intra-List Diversity — average pairwise dissimilarity.
        ILD = (2 / K(K-1)) * Σ_{i≠j} (1 - sim(c_i, c_j))
        """
        items = recommended[:self.K]
        if len(items) < 2:
            return 0.0
        content = item_content[items]  # (K, d)
        # Cosine similarity matrix
        norms = np.linalg.norm(content, axis=1, keepdims=True)
        norms[norms == 0] = 1e-10
        normed = content / norms
        sim_matrix = normed @ normed.T  # (K, K)

        # Pairwise dissimilarity (1 - sim), upper triangle
        total = 0.0
        count = 0
        for i in range(len(items)):
            for j in range(i + 1, len(items)):
                total += 1.0 - sim_matrix[i, j]
                count += 1

        return total / count if count > 0 else 0.0

    def epc_at_k(self, recommended: list, item_popularity: np.ndarray) -> float:
        """
        EPC@K: Expected Popularity Complement — measures long-tail coverage.
        EPC = (1/K) * Σ_{i ∈ rec} (1 - pop(i))
        """
        items = recommended[:self.K]
        if not items:
            return 0.0
        return np.mean(1.0 - item_popularity[items])

    def catalogue_coverage(self, all_recommendations: List[list], n_items: int) -> float:
        """
        COV: Catalogue Coverage — fraction of items recommended at least once.
        COV = |∪_u rec_u| / n_items
        """
        covered = set()
        for rec in all_recommendations:
            covered.update(rec[:self.K])
        return len(covered) / n_items

    # ─────────────────────────────────────────
    # Full Evaluation Runner
    # ─────────────────────────────────────────
    def evaluate(self,
                 recommend_fn,
                 test_df,
                 R_train: sp.csr_matrix,
                 item_content: np.ndarray,
                 item_popularity: np.ndarray,
                 n_neg_samples: int = 99,
                 random_state: int = 42) -> dict:
        """
        Evaluate a recommendation function using the LOO protocol.

        Args:
            recommend_fn    : callable(user_idx) → ranked list of item indices
            test_df         : DataFrame with [user_id, item_id] (mapped to indices)
            R_train         : training interaction matrix for negative sampling
            item_content    : normalised TF-IDF matrix (n_items, d)
            item_popularity : pop(i) array (n_items,)
            n_neg_samples   : 99 random negatives per test case (LOO protocol)
            random_state    : random seed

        Returns:
            metrics_dict : all metrics averaged over users
        """
        rng = np.random.RandomState(random_state)
        n_items = R_train.shape[1]
        R_lil = R_train.tolil()

        metrics_accum = {
            'P@K': [], 'R@K': [], 'F1@K': [], 'NDCG@K': [],
            'MRR': [], 'HR@K': [], 'ILD@K': [], 'EPC@K': []
        }
        all_recs = []

        for _, row in test_df.iterrows():
            user_idx = int(row['user_idx'])
            test_item = int(row['item_idx'])

            # Sample 99 random negatives not in user's training history
            observed = set(R_lil.rows[user_idx])
            neg_pool = list(set(range(n_items)) - observed - {test_item})
            neg_samples = rng.choice(neg_pool,
                                     size=min(n_neg_samples, len(neg_pool)),
                                     replace=False)

            candidate_items = np.array([test_item] + list(neg_samples))

            # Get ranked recommendations from the model
            ranked = recommend_fn(user_idx, candidate_items)
            recommended = list(ranked)
            relevant = {test_item}

            all_recs.append(recommended)

            metrics_accum['P@K'].append(self.precision_at_k(recommended, relevant))
            metrics_accum['R@K'].append(self.recall_at_k(recommended, relevant))
            metrics_accum['F1@K'].append(self.f1_at_k(recommended, relevant))
            metrics_accum['NDCG@K'].append(self.ndcg_at_k(recommended, relevant))
            metrics_accum['MRR'].append(self.mrr(recommended, relevant))
            metrics_accum['HR@K'].append(self.hit_rate_at_k(recommended, relevant))
            metrics_accum['ILD@K'].append(self.ild_at_k(recommended, item_content))
            metrics_accum['EPC@K'].append(self.epc_at_k(recommended, item_popularity))

        cov = self.catalogue_coverage(all_recs, n_items)

        results = {k: float(np.mean(v)) for k, v in metrics_accum.items()}
        results['COV'] = cov

        return results

    @staticmethod
    def print_results(results: dict, model_name: str = "AdaptiRec"):
        """Pretty-print evaluation results."""
        print(f"\n{'='*55}")
        print(f"  {model_name} — Evaluation Results (K=10)")
        print(f"{'='*55}")
        acc_metrics = ['P@K', 'R@K', 'F1@K', 'NDCG@K', 'MRR', 'HR@K']
        div_metrics = ['ILD@K', 'EPC@K', 'COV']
        print("  Accuracy Metrics:")
        for m in acc_metrics:
            if m in results:
                print(f"    {m:<12} {results[m]:.4f}")
        print("  Beyond-Accuracy Metrics:")
        for m in div_metrics:
            if m in results:
                print(f"    {m:<12} {results[m]:.4f}")
        print(f"{'='*55}\n")
