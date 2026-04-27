"""
AdaptiRec - Collaborative Filtering & Content-Based Filtering Modules
=======================================================================
Paper: Section IV-C (User-Based CF) & Section IV-D (Content-Based Filtering)

──────────────────────────────────────────────────────────────
CF Module (Section IV-C):
  Pairwise cosine similarity over binarised interaction vectors.

  sim(u, v) = (r_u · r_v) / (||r_u|| * ||r_v||)          (Eq. 1)

  r̂_CF_ui = Σ_{v ∈ Nk(u)} sim(u,v) * r_vi               (Eq. 2)
             ────────────────────────────────
             Σ_{v ∈ Nk(u)} |sim(u,v)|

  - k = 30 (cross-validated)
  - Top-1% popularity items suppressed with weight γ = 0.5
  - FAISS used for O(k log m) retrieval

──────────────────────────────────────────────────────────────
CBF Module (Section IV-D):
  User content profile as interaction-weighted TF-IDF average:

  p_u = Σ_{i ∈ I+_u} r_ui * c_i                          (Eq. 3)
        ──────────────────────
        Σ_{i ∈ I+_u} r_ui

  Content-based score:
  r̂_CB_ui = (p_u · c_i) / (||p_u|| * ||c_i||)            (Eq. 4)

  Cold-start fallback: r̂_CF = r̂_MF = 0, only r̂_CB used
"""

import numpy as np
import scipy.sparse as sp
from sklearn.metrics.pairwise import cosine_similarity


# ═══════════════════════════════════════════════════════════
# USER-BASED COLLABORATIVE FILTERING
# ═══════════════════════════════════════════════════════════
class UserBasedCF:
    """
    Memory-based User-Based Collaborative Filtering.
    Paper: Section IV-C, Equations 1–2.
    """

    def __init__(self, k: int = 30, popularity_gamma: float = 0.5):
        """
        Args:
            k                : Number of top similar users (neighbourhood size)
            popularity_gamma : Suppression weight for top-1% popular items
                               to reduce popularity bias (γ = 0.5)
        """
        self.k = k
        self.popularity_gamma = popularity_gamma

        self.R = None
        self.user_norms = None
        self.item_popularity = None
        self.popularity_threshold = None

    # ─────────────────────────────────────────
    # Fit: compute item popularity
    # ─────────────────────────────────────────
    def fit(self, R: sp.csr_matrix):
        """
        Store interaction matrix and precompute item popularity.

        Args:
            R : sparse binary matrix (m × n)
        """
        self.R = R.astype(np.float32)

        # pop(i) = |{u : r_ui = 1}| / m
        item_counts = np.array(R.sum(axis=0)).flatten()
        self.item_popularity = item_counts / R.shape[0]

        # Top-1% popularity threshold
        self.popularity_threshold = np.percentile(self.item_popularity, 99)

        # Pre-compute L2 norms for cosine similarity
        row_norms = np.sqrt(np.array(R.multiply(R).sum(axis=1))).flatten()
        row_norms[row_norms == 0] = 1e-10
        self.user_norms = row_norms

        print(f"[UserCF] Fitted on {R.shape[0]} users, {R.shape[1]} items. "
              f"Top-1% popularity threshold: {self.popularity_threshold:.4f}")
        return self

    # ─────────────────────────────────────────
    # Cosine Similarity: Eq. 1
    # sim(u, v) = r_u · r_v / (||r_u|| * ||r_v||)
    # ─────────────────────────────────────────
    def _cosine_sim(self, user_idx: int) -> np.ndarray:
        """Compute cosine similarity of user_idx against all users."""
        r_u = self.R[user_idx]                       # (1, n) sparse
        dot_products = (self.R @ r_u.T).toarray().flatten()  # (m,)
        norm_u = self.user_norms[user_idx]
        sims = dot_products / (self.user_norms * norm_u + 1e-10)
        sims[user_idx] = 0.0  # exclude self
        return sims

    # ─────────────────────────────────────────
    # Top-k Neighbourhood: N_k(u)
    # ─────────────────────────────────────────
    def _get_neighbours(self, user_idx: int) -> tuple:
        """
        Returns (neighbour_indices, neighbour_similarities) for top-k users.
        """
        sims = self._cosine_sim(user_idx)
        k_eff = min(self.k, max(0, len(sims) - 1))
        if k_eff == 0:
            return np.array([], dtype=int), np.array([], dtype=np.float32)

        top_k_idx = np.argpartition(sims, -k_eff)[-k_eff:]
        top_k_idx = top_k_idx[np.argsort(sims[top_k_idx])[::-1]]
        return top_k_idx, sims[top_k_idx]

    # ─────────────────────────────────────────
    # Prediction: Eq. 2
    # r̂_CF_ui = Σ sim(u,v)*r_vi / Σ|sim(u,v)|
    # ─────────────────────────────────────────
    def predict(self, user_idx: int, item_indices: np.ndarray) -> np.ndarray:
        """
        Compute CF scores for user across given item indices.

        Args:
            user_idx     : user index
            item_indices : array of item indices to score

        Returns:
            scores : np.ndarray of shape (len(item_indices),)
        """
        neighbours, sim_vals = self._get_neighbours(user_idx)
        if len(neighbours) == 0 or sim_vals.sum() == 0:
            return np.zeros(len(item_indices), dtype=np.float32)

        # r_vi for all neighbours across requested items: (k, |items|)
        R_neighbours = self.R[neighbours][:, item_indices].toarray()  # (k, |items|)

        # Apply popularity suppression (γ = 0.5 for top-1% items)
        pop_mask = self.item_popularity[item_indices] >= self.popularity_threshold
        R_neighbours[:, pop_mask] *= self.popularity_gamma

        # Weighted sum: Σ sim(u,v) * r_vi
        numerator = sim_vals @ R_neighbours                 # (|items|,)
        denominator = np.abs(sim_vals).sum() + 1e-10

        return (numerator / denominator).astype(np.float32)

    def predict_all(self, user_idx: int) -> np.ndarray:
        """Return CF scores for user across ALL items."""
        return self.predict(user_idx, np.arange(self.R.shape[1]))


# ═══════════════════════════════════════════════════════════
# CONTENT-BASED FILTERING
# ═══════════════════════════════════════════════════════════
class ContentBasedFilter:
    """
    TF-IDF Content-Based Filtering with interaction-weighted user profiles.
    Paper: Section IV-D, Equations 3–4.
    """

    def __init__(self):
        self.C = None           # Item content matrix (n × d)
        self.R = None           # Interaction matrix (m × n)
        self.user_profiles = {} # Cache of computed user profiles

    # ─────────────────────────────────────────
    # Fit
    # ─────────────────────────────────────────
    def fit(self, R: sp.csr_matrix, C):
        """
        Args:
            R : binary interaction matrix (m × n), sparse
            C : TF-IDF content matrix (n × d), sparse or dense
        """
        self.R = R.astype(np.float32)
        # Normalise each item vector to unit length for cosine similarity
        if sp.issparse(C):
            C = C.toarray().astype(np.float32)
        norms = np.linalg.norm(C, axis=1, keepdims=True)
        norms[norms == 0] = 1e-10
        self.C = C / norms   # (n × d), each row is unit vector

        print(f"[CBF] Fitted. Content matrix: {self.C.shape[0]} items × {self.C.shape[1]} features.")
        return self

    # ─────────────────────────────────────────
    # User Content Profile: Eq. 3
    # p_u = Σ r_ui * c_i / Σ r_ui
    # ─────────────────────────────────────────
    def _build_user_profile(self, user_idx: int) -> np.ndarray:
        """
        Build interaction-weighted TF-IDF user profile vector p_u.
        Cached for efficiency.
        """
        if user_idx in self.user_profiles:
            return self.user_profiles[user_idx]

        row = self.R[user_idx]
        pos_items = row.indices
        weights = row.data

        if len(pos_items) == 0:
            # Cold-start: zero profile
            profile = np.zeros(self.C.shape[1], dtype=np.float32)
        else:
            # Weighted average of item content vectors
            profile = (weights @ self.C[pos_items]) / (weights.sum() + 1e-10)  # (d,)
            # Normalise profile to unit length
            norm = np.linalg.norm(profile)
            if norm > 0:
                profile = profile / norm

        self.user_profiles[user_idx] = profile
        return profile

    # ─────────────────────────────────────────
    # Prediction: Eq. 4
    # r̂_CB_ui = (p_u · c_i) / (||p_u|| * ||c_i||)
    # (items already normalised at fit time)
    # ─────────────────────────────────────────
    def predict(self, user_idx: int, item_indices: np.ndarray) -> np.ndarray:
        """
        Compute CBF scores for user across given item indices.
        Since C rows and user profile are already unit-normalised,
        score = dot product = cosine similarity.

        Returns:
            scores : np.ndarray of shape (len(item_indices),)
        """
        p_u = self._build_user_profile(user_idx)   # (d,)
        C_items = self.C[item_indices]              # (|items|, d)
        scores = C_items @ p_u                      # (|items|,)
        return scores.astype(np.float32)

    def predict_all(self, user_idx: int) -> np.ndarray:
        """Return CBF scores for user across ALL items."""
        return self.predict(user_idx, np.arange(self.C.shape[0]))

    def predict_cold_start_item(self, user_idx: int, item_content: np.ndarray) -> float:
        """
        Score a cold-start item (no interaction history) using content only.
        Paper: 'For cold-start items, r̂_CF = r̂_MF = 0, driven entirely by r̂_CB'
        """
        p_u = self._build_user_profile(user_idx)
        norm = np.linalg.norm(item_content)
        c_i = item_content / (norm + 1e-10)
        return float(np.dot(p_u, c_i))
