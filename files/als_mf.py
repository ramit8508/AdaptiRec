"""
AdaptiRec - ALS Matrix Factorization Module
=============================================
Paper: Section IV-E — ALS Matrix Factorization Module

Decomposes R ∈ {0,1}^{m×n} into P ∈ R^{m×f} and Q ∈ R^{n×f} (f=64)
using the confidence-weighted ALS objective from Hu et al. (2008):

    L_ALS = Σ_{u,i} c_ui (r_ui - p_u^T q_i)^2 + λ(||P||² + ||Q||²)

    c_ui = 1 + α * r_ui   (α = 40)
    r̂_MF_ui = p_u^T q_i

Closed-form ALS updates:
    p_u ← (Q^T C_u Q + λI)^{-1} Q^T C_u r_u
    q_i ← (P^T C_i P + λI)^{-1} P^T C_i r_i
"""

import numpy as np
import scipy.sparse as sp
from tqdm import tqdm


class ALSMatrixFactorization:
    """
    Alternating Least Squares Matrix Factorization with confidence weighting
    for implicit feedback (Hu, Koren & Volinsky 2008).
    
    Paper: Section IV-E, Equations 5–7.
    """

    def __init__(self,
                 n_factors: int = 64,
                 n_epochs: int = 20,
                 alpha: float = 40.0,
                 reg: float = 0.01,
                 random_state: int = 42):
        """
        Args:
            n_factors   : Latent factor dimensionality f = 64 (paper default)
            n_epochs    : Number of ALS alternating iterations
            alpha       : Confidence scaling factor α = 40 (Hu et al.)
            reg         : L2 regularisation λ = 0.01
            random_state: Random seed for reproducibility
        """
        self.n_factors = n_factors
        self.n_epochs = n_epochs
        self.alpha = alpha
        self.reg = reg
        self.random_state = random_state

        self.P = None   # User factor matrix (m × f)
        self.Q = None   # Item factor matrix (n × f)
        self.n_users = None
        self.n_items = None

    # ─────────────────────────────────────────
    # Confidence Matrix: c_ui = 1 + α * r_ui
    # Paper: Eq. 5, c_ui definition
    # ─────────────────────────────────────────
    @staticmethod
    def _confidence(R: sp.csr_matrix, alpha: float) -> sp.csr_matrix:
        """C_ui = 1 + alpha * R_ui  (confidence weight matrix)."""
        C = R.copy().astype(np.float32)
        C.data = 1.0 + alpha * C.data
        return C

    # ─────────────────────────────────────────
    # ALS Update for Users: Eq. 6
    # p_u ← (Q^T C_u Q + λI)^{-1} Q^T C_u r_u
    # ─────────────────────────────────────────
    def _update_user_factors(self, R: sp.csr_matrix, C: sp.csr_matrix):
        """Update all user latent factor vectors."""
        QTQ = self.Q.T @ self.Q  # (f × f)
        lambda_I = self.reg * np.eye(self.n_factors, dtype=np.float32)

        for u in range(self.n_users):
            # Items interacted by user u
            items_u = R[u].indices
            if len(items_u) == 0:
                continue

            # Confidence values for user u's interactions
            c_u = C[u, items_u].toarray().ravel()       # shape: (k,)
            Q_u = self.Q[items_u]                        # shape: (k, f)
            r_u = R[u, items_u].toarray().ravel()        # shape: (k,)

            # Q^T C_u Q + λI
            A = QTQ + Q_u.T @ (np.diag(c_u - 1) @ Q_u) + lambda_I
            # Q^T C_u r_u
            b = Q_u.T @ (c_u * r_u)

            self.P[u] = np.linalg.solve(A, b)

    # ─────────────────────────────────────────
    # ALS Update for Items: Eq. 7
    # q_i ← (P^T C_i P + λI)^{-1} P^T C_i r_i
    # ─────────────────────────────────────────
    def _update_item_factors(self, R: sp.csr_matrix, C: sp.csr_matrix):
        """Update all item latent factor vectors."""
        R_T = R.T.tocsr()
        C_T = C.T.tocsr()

        PTP = self.P.T @ self.P  # (f × f)
        lambda_I = self.reg * np.eye(self.n_factors, dtype=np.float32)

        for i in range(self.n_items):
            users_i = R_T[i].indices
            if len(users_i) == 0:
                continue

            c_i = C_T[i, users_i].toarray().ravel()
            P_i = self.P[users_i]
            r_i = R_T[i, users_i].toarray().ravel()

            A = PTP + P_i.T @ (np.diag(c_i - 1) @ P_i) + lambda_I
            b = P_i.T @ (c_i * r_i)

            self.Q[i] = np.linalg.solve(A, b)

    # ─────────────────────────────────────────
    # Training
    # ─────────────────────────────────────────
    def fit(self, R: sp.csr_matrix):
        """
        Fit ALS-MF model on interaction matrix R.
        
        Args:
            R : scipy.sparse.csr_matrix of shape (m, n), binary {0,1}
        """
        rng = np.random.RandomState(self.random_state)
        self.n_users, self.n_items = R.shape

        # Initialise factor matrices with small random values
        self.P = rng.normal(0, 0.01, (self.n_users, self.n_factors)).astype(np.float32)
        self.Q = rng.normal(0, 0.01, (self.n_items, self.n_factors)).astype(np.float32)

        C = self._confidence(R, self.alpha)

        print(f"[ALS-MF] Training: {self.n_users} users, {self.n_items} items, "
              f"f={self.n_factors}, λ={self.reg}, α={self.alpha}")

        for epoch in tqdm(range(self.n_epochs), desc="ALS Epochs"):
            self._update_user_factors(R, C)
            self._update_item_factors(R, C)

        print("[ALS-MF] Training complete.\n")
        return self

    # ─────────────────────────────────────────
    # Prediction: r̂_MF_ui = p_u^T q_i  (Eq. 7 result)
    # ─────────────────────────────────────────
    def predict(self, user_idx: int, item_indices: np.ndarray) -> np.ndarray:
        """
        Compute MF scores for a user across given items.
        r̂_MF_ui = p_u^T q_i

        Returns:
            scores : np.ndarray of shape (len(item_indices),)
        """
        return self.P[user_idx] @ self.Q[item_indices].T

    def predict_all(self, user_idx: int) -> np.ndarray:
        """Return MF scores for user across ALL items."""
        return self.P[user_idx] @ self.Q.T

    def get_user_embedding(self, user_idx: int) -> np.ndarray:
        """Return latent factor vector e_u ∈ R^f for the user."""
        return self.P[user_idx]

    def get_item_embedding(self, item_idx: int) -> np.ndarray:
        """Return latent factor vector e_i ∈ R^f for the item."""
        return self.Q[item_idx]
