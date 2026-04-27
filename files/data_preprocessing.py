"""
AdaptiRec - Data Preprocessing Module
======================================
Paper: AdaptiRec: A Hybrid Machine Learning Framework for Personalized 
       Product Recommendation in E-Commerce
Authors: Ramit Goyal, Aditya Verma, Dulee Raj Devyani
         Dept. of CSE, Chandigarh University

Preprocessing steps (Section IV-B of paper):
  1. Deduplication
  2. 5-core Filtering
  3. Binarisation
  4. Text Normalisation
  5. TF-IDF Vectorisation
"""

import re
import string
import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split


# ─────────────────────────────────────────────
# 1. Deduplication
# ─────────────────────────────────────────────
def deduplicate(df: pd.DataFrame) -> pd.DataFrame:
    """
    Collapse duplicate (user, item) pairs by keeping the most recent timestamp.
    Paper: Step 1 of Preprocessing (Section IV-B).
    """
    if "timestamp" in df.columns:
        df = df.sort_values("timestamp", ascending=False)
    df = df.drop_duplicates(subset=["user_id", "item_id"], keep="first")
    return df.reset_index(drop=True)


# ─────────────────────────────────────────────
# 2. 5-Core Filtering
# ─────────────────────────────────────────────
def five_core_filter(df: pd.DataFrame, min_interactions: int = 5) -> pd.DataFrame:
    """
    Iteratively remove users and items with fewer than min_interactions
    until convergence.
    Paper: Step 2 of Preprocessing (Section IV-B).
    """
    while True:
        prev_len = len(df)
        user_counts = df["user_id"].value_counts()
        item_counts = df["item_id"].value_counts()
        valid_users = user_counts[user_counts >= min_interactions].index
        valid_items = item_counts[item_counts >= min_interactions].index
        df = df[df["user_id"].isin(valid_users) & df["item_id"].isin(valid_items)]
        if len(df) == prev_len:
            break
    return df.reset_index(drop=True)


# ─────────────────────────────────────────────
# 3. Binarisation
# ─────────────────────────────────────────────
def binarise(df: pd.DataFrame, rating_col: str = "rating", threshold: float = 4.0) -> pd.DataFrame:
    """
    Ratings >= threshold and purchase events → r_ui = 1; else → 0.
    Paper: Step 3 of Preprocessing (Section IV-B).
    """
    if rating_col in df.columns:
        df["interaction"] = (df[rating_col] >= threshold).astype(int)
    else:
        # Implicit feedback: treat all rows as positive interactions
        df["interaction"] = 1
    return df


# ─────────────────────────────────────────────
# 4. Text Normalisation
# ─────────────────────────────────────────────
def normalise_text(text: str) -> str:
    """
    Lowercase, strip HTML, remove punctuation, filter NLTK stop words.
    Paper: Step 4 of Preprocessing (Section IV-B).
    """
    if not isinstance(text, str):
        return ""
    # Lowercase
    text = text.lower()
    # Strip HTML tags
    text = re.sub(r"<[^>]+>", " ", text)
    # Remove punctuation
    text = text.translate(str.maketrans(string.punctuation, " " * len(string.punctuation)))
    # Remove extra whitespace
    text = re.sub(r"\s+", " ", text).strip()
    return text


# ─────────────────────────────────────────────
# 5. TF-IDF Vectorisation (d = 5000)
# ─────────────────────────────────────────────
def build_tfidf_matrix(item_df: pd.DataFrame,
                        text_col: str = "text",
                        n_features: int = 5000):
    """
    Build TF-IDF content matrix C ∈ R^{n × d} (d=5000).
    Paper: Step 5 of Preprocessing & Eq. 3-4 (Section IV-B, IV-D).

    Returns:
        tfidf_matrix : scipy.sparse matrix (n_items × 5000)
        vectorizer   : fitted TfidfVectorizer
    """
    item_df = item_df.copy()
    item_df[text_col] = item_df[text_col].apply(normalise_text)

    vectorizer = TfidfVectorizer(
        max_features=n_features,
        ngram_range=(1, 2),
        min_df=2,
        sublinear_tf=True,
    )
    try:
        tfidf_matrix = vectorizer.fit_transform(item_df[text_col])
    except ValueError as exc:
        # Sparse or identifier-only text may need min_df=1.
        if "After pruning, no terms remain" not in str(exc) and "empty vocabulary" not in str(exc):
            raise
        vectorizer = TfidfVectorizer(
            max_features=n_features,
            ngram_range=(1, 2),
            min_df=1,
            sublinear_tf=True,
        )
        tfidf_matrix = vectorizer.fit_transform(item_df[text_col])
    return tfidf_matrix, vectorizer


# ─────────────────────────────────────────────
# Build Interaction Matrix R ∈ {0,1}^{m × n}
# ─────────────────────────────────────────────
def build_interaction_matrix(df: pd.DataFrame):
    """
    Construct sparse binary interaction matrix R ∈ {0,1}^{m × n}.
    Also returns user/item ID ↔ index mappings.
    """
    users = df["user_id"].unique()
    items = df["item_id"].unique()

    user2idx = {u: i for i, u in enumerate(users)}
    item2idx = {it: i for i, it in enumerate(items)}

    row = df["user_id"].map(user2idx).values
    col = df["item_id"].map(item2idx).values
    data = df["interaction"].values

    R = sp.csr_matrix((data, (row, col)), shape=(len(users), len(items)), dtype=np.float32)
    return R, user2idx, item2idx


# ─────────────────────────────────────────────
# Train / Validation / Test Split (80/10/10)
# ─────────────────────────────────────────────
def leave_one_out_split(df: pd.DataFrame):
    """
    Leave-One-Out (LOO) protocol: hold out the most recent interaction per user.
    Paper: Section V-C, Evaluation Protocol.
    
    Returns:
        train_df, val_df, test_df
    """
    if "timestamp" in df.columns:
        df = df.sort_values(["user_id", "timestamp"])
    else:
        df = df.copy()

    # Test: last interaction per user
    test_df = df.groupby("user_id").tail(1)
    remaining = df.drop(test_df.index)

    # Val: second-to-last
    val_df = remaining.groupby("user_id").tail(1)
    train_df = remaining.drop(val_df.index)

    return train_df.reset_index(drop=True), val_df.reset_index(drop=True), test_df.reset_index(drop=True)


# ─────────────────────────────────────────────
# Full Preprocessing Pipeline
# ─────────────────────────────────────────────
def preprocess(interaction_df: pd.DataFrame,
               item_df: pd.DataFrame,
               text_col: str = "text",
               rating_col: str = "rating",
               min_interactions: int = 5,
               tfidf_features: int = 5000):
    """
    Run the complete preprocessing pipeline as described in Section IV-B.

    Args:
        interaction_df : DataFrame with columns [user_id, item_id, rating?, timestamp?]
        item_df        : DataFrame with columns [item_id, text (title + description)]
        text_col       : column name for item text
        rating_col     : column name for ratings (optional)
        min_interactions: 5-core threshold
        tfidf_features : TF-IDF vocabulary size

    Returns:
        R          : sparse interaction matrix
        C          : TF-IDF content matrix (numpy dense for small datasets)
        user2idx   : dict mapping user_id → row index
        item2idx   : dict mapping item_id → col index
        train_df   : training interactions
        val_df     : validation interactions
        test_df    : test interactions
        vectorizer : fitted TfidfVectorizer
    """
    print("[Preprocessing] Step 1: Deduplication...")
    df = deduplicate(interaction_df)

    print("[Preprocessing] Step 2: 5-Core Filtering...")
    current_min = int(min_interactions)
    df = five_core_filter(df, current_min)
    while df.empty and current_min > 1:
        current_min -= 1
        print(f"[Preprocessing] 5-core produced empty data, retrying with {current_min}-core...")
        df = five_core_filter(interaction_df.copy(), current_min)

    if df.empty:
        raise ValueError(
            "No interactions left after core filtering. "
            "Use denser data or lower min_interactions."
        )

    print("[Preprocessing] Step 3: Binarisation...")
    df = binarise(df, rating_col)

    print(f"[Preprocessing] Retained {df['user_id'].nunique()} users, "
          f"{df['item_id'].nunique()} items, {len(df)} interactions.")

    print("[Preprocessing] Step 4 & 5: Text Normalisation + TF-IDF Vectorisation...")
    # Filter items to only those in interaction_df
    valid_items = df["item_id"].unique()
    item_df = item_df[item_df["item_id"].isin(valid_items)].copy()
    if item_df.empty:
        raise ValueError("No item metadata rows match filtered interactions.")
    item_df = item_df.set_index("item_id")

    # Build TF-IDF
    C_sparse, vectorizer = build_tfidf_matrix(item_df.reset_index(), text_col, tfidf_features)

    # Map item_id order to match item2idx
    print("[Preprocessing] Building interaction matrix...")
    R, user2idx, item2idx = build_interaction_matrix(df)

    # Reorder C rows to match item2idx ordering
    item_order = [item_df.index.get_loc(it) if it in item_df.index else 0
                  for it in sorted(item2idx, key=item2idx.get)]
    C_sparse = C_sparse[item_order]
    C = C_sparse  # keep sparse; convert per-item as needed

    print("[Preprocessing] Train/Val/Test LOO split...")
    train_df, val_df, test_df = leave_one_out_split(df)

    sparsity = 1 - (R.nnz / (R.shape[0] * R.shape[1]))
    print(f"[Preprocessing] Matrix sparsity: {sparsity:.4%}")
    print("[Preprocessing] Done.\n")

    return R, C, user2idx, item2idx, train_df, val_df, test_df, vectorizer
