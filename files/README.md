# AdaptiRec — Complete ML Implementation

**Paper:** AdaptiRec: A Hybrid Machine Learning Framework for Personalized  
Product Recommendation in E-Commerce Using Collaborative Filtering,  
Content-Based Filtering, and Neural Meta-Aggregation

**Authors:** Ramit Goyal, Aditya Verma, Dulee Raj Devyani  
Dept. of CSE, Chandigarh University, Mohali, Punjab, India

---

## File Structure

```
adaptirec/
├── main.py                 ← Full pipeline + demo runner
├── data_preprocessing.py   ← Preprocessing (5-core, TF-IDF, LOO split)
├── als_mf.py               ← ALS Matrix Factorization (Hu et al. 2008)
├── cf_cbf.py               ← User-Based CF + Content-Based Filtering
├── neural_aggregator.py    ← Neural MLP Meta-Aggregator + Trainer
├── evaluation.py           ← MMR re-ranking + all evaluation metrics
└── requirements.txt
```

---

## Architecture Overview

```
Raw Interactions + Item Metadata
         ↓
  Preprocessing: 5-core · Binarise · TF-IDF
         ↓
  ┌──────────┐  ┌──────────┐  ┌──────────┐
  │  ALS-MF  │  │   CBF    │  │  UserCF  │
  │ (Eq.5-7) │  │ (Eq.3-4) │  │ (Eq.1-2) │
  └────┬─────┘  └────┬─────┘  └────┬─────┘
       └──────────────┴─────────────┘
                      ↓
     z = [r̂_CF; r̂_CB; r̂_MF; e_u; e_i] ∈ R^67
                      ↓
         Neural Meta-Aggregator (MLP)
          h1 = ReLU(W1·z)   W1: 128×67
          h2 = ReLU(W2·h1)  W2: 64×128
          r̂  = σ(W3·h2)     W3: 1×64
                      ↓
            MMR Top-K Re-Ranking
```

---

## Quick Start

### Install dependencies
```bash
pip install -r requirements.txt
```

### Run demo (synthetic data)
```bash
python main.py
```

### Use with your own Amazon Electronics data
```python
import pandas as pd
from main import AdaptiRecPipeline

# Load your data
interaction_df = pd.read_csv("Electronics.csv")
# Required columns: user_id, item_id, rating (optional), timestamp (optional)

item_df = pd.read_csv("items.csv")
# Required columns: item_id, text (concatenated title + description)

# Train
pipeline = AdaptiRecPipeline(
    n_factors=64,         # Paper: f=64
    emb_dim=32,           # Paper: e_u, e_i ∈ R^32
    als_epochs=20,
    mlp_epochs=50,
    batch_size=512,
    tfidf_features=5000,  # Paper: d=5000
    K=10
)
pipeline.fit(interaction_df, item_df)

# Recommend
recs = pipeline.recommend(user_id="A1B2C3D4", K=10)
for item_id, score in recs:
    print(f"  {item_id}  →  {score:.4f}")

# Cold-start (new user)
cold_recs = pipeline.recommend_cold_start(
    item_ids_seen=["B08N5KWB9H", "B07VGRJDFY"],
    K=10
)

# Evaluate
results = pipeline.evaluate()
```

---

## Paper Equations Implemented

| Equation | Location | Description |
|----------|----------|-------------|
| Eq. 1 | `cf_cbf.py` | Cosine similarity sim(u,v) |
| Eq. 2 | `cf_cbf.py` | CF prediction r̂_CF |
| Eq. 3 | `cf_cbf.py` | User content profile p_u |
| Eq. 4 | `cf_cbf.py` | CBF score r̂_CB |
| Eq. 5 | `als_mf.py` | ALS-MF objective L_ALS |
| Eq. 6 | `als_mf.py` | ALS user update p_u |
| Eq. 7 | `als_mf.py` | ALS item update q_i |
| Eq. 8 | `neural_aggregator.py` | π_ui confidence weight |
| Eq. 9 | `neural_aggregator.py` | Fusion input z ∈ R^67 |
| Eq. 10 | `neural_aggregator.py` | MLP layer h1 (W1: 128×67) |
| Eq. 11 | `neural_aggregator.py` | MLP layer h2 (W2: 64×128) |
| Eq. 12 | `neural_aggregator.py` | Output r̂ = σ(W3·h2) |
| Eq. 13 | `neural_aggregator.py` | Weighted BCE loss L |
| Eq. 14 | `evaluation.py` | MMR re-ranking |

---

## Results (from paper, Amazon Electronics 5-core)

| Model | P@10 | R@10 | NDCG@10 |
|-------|------|------|---------|
| ALS-MF (baseline) | 0.4249 | 0.3520 | 0.4510 |
| BPR-MF | 0.4198 | 0.3481 | 0.4680 |
| **AdaptiRec** | **0.4732** | **0.4061** | **0.5109** |
| *Gain over ALS-MF* | *+11.4%* | *+15.4%* | *+13.2%* |
