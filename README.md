# Next Best Offer (NBO) Prediction System

A machine learning system that predicts the **next best product to offer** to a customer based on their purchase history and current basket. Built for the TAD Membership F&B merchant ecosystem.

---

## Table of Contents

- [Overview](#overview)
- [System Architecture](#system-architecture)
- [How It Works](#how-it-works)
  - [Training Pipeline](#training-pipeline)
  - [Inference (Prediction)](#inference-prediction)
- [Getting Started](#getting-started)
  - [Prerequisites](#prerequisites)
  - [Installation](#installation)
  - [Training the Model](#training-the-model)
  - [Testing the Model](#testing-the-model)
- [Data Schema](#data-schema)
- [Output Files](#output-files)
- [Implementation Recommendations](#implementation-recommendations)
  - [Production Integration](#production-integration)
  - [Improving Model Performance](#improving-model-performance)
  - [Scaling Considerations](#scaling-considerations)
- [Evaluation Results](#evaluation-results)

---

## Overview

The NBO system uses **two complementary models** that work together:

| Model | Technique | Purpose | When to Use |
|-------|-----------|---------|-------------|
| **Market Basket Analysis** | Apriori / Association Rules | "Frequently bought together" | User has items in their basket |
| **Collaborative Filtering** | User-User Cosine Similarity | "Users like you also bought" | Personalized recommendations |

Both models are combined into a single scoring function that ranks all menu items and returns the top-N recommendations with reasoning.

---

## System Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                     DATA SOURCES                            │
│  Users.csv ──> Transactions.csv ──> Bills.csv ──> Menu.csv  │
└───────────────────────┬─────────────────────────────────────┘
                        │
                   Data Pipeline
                   (Join & Clean)
                        │
                        v
┌─────────────────────────────────────────────────────────────┐
│                  FEATURE ENGINEERING                        │
│  ┌──────────────────┐  ┌──────────────────────────────┐     │
│  │ User-Item Matrix │  │  Transaction Baskets         │     │
│  │  (100 x 12)      │  │  (Items per Bill)            │     │
│  └────────┬─────────┘  └──────────────┬───────────────┘     │
│           │                           │                     │
│           v                           v                     │
│  ┌──────────────────┐  ┌──────────────────────────────┐     │
│  │ Model 2:         │  │ Model 1:                     │     │
│  │ Collaborative    │  │ Association Rules             │     │
│  │ Filtering        │  │ (Apriori)                     │     │
│  │ (Cosine Sim)     │  │                               │     │
│  └────────┬─────────┘  └──────────────┬───────────────┘     │
│           │                           │                     │
│           └───────────┬───────────────┘                     │
│                       v                                     │
│            ┌─────────────────────┐                          │
│            │  Combined Scoring   │                          │
│            │  + Popularity       │                          │
│            │    Fallback         │                          │
│            └─────────┬───────────┘                          │
│                      │                                      │
└──────────────────────┼──────────────────────────────────────┘
                       v
              Ranked Recommendations
              (Item, Score, Reason)
```

---

## How It Works

### Training Pipeline

The training pipeline (`nbo_model.py`) runs in 6 steps:

#### Step 1: Data Loading & Joining

All four CSV tables are merged into a unified purchase history:

```
Users (Email) → Transactions (Email, Bill Number) → Bills (Bill Number, SKU) → Menu (SKU)
```

Only **accepted** transactions are included (declined/expired are filtered out).

#### Step 2: Feature Engineering

Two key data structures are built:

- **User-Item Matrix** (100 users × 12 items): Each cell contains the total quantity of that item purchased by that user. Used by the Collaborative Filtering model.

- **Transaction Baskets** (82 unique baskets): Each basket is a list of items that appeared on the same bill. Used by the Association Rules model.

#### Step 3: Association Rules (Apriori Algorithm)

The Apriori algorithm scans all transaction baskets to find **items that are frequently purchased together**.

**Key parameters:**
- `MIN_SUPPORT = 0.05` — An itemset must appear in at least 5% of baskets
- `MIN_CONFIDENCE = 0.10` — A rule must predict the consequent correctly at least 10% of the time
- `MIN_LIFT = 1.0` — A rule must be better than random chance

**Output:** Association rules like:
> "If customer buys Mie Goreng Jawa → recommend Nasi Goreng + Sandwich Tuna Mayo" (confidence: 17%, lift: 2.02)

- **Support**: How often this combination appears in all baskets
- **Confidence**: Given the antecedent, how often the consequent also appears
- **Lift**: How much better than random this rule is (>1 = better than chance)

#### Step 4: Collaborative Filtering

A **user-user similarity matrix** is computed using cosine similarity on the User-Item Matrix.

For each user, the system identifies the N most similar users (default: 5) and looks at what items those similar users purchased that this user hasn't tried yet.

#### Step 5: Combined Scoring

For a given user and their current basket, the system calculates a **combined score** for each menu item:

```
Score(item) = Association_Score + CF_Score + Popularity_Bonus

Where:
  Association_Score = confidence × lift  (for rules matching the current basket)
  CF_Score = similarity × quantity       (from similar users' purchases)
  Popularity_Bonus = 0.1 × (item_popularity / max_popularity)
```

Items already in the basket are excluded. The remaining items are ranked by score.

#### Step 6: Export

Three types of outputs are saved:
- CSV files for human inspection
- Pickled model artifacts for programmatic reuse

---

### Inference (Prediction)

To get a prediction, call the `get_nbo()` function:

```python
from nbo_model import get_nbo
import joblib
import pandas as pd

# Load saved models
user_item_matrix = joblib.load("nbo_model_artifacts/user_item_matrix.pkl")
similarity_df = joblib.load("nbo_model_artifacts/similarity_matrix.pkl")
rules = joblib.load("nbo_model_artifacts/association_rules.pkl")
menu = pd.read_csv("Menu.csv", encoding="utf-8-sig")

# Get recommendations
recommendations = get_nbo(
    email="adi.wijaya@example.com",   # User's email
    current_basket=["Nasi Goreng"],    # Items currently in basket (can be [])
    user_item_matrix=user_item_matrix,
    similarity_df=similarity_df,
    rules=rules,
    menu=menu,
    top_n=3                            # Number of recommendations
)

# Output: list of (item_name, score, reason) tuples
for item, score, reason in recommendations:
    print(f"{item} (score: {score}) - {reason}")
```

**Example output:**
```
Air Mineral (600ml) (score: 4.118) - Association rule (conf=0.28, lift=1.08); Similar user (sim=0.94)
Meat Croquette (score: 3.876) - Similar user 'akbar.hasan@mail.com' (sim=0.95)
Mie Goreng Jawa (score: 1.009) - Association rule (conf=0.17, lift=1.57)
```

---

## Getting Started

### Prerequisites

- Python 3.8+
- pip

### Installation

```bash
pip install pandas mlxtend scikit-learn joblib
```

### Training the Model

```bash
python nbo_model.py
```

This will:
1. Load all CSV data files
2. Train both models
3. Print a summary of results
4. Save outputs to `association_rules.csv`, `nbo_results.csv`, and `nbo_model_artifacts/`

### Testing the Model

```bash
python test_nbo.py
```

This runs:
1. **Leave-One-Out Evaluation** — Automated accuracy test (hides one item per user, checks if model predicts it back)
2. **Association Rules Quality Check** — Reports on rule strength metrics
3. **Interactive Mode** — Manually test predictions by entering a user email and basket items

### Serving the Model as an API

Install API dependencies:

```bash
pip install fastapi uvicorn
```

Start server:

```bash
uvicorn nbo_api:app --reload --host 0.0.0.0 --port 8000
```

Call endpoint:

```bash
curl -X POST "http://127.0.0.1:8000/recommend" \
  -H "Content-Type: application/json" \
  -d '{"email":"adi.wijaya@example.com","basket":["Nasi Goreng"],"top_n":5}'
```

Health check:

```bash
curl "http://127.0.0.1:8000/health"
```

---

## Data Schema

### Users.csv
| Column | Type | Description |
|--------|------|-------------|
| Email | string | Primary key, user identifier |
| phone_number | string | User's phone number |
| name | string | Full name |
| card_number | string | Membership card number |
| program_name | string | "TAD Membership" or "TAD Membership Subscription" |

### Transactions.csv
| Column | Type | Description |
|--------|------|-------------|
| date_time | datetime | Transaction timestamp |
| Transaction ID | string | Unique transaction ID |
| Email | string | Foreign key → Users |
| Merchant Name | string | Merchant identifier |
| Store | string | Store/channel (FnB Merchant, Mobile App, Website, Referral) |
| Transaction Type | string | Type (Wallet Topup, Redemption, Activation, etc.) |
| Bill Number | string | Foreign key → Bills |
| Status | string | accepted / decline / expired |

### Bills.csv
| Column | Type | Description |
|--------|------|-------------|
| date_time | datetime | Bill timestamp |
| Bill Number | string | Primary key, links to Transactions |
| itemName | string | Menu item name |
| quantity | int | Quantity ordered |
| price | float | Total price (quantity × unit price) |
| sku | string | Foreign key → Menu |

### Menu.csv
| Column | Type | Description |
|--------|------|-------------|
| Item ID (SKU) | string | Primary key |
| Nama Item | string | Item name |
| Kategori | string | Category (Makanan / Minuman) |
| Harga (IDR) | int | Unit price in IDR |

---

## Output Files

| File | Description |
|------|-------------|
| `association_rules.csv` | All discovered co-purchase rules with support, confidence, and lift |
| `nbo_results.csv` | Top-3 recommendations for every user with scores and reasoning |
| `nbo_model_artifacts/user_item_matrix.pkl` | Pickled user-item purchase matrix |
| `nbo_model_artifacts/similarity_matrix.pkl` | Pickled user-user cosine similarity matrix |
| `nbo_model_artifacts/association_rules.pkl` | Pickled association rules DataFrame |

---

## Implementation Recommendations

### Production Integration

#### 1. REST API Wrapper
Wrap the `get_nbo()` function in a REST API (e.g., Flask or FastAPI) for real-time inference:

```python
from fastapi import FastAPI
from nbo_model import get_nbo
import joblib, pandas as pd

app = FastAPI()

# Load models once at startup
user_item_matrix = joblib.load("nbo_model_artifacts/user_item_matrix.pkl")
similarity_df = joblib.load("nbo_model_artifacts/similarity_matrix.pkl")
rules = joblib.load("nbo_model_artifacts/association_rules.pkl")
menu = pd.read_csv("Menu.csv", encoding="utf-8-sig")

@app.post("/recommend")
def recommend(email: str, basket: list[str] = []):
    recs = get_nbo(email, basket, user_item_matrix, similarity_df, rules, menu)
    return [{"item": item, "score": score, "reason": reason}
            for item, score, reason in recs]
```

#### 2. Batch Predictions
For marketing campaigns, use the pre-generated `nbo_results.csv` directly. It contains personalized top-3 recommendations for all 100 users.

#### 3. Scheduled Retraining
Set up a cron job or scheduled task to re-run `python nbo_model.py` periodically (e.g., daily or weekly) as new transaction data comes in. The model artifacts will be overwritten with updated models.

---

### Improving Model Performance

#### More Data
The current dataset is small (100 users, 12 items, ~1,240 purchase records). Model accuracy will improve significantly with:
- **More transaction history** (months/years of data instead of days)
- **More users** (1,000+ for collaborative filtering to shine)
- **More items** (larger menu catalog)

#### Additional Features
Consider incorporating:
- **Time-of-day features** — Recommend coffee in the morning, meals at lunch
- **Day-of-week patterns** — Different preferences on weekdays vs weekends
- **Recency weighting** — Weight recent purchases higher than old ones
- **Price sensitivity** — Factor in user's average spend level
- **Category preferences** — Users who prefer Minuman vs Makanan

#### Advanced Models
When data volume grows, consider upgrading to:
- **Matrix Factorization (SVD/NMF)** — Better at capturing latent preferences, works well with 1,000+ users
- **Sequence-aware models (GRU4Rec, SASRec)** — Captures the *order* of purchases, not just what items
- **Hybrid models** — Combine content-based features (item category, price) with collaborative signals
- **Contextual bandits** — Learn from real-time feedback (did the user accept the recommendation?)

---

### Scaling Considerations

| Scale | Recommendation |
|-------|---------------|
| **< 1K users, < 100 items** | Current approach (Apriori + CF) works well |
| **1K-100K users** | Switch to Matrix Factorization (e.g., `implicit` library) |
| **100K+ users** | Use approximate nearest neighbors (e.g., FAISS, Annoy) for similarity |
| **Real-time serving** | Pre-compute recommendations, serve from Redis/cache |
| **A/B testing** | Track click-through rates on recommendations to measure real-world impact |

---

## Evaluation Results

Tested using Leave-One-Out evaluation (hide one item per user, check if model recommends it):

| Metric | Model | Random Baseline | Improvement |
|--------|-------|-----------------|-------------|
| Hit Rate @1 | 9.0% | 8.3% | +8% |
| Hit Rate @3 | 38.0% | 25.0% | +52% |
| Hit Rate @5 | 83.0% | 41.7% | +99% |

The model correctly predicts a user's hidden purchase in its top-5 recommendations **83% of the time**, nearly double the random baseline.
