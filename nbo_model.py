"""
Next Best Offer (NBO) Prediction System
========================================
Uses two complementary models:
  1. Market Basket Analysis (Apriori) — "frequently bought together"
  2. User-Item Collaborative Filtering — "users like you also bought"

Usage:
  python nbo_model.py
"""

import os
import warnings
import pandas as pd
import numpy as np
from mlxtend.frequent_patterns import apriori, association_rules
from sklearn.metrics.pairwise import cosine_similarity
import joblib

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ARTIFACTS_DIR = os.path.join(BASE_DIR, "nbo_model_artifacts")

# Apriori thresholds (lowered for small dataset)
MIN_SUPPORT = 0.05
MIN_CONFIDENCE = 0.10
MIN_LIFT = 1.0

# Collaborative filtering
N_SIMILAR_USERS = 5
TOP_N_RECOMMENDATIONS = 3


# ===========================================================================
# STEP 1 — Data Loading & Joining
# ===========================================================================
def load_data():
    """Load and join all CSV tables into a unified purchase history."""
    print("=" * 60)
    print("STEP 1: Loading & joining data")
    print("=" * 60)

    users = pd.read_csv(os.path.join(BASE_DIR, "Users.csv"), encoding="utf-8-sig")
    transactions = pd.read_csv(os.path.join(BASE_DIR, "Transactions.csv"), encoding="utf-8-sig")
    bills = pd.read_csv(os.path.join(BASE_DIR, "Bills.csv"), encoding="utf-8-sig")
    menu = pd.read_csv(os.path.join(BASE_DIR, "Menu.csv"), encoding="utf-8-sig")

    # Clean column names (remove BOM characters)
    for df in [users, transactions, bills, menu]:
        df.columns = [c.replace("\ufeff", "").strip() for c in df.columns]

    print(f"  Users:        {len(users)} rows")
    print(f"  Transactions: {len(transactions)} rows")
    print(f"  Bills:        {len(bills)} rows")
    print(f"  Menu:         {len(menu)} rows")

    # Join: Transactions (Email, Bill Number) → Bills (Bill Number, itemName)
    # Keep only accepted transactions
    txn_accepted = transactions[transactions["Status"] == "accepted"].copy()
    purchase_history = txn_accepted.merge(bills, on="Bill Number", how="inner", suffixes=("_txn", "_bill"))
    purchase_history = purchase_history.merge(users[["Email", "name", "program_name"]], on="Email", how="left")
    purchase_history = purchase_history.merge(
        menu.rename(columns={"Item ID (SKU)": "sku", "Nama Item": "menu_name", "Kategori": "category", "Harga (IDR)": "menu_price"}),
        on="sku",
        how="left",
    )

    # Keep relevant columns
    purchase_history = purchase_history[
        ["Email", "name", "program_name", "Bill Number", "date_time_txn",
         "Transaction Type", "itemName", "quantity", "price", "sku", "category"]
    ].dropna(subset=["itemName"])

    # Remove rows where itemName is empty
    purchase_history = purchase_history[purchase_history["itemName"].str.strip() != ""]

    print(f"\n  Joined purchase records: {len(purchase_history)} rows")
    print(f"  Unique users with purchases: {purchase_history['Email'].nunique()}")
    print(f"  Unique items purchased: {purchase_history['itemName'].nunique()}")

    return users, transactions, bills, menu, purchase_history


# ===========================================================================
# STEP 2 — Feature Engineering
# ===========================================================================
def build_features(purchase_history, menu):
    """Build user-item matrix and transaction baskets."""
    print("\n" + "=" * 60)
    print("STEP 2: Feature engineering")
    print("=" * 60)

    all_items = sorted(menu["Nama Item"].unique())

    # --- User-Item purchase frequency matrix ---
    user_item = purchase_history.groupby(["Email", "itemName"])["quantity"].sum().reset_index()
    user_item_matrix = user_item.pivot_table(index="Email", columns="itemName", values="quantity", fill_value=0)

    # Ensure all menu items are represented
    for item in all_items:
        if item not in user_item_matrix.columns:
            user_item_matrix[item] = 0
    user_item_matrix = user_item_matrix[all_items]

    print(f"  User-Item matrix shape: {user_item_matrix.shape}")

    # --- Binary user-item matrix (for association rules) ---
    user_item_binary = (user_item_matrix > 0).astype(int)

    # --- Transaction baskets (items per bill) ---
    baskets = purchase_history.groupby("Bill Number")["itemName"].apply(list).reset_index()
    baskets.columns = ["Bill Number", "items"]

    # One-hot encode baskets for Apriori
    basket_onehot = baskets["items"].apply(lambda x: pd.Series({item: True for item in x})).fillna(False)
    # Ensure all items present
    for item in all_items:
        if item not in basket_onehot.columns:
            basket_onehot[item] = False
    basket_onehot = basket_onehot[all_items]

    print(f"  Transaction baskets: {len(baskets)}")

    # --- User profile features ---
    user_profiles = purchase_history.groupby("Email").agg(
        total_orders=("Bill Number", "nunique"),
        total_items=("quantity", "sum"),
        total_spend=("price", lambda x: pd.to_numeric(x, errors="coerce").sum()),
        unique_items=("itemName", "nunique"),
        fav_category=("category", lambda x: x.mode().iloc[0] if len(x.mode()) > 0 else "Unknown"),
    ).reset_index()

    print(f"  User profiles: {len(user_profiles)}")
    print(f"\n  Sample user profile:")
    print(user_profiles.head(3).to_string(index=False))

    return user_item_matrix, user_item_binary, basket_onehot, user_profiles


# ===========================================================================
# STEP 3 — Model 1: Market Basket Analysis (Association Rules)
# ===========================================================================
def train_association_rules(basket_onehot):
    """Train Apriori association rules on transaction baskets."""
    print("\n" + "=" * 60)
    print("STEP 3: Training Association Rules (Apriori)")
    print("=" * 60)

    # Find frequent itemsets
    frequent_itemsets = apriori(basket_onehot, min_support=MIN_SUPPORT, use_colnames=True)
    print(f"  Frequent itemsets found: {len(frequent_itemsets)}")

    if len(frequent_itemsets) == 0:
        print("  WARNING: No frequent itemsets found. Try lowering MIN_SUPPORT.")
        return pd.DataFrame()

    # Generate association rules
    rules = association_rules(frequent_itemsets, metric="confidence", min_threshold=MIN_CONFIDENCE)
    rules = rules[rules["lift"] >= MIN_LIFT]

    # Sort by lift (strongest associations first)
    rules = rules.sort_values("lift", ascending=False).reset_index(drop=True)

    # Convert frozensets to readable strings
    rules["antecedents_str"] = rules["antecedents"].apply(lambda x: ", ".join(sorted(x)))
    rules["consequents_str"] = rules["consequents"].apply(lambda x: ", ".join(sorted(x)))

    print(f"  Association rules generated: {len(rules)}")
    if len(rules) > 0:
        print(f"\n  Top 10 rules by lift:")
        display_cols = ["antecedents_str", "consequents_str", "support", "confidence", "lift"]
        print(rules[display_cols].head(10).to_string(index=False))

    return rules


# ===========================================================================
# STEP 4 — Model 2: Collaborative Filtering
# ===========================================================================
def train_collaborative_filtering(user_item_matrix):
    """Build user-user similarity matrix using cosine similarity."""
    print("\n" + "=" * 60)
    print("STEP 4: Training Collaborative Filtering")
    print("=" * 60)

    # Compute cosine similarity between users
    similarity_matrix = cosine_similarity(user_item_matrix)
    similarity_df = pd.DataFrame(
        similarity_matrix,
        index=user_item_matrix.index,
        columns=user_item_matrix.index,
    )

    print(f"  Similarity matrix shape: {similarity_df.shape}")

    # Show example: most similar users for the first user
    sample_user = user_item_matrix.index[0]
    similar = similarity_df[sample_user].sort_values(ascending=False).iloc[1 : N_SIMILAR_USERS + 1]
    print(f"\n  Example — Users most similar to '{sample_user}':")
    for email, score in similar.items():
        print(f"    {email}: similarity = {score:.3f}")

    return similarity_df


# ===========================================================================
# STEP 5 — Combined NBO Prediction
# ===========================================================================
def get_nbo(email, current_basket, user_item_matrix, similarity_df, rules, menu, top_n=TOP_N_RECOMMENDATIONS):
    """
    Get Next Best Offer for a user.

    Args:
        email: User email address
        current_basket: List of item names currently in the basket (can be empty)
        user_item_matrix: User-item purchase matrix
        similarity_df: User-user similarity matrix
        rules: Association rules DataFrame
        menu: Menu DataFrame
        top_n: Number of recommendations to return

    Returns:
        List of (item_name, score, reason) tuples
    """
    all_items = list(user_item_matrix.columns)
    scores = {item: 0.0 for item in all_items}
    reasons = {item: [] for item in all_items}

    # --- Component 1: Association Rules (basket-based) ---
    if len(rules) > 0 and len(current_basket) > 0:
        basket_set = set(current_basket)
        for _, rule in rules.iterrows():
            antecedents = set(rule["antecedents"])
            consequents = set(rule["consequents"])
            # If the basket contains the antecedent items
            if antecedents.issubset(basket_set):
                for item in consequents:
                    if item not in basket_set:
                        rule_score = rule["confidence"] * rule["lift"]
                        scores[item] += rule_score
                        reasons[item].append(f"Association rule (conf={rule['confidence']:.2f}, lift={rule['lift']:.2f})")

    # --- Component 2: Collaborative Filtering (user-based) ---
    if email in similarity_df.index:
        # Find most similar users
        similar_users = similarity_df[email].sort_values(ascending=False).iloc[1 : N_SIMILAR_USERS + 1]
        user_purchases = set(user_item_matrix.columns[user_item_matrix.loc[email] > 0])

        for similar_email, sim_score in similar_users.items():
            if sim_score <= 0:
                continue
            similar_user_items = set(user_item_matrix.columns[user_item_matrix.loc[similar_email] > 0])
            # Items the similar user bought but this user hasn't
            new_items = similar_user_items - user_purchases
            for item in new_items:
                cf_score = sim_score * user_item_matrix.loc[similar_email, item]
                scores[item] += cf_score
                reasons[item].append(f"Similar user '{similar_email}' (sim={sim_score:.2f})")

    # --- Component 3: Popularity fallback ---
    # If no strong signals, add a small popularity bonus
    popularity = user_item_matrix.sum(axis=0)
    max_pop = popularity.max() if popularity.max() > 0 else 1
    for item in all_items:
        scores[item] += 0.1 * (popularity[item] / max_pop)

    # Remove items already in the basket
    for item in current_basket:
        scores[item] = -1

    # Sort and return top N
    ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)[:top_n]
    results = []
    for item, score in ranked:
        reason = "; ".join(reasons[item][:2]) if reasons[item] else "Popular item"
        results.append((item, round(score, 3), reason))

    return results


def generate_all_recommendations(users, user_item_matrix, similarity_df, rules, menu):
    """Generate NBO recommendations for every user."""
    print("\n" + "=" * 60)
    print("STEP 5: Generating recommendations for all users")
    print("=" * 60)

    results = []
    users_with_data = set(user_item_matrix.index)

    for _, user_row in users.iterrows():
        email = user_row["Email"]
        name = user_row["name"]

        if email not in users_with_data:
            # Cold-start: recommend most popular items
            popularity = user_item_matrix.sum(axis=0).sort_values(ascending=False)
            top_items = popularity.head(TOP_N_RECOMMENDATIONS)
            rec_row = {"Email": email, "Name": name}
            for i, (item, _) in enumerate(top_items.items(), 1):
                rec_row[f"Recommendation_{i}"] = item
                rec_row[f"Reason_{i}"] = "Popular item (new user)"
            results.append(rec_row)
        else:
            recommendations = get_nbo(email, [], user_item_matrix, similarity_df, rules, menu)
            rec_row = {"Email": email, "Name": name}
            for i, (item, score, reason) in enumerate(recommendations, 1):
                rec_row[f"Recommendation_{i}"] = item
                rec_row[f"Score_{i}"] = score
                rec_row[f"Reason_{i}"] = reason
            results.append(rec_row)

    results_df = pd.DataFrame(results)
    print(f"  Generated recommendations for {len(results_df)} users")
    print(f"\n  Sample recommendations:")
    sample_cols = ["Email", "Name"]
    for i in range(1, TOP_N_RECOMMENDATIONS + 1):
        if f"Recommendation_{i}" in results_df.columns:
            sample_cols.append(f"Recommendation_{i}")
    print(results_df[sample_cols].head(5).to_string(index=False))

    return results_df


# ===========================================================================
# STEP 6 — Export
# ===========================================================================
def export_outputs(rules, results_df, user_item_matrix, similarity_df):
    """Save all outputs to disk."""
    print("\n" + "=" * 60)
    print("STEP 6: Exporting outputs")
    print("=" * 60)

    # Create artifacts directory
    os.makedirs(ARTIFACTS_DIR, exist_ok=True)

    # --- Association Rules CSV ---
    if len(rules) > 0:
        rules_export = rules[["antecedents_str", "consequents_str", "support", "confidence", "lift"]].copy()
        rules_export.columns = ["If Customer Buys", "Then Recommend", "Support", "Confidence", "Lift"]
        rules_path = os.path.join(BASE_DIR, "association_rules.csv")
        rules_export.to_csv(rules_path, index=False)
        print(f"  Saved: {rules_path}")
    else:
        print("  No association rules to export")

    # --- NBO Results CSV ---
    results_path = os.path.join(BASE_DIR, "nbo_results.csv")
    results_df.to_csv(results_path, index=False)
    print(f"  Saved: {results_path}")

    # --- Pickled model artifacts ---
    joblib.dump(user_item_matrix, os.path.join(ARTIFACTS_DIR, "user_item_matrix.pkl"))
    joblib.dump(similarity_df, os.path.join(ARTIFACTS_DIR, "similarity_matrix.pkl"))
    if len(rules) > 0:
        joblib.dump(rules, os.path.join(ARTIFACTS_DIR, "association_rules.pkl"))
    print(f"  Saved model artifacts to: {ARTIFACTS_DIR}")


# ===========================================================================
# STEP 7 — Demo
# ===========================================================================
def demo(user_item_matrix, similarity_df, rules, menu):
    """Run a live demo showing NBO predictions."""
    print("\n" + "=" * 60)
    print("DEMO: Live NBO Predictions")
    print("=" * 60)

    demo_cases = [
        {
            "email": "adi.wijaya@example.com",
            "basket": [],
            "label": "User with history, empty basket",
        },
        {
            "email": "adi.wijaya@example.com",
            "basket": ["Nasi Goreng"],
            "label": "User with history, has Nasi Goreng in basket",
        },
        {
            "email": "adi.wijaya@example.com",
            "basket": ["Meat Croquette", "Nasi Goreng"],
            "label": "User with history, has Meat Croquette + Nasi Goreng",
        },
    ]

    for case in demo_cases:
        print(f"\n  Scenario: {case['label']}")
        print(f"  User: {case['email']}")
        print(f"  Current basket: {case['basket'] if case['basket'] else '(empty)'}")

        recs = get_nbo(case["email"], case["basket"], user_item_matrix, similarity_df, rules, menu)
        print(f"  Recommendations:")
        for i, (item, score, reason) in enumerate(recs, 1):
            print(f"    {i}. {item} (score: {score}) — {reason}")


# ===========================================================================
# Main
# ===========================================================================
def main():
    print()
    print("=" * 60)
    print("    NEXT BEST OFFER (NBO) PREDICTION SYSTEM")
    print("=" * 60)
    print()

    # Step 1: Load data
    users, transactions, bills, menu, purchase_history = load_data()

    # Step 2: Feature engineering
    user_item_matrix, user_item_binary, basket_onehot, user_profiles = build_features(purchase_history, menu)

    # Step 3: Association rules
    rules = train_association_rules(basket_onehot)

    # Step 4: Collaborative filtering
    similarity_df = train_collaborative_filtering(user_item_matrix)

    # Step 5: Generate recommendations
    results_df = generate_all_recommendations(users, user_item_matrix, similarity_df, rules, menu)

    # Step 6: Export
    export_outputs(rules, results_df, user_item_matrix, similarity_df)

    # Step 7: Demo
    demo(user_item_matrix, similarity_df, rules, menu)

    print("\n" + "=" * 60)
    print("DONE! All outputs saved.")
    print("=" * 60)


if __name__ == "__main__":
    main()
