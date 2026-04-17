"""
NBO Model Testing & Evaluation
================================
Two modes:
  1. Automated evaluation — Leave-one-out hit rate test
  2. Interactive mode — Try predictions with any user/basket

Usage:
  python test_nbo.py
"""

import os
import pandas as pd
import joblib
import random

# Import the prediction function from the main model
from nbo_model import get_nbo, load_data, build_features

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ARTIFACTS_DIR = os.path.join(BASE_DIR, "nbo_model_artifacts")


def load_models():
    """Load pre-trained model artifacts."""
    user_item_matrix = joblib.load(os.path.join(ARTIFACTS_DIR, "user_item_matrix.pkl"))
    similarity_df = joblib.load(os.path.join(ARTIFACTS_DIR, "similarity_matrix.pkl"))
    rules = joblib.load(os.path.join(ARTIFACTS_DIR, "association_rules.pkl"))
    menu = pd.read_csv(os.path.join(BASE_DIR, "Menu.csv"), encoding="utf-8-sig")
    menu.columns = [c.replace("\ufeff", "").strip() for c in menu.columns]
    return user_item_matrix, similarity_df, rules, menu


# ===========================================================================
# TEST 1: Leave-One-Out Evaluation
# ===========================================================================
def leave_one_out_test(purchase_history, user_item_matrix, similarity_df, rules, menu):
    """
    For each user who bought 2+ unique items:
      - Hide one item from their history
      - Ask the model to recommend items (with the remaining items as the basket)
      - Check if the hidden item appears in the top-N recommendations

    This measures: "If a user had already bought items A, B, C, and we hide C,
    does the model recommend C back?"
    """
    print("=" * 60)
    print("TEST 1: Leave-One-Out Hit Rate")
    print("=" * 60)
    print("  For each user, we hide one purchased item and check")
    print("  if the model recommends it back.\n")

    # Get users with 2+ unique items
    user_items = purchase_history.groupby("Email")["itemName"].apply(lambda x: list(set(x))).reset_index()
    user_items = user_items[user_items["itemName"].apply(len) >= 2]

    hits_at_1 = 0
    hits_at_3 = 0
    hits_at_5 = 0
    total = 0
    detailed_results = []

    for _, row in user_items.iterrows():
        email = row["Email"]
        items = row["itemName"]

        # Hide one random item
        hidden_item = random.choice(items)
        remaining_basket = [i for i in items if i != hidden_item]

        # Get recommendations
        recs = get_nbo(email, remaining_basket, user_item_matrix, similarity_df, rules, menu, top_n=5)
        rec_items = [r[0] for r in recs]

        hit_1 = hidden_item in rec_items[:1]
        hit_3 = hidden_item in rec_items[:3]
        hit_5 = hidden_item in rec_items[:5]

        if hit_1:
            hits_at_1 += 1
        if hit_3:
            hits_at_3 += 1
        if hit_5:
            hits_at_5 += 1
        total += 1

        detailed_results.append({
            "Email": email,
            "Hidden Item": hidden_item,
            "Basket": ", ".join(remaining_basket[:3]) + ("..." if len(remaining_basket) > 3 else ""),
            "Top 3 Recs": ", ".join(rec_items[:3]),
            "Hit@3": "YES" if hit_3 else "no",
        })

    print(f"  Users tested: {total}")
    print(f"  Hit Rate @ 1: {hits_at_1}/{total} = {hits_at_1/total*100:.1f}%")
    print(f"  Hit Rate @ 3: {hits_at_3}/{total} = {hits_at_3/total*100:.1f}%")
    print(f"  Hit Rate @ 5: {hits_at_5}/{total} = {hits_at_5/total*100:.1f}%")

    print(f"\n  (Hit Rate = how often the hidden item appears in top-N recommendations)")
    print(f"  (Higher is better. Random baseline for 12 items: @1=8%, @3=25%, @5=42%)")

    # Show some examples
    results_df = pd.DataFrame(detailed_results)
    print(f"\n  Sample results (first 10):")
    print(results_df.head(10).to_string(index=False))

    return hits_at_1/total, hits_at_3/total, hits_at_5/total


# ===========================================================================
# TEST 2: Association Rules Quality Check
# ===========================================================================
def rules_quality_check(rules):
    """Check the quality metrics of discovered association rules."""
    print("\n" + "=" * 60)
    print("TEST 2: Association Rules Quality")
    print("=" * 60)

    print(f"  Total rules: {len(rules)}")
    print(f"  Avg confidence: {rules['confidence'].mean():.3f}")
    print(f"  Avg lift:       {rules['lift'].mean():.3f}")
    print(f"  Rules with lift > 1.5: {len(rules[rules['lift'] > 1.5])}")
    print(f"  Rules with confidence > 30%: {len(rules[rules['confidence'] > 0.3])}")

    print(f"\n  Lift distribution:")
    print(f"    Min:    {rules['lift'].min():.3f}")
    print(f"    Median: {rules['lift'].median():.3f}")
    print(f"    Max:    {rules['lift'].max():.3f}")

    print(f"\n  Strongest rules (lift > 1.5):")
    strong = rules[rules["lift"] > 1.5][["antecedents_str", "consequents_str", "confidence", "lift"]]
    if len(strong) > 0:
        print(strong.to_string(index=False))
    else:
        print("    None found")


# ===========================================================================
# TEST 3: Interactive Mode
# ===========================================================================
def interactive_mode(user_item_matrix, similarity_df, rules, menu):
    """Let the user test predictions interactively."""
    print("\n" + "=" * 60)
    print("TEST 3: Interactive Mode")
    print("=" * 60)

    all_items = list(menu["Nama Item"].values)
    all_emails = list(user_item_matrix.index)

    print("\n  Available menu items:")
    for i, item in enumerate(all_items, 1):
        print(f"    {i:2d}. {item}")

    print(f"\n  Available users: {len(all_emails)} (type email or 'list' to see all)")

    while True:
        print("\n" + "-" * 40)
        email = input("  Enter user email (or 'quit'): ").strip()
        if email.lower() in ("quit", "exit", "q"):
            break
        if email.lower() == "list":
            for e in all_emails:
                print(f"    {e}")
            continue
        if email not in all_emails:
            print(f"  User '{email}' not found. Try again.")
            continue

        # Show user's purchase history
        user_purchases = user_item_matrix.loc[email]
        bought = user_purchases[user_purchases > 0]
        print(f"\n  {email}'s purchase history:")
        for item, qty in bought.items():
            print(f"    - {item} (qty: {int(qty)})")

        basket_input = input("\n  Enter current basket items (comma-separated, or empty): ").strip()
        if basket_input:
            current_basket = [b.strip() for b in basket_input.split(",")]
        else:
            current_basket = []

        recs = get_nbo(email, current_basket, user_item_matrix, similarity_df, rules, menu, top_n=5)

        print(f"\n  NBO Recommendations:")
        for i, (item, score, reason) in enumerate(recs, 1):
            print(f"    {i}. {item}")
            print(f"       Score: {score} | Reason: {reason}")


# ===========================================================================
# Main
# ===========================================================================
def main():
    print("\n" + "=" * 60)
    print("    NBO MODEL TESTING & EVALUATION")
    print("=" * 60)

    # Load models
    print("\nLoading model artifacts...")
    user_item_matrix, similarity_df, rules, menu = load_models()
    print("Models loaded successfully.\n")

    # Also load raw data for leave-one-out test
    _, _, _, _, purchase_history = load_data()

    # Test 1: Leave-one-out
    random.seed(42)  # Reproducible results
    hr1, hr3, hr5 = leave_one_out_test(purchase_history, user_item_matrix, similarity_df, rules, menu)

    # Test 2: Rules quality
    rules_quality_check(rules)

    # Summary
    print("\n" + "=" * 60)
    print("EVALUATION SUMMARY")
    print("=" * 60)
    print(f"  Hit Rate @1: {hr1*100:.1f}% (random baseline: 8.3%)")
    print(f"  Hit Rate @3: {hr3*100:.1f}% (random baseline: 25.0%)")
    print(f"  Hit Rate @5: {hr5*100:.1f}% (random baseline: 41.7%)")
    beats_random = hr3 > 0.25
    print(f"  Model beats random baseline @3: {'YES' if beats_random else 'NO'}")

    # Test 3: Interactive
    print("\n  Would you like to try interactive testing?")
    choice = input("  Enter 'yes' to start interactive mode, or press Enter to skip: ").strip()
    if choice.lower() in ("yes", "y"):
        interactive_mode(user_item_matrix, similarity_df, rules, menu)

    print("\nDone!")


if __name__ == "__main__":
    main()
