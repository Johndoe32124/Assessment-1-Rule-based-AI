import pandas as pd
from sklearn.model_selection import train_test_split

from config import RESULTS as OUTPUT
from data import load_car_data
from rule_engine import Rule, RuleEngine, evaluate_predictions, per_class_report

SEED = 42


def matching_rows(frame, conditions):
    # Rows that fit every condition in a rule.
    mask = pd.Series(True, index=frame.index)

    for feature, expected in conditions.items():
        if isinstance(expected, (list, tuple, set, frozenset)):
            mask = mask & frame[feature].isin(list(expected))
        else:
            mask = mask & (frame[feature] == expected)

    return mask


# Load the same data and split as main.py.
X, y = load_car_data()
y = y.astype(str)

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=SEED,
    stratify=y,
)

# These rules were written by hand from what makes sense for a car.
# We only ever look at the training rows when checking them.
V1_RULES = [
    Rule(
        name="R1_low_safety",
        conditions={"safety": "low"},
        conclusion="unacc",
    ),
]

V2_RULES = [
    Rule(
        name="R1_low_safety",
        conditions={"safety": "low"},
        conclusion="unacc",
    ),
    Rule(
        name="R2_two_person",
        conditions={"persons": "2"},
        conclusion="unacc",
    ),
]

V3_RULES = [
    Rule(
        name="M01_safety_low",
        conditions={"safety": "low"},
        conclusion="unacc",
    ),
    Rule(
        name="M02_two_person",
        conditions={"persons": "2"},
        conclusion="unacc",
    ),
    Rule(
        name="M03_premium_run_cost",
        conditions={"maint": "vhigh", "buying": ["vhigh", "high"]},
        conclusion="unacc",
    ),
    Rule(
        name="M04_run_cost_and_small_boot",
        conditions={"maint": "vhigh", "lug_boot": "small"},
        conclusion="unacc",
    ),
    Rule(
        name="M05_premium_price_high_run_cost",
        conditions={"buying": "vhigh", "maint": "high"},
        conclusion="unacc",
    ),
    Rule(
        name="M06_high_run_cost_small_boot",
        conditions={"maint": "high", "lug_boot": "small"},
        conclusion="unacc",
    ),
    Rule(
        name="M07_high_price_high_run_cost",
        conditions={"buying": "high", "maint": "high", "safety": "med"},
        conclusion="unacc",
    ),
    Rule(
        name="M08_very_good",
        conditions={
            "safety": "high",
            "persons": ["4", "more"],
            "buying": ["low", "med"],
            "maint": ["low", "med"],
            "lug_boot": ["med", "big"],
        },
        conclusion="vgood",
    ),
    Rule(
        name="M09_good",
        conditions={
            "safety": ["med", "high"],
            "persons": ["4", "more"],
            "buying": ["low", "med"],
            "maint": ["low", "med"],
        },
        conclusion="good",
    ),
    Rule(
        name="M10_acceptable",
        conditions={
            "safety": ["med", "high"],
            "persons": ["4", "more"],
        },
        conclusion="acc",
    ),
]

VARIATIONS = {
    "manual_v1": V1_RULES,
    "manual_v2": V2_RULES,
    "manual_v3": V3_RULES,
}

# 1. Show how well each hand-written rule behaves on the training data.
print("=" * 78)
print("TRAINING EVIDENCE FOR THE MANUALLY AUTHORED RULES")
print("=" * 78)

train_frame = X_train.astype(str).copy()
train_frame["class"] = y_train.to_numpy()

justification = []

for variation, rules in VARIATIONS.items():
    print(f"\n--- {variation} ---")

    for rule in rules:
        covered = train_frame[matching_rows(train_frame, rule.conditions)]
        counts = covered["class"].value_counts()
        coverage = len(covered)
        dominant = counts.idxmax() if coverage else "-"
        purity = counts.max() / coverage if coverage else 0.0

        justification.append({
            "variation": variation,
            "rule": rule.name,
            "conclusion": rule.conclusion,
            "train_support": coverage,
            "train_dominant": dominant,
            "train_purity": purity,
            "train_errors": int(
                coverage - counts.get(rule.conclusion, 0)
            ),
        })

        print(
            f"  {rule.name:32s} support={coverage:5d}  "
            f"dominant={dominant:6s}  purity={purity:.3f}"
        )

justification_df = pd.DataFrame(justification)
justification_df.to_csv(
    OUTPUT / "manual_justification.csv", index=False
)

# 2. Test every variation on the held-out rows.
print("\n" + "=" * 78)
print("HELD-OUT TEST EVALUATION OF THE MANUAL RULE BASES")
print("=" * 78)

labels = ["acc", "good", "unacc", "vgood"]
summary = []
prediction_frame = pd.DataFrame(index=y_test.index)
prediction_frame["actual"] = y_test.to_numpy()

for variation, rules in VARIATIONS.items():
    # Open version: if no rule says anything, answer "unclassified".
    open_engine = RuleEngine(rules, default="unclassified")
    open_predictions, explanations = open_engine.predict(X_test)

    # fall back to unacc so it always gives a real class.
    closed_engine = RuleEngine(rules, default="unacc")
    closed_predictions, _ = closed_engine.predict(X_test)

    fired = pd.Series(
        [prediction != "unclassified" for prediction in open_predictions],
        index=y_test.index,
    )

    coverage = float(fired.mean())
    covered_actual = y_test[fired]
    covered_predicted = pd.Series(
        open_predictions, index=y_test.index
    )[fired]

    covered_accuracy = (
        float((covered_actual == covered_predicted).mean())
        if fired.any() else 0.0
    )

    open_metrics = evaluate_predictions(
        y_test,
        [
            prediction if prediction != "unclassified" else "unacc"
            for prediction in open_predictions
        ],
        labels=labels,
    )
    closed_metrics = evaluate_predictions(
        y_test, closed_predictions, labels=labels
    )

    rule_count, avg_conditions = closed_engine.complexity()

    summary.append({
        "system": variation,
        "rule_count": rule_count,
        "avg_conditions_per_rule": avg_conditions,
        "coverage": coverage,
        "covered_accuracy": covered_accuracy,
        "open_accuracy": open_metrics["accuracy"],
        "accuracy": closed_metrics["accuracy"],
        "balanced_accuracy": closed_metrics["balanced_accuracy"],
        "macro_f1": closed_metrics["macro_f1"],
        "weighted_f1": closed_metrics["weighted_f1"],
    })

    prediction_frame[variation] = closed_predictions
    prediction_frame[f"{variation}_explanation"] = explanations

    print(f"\n--- {variation} ---")
    print(f"  rules                      {rule_count}")
    print(f"  avg conditions per rule    {avg_conditions:.2f}")
    print(f"  coverage                   {coverage:.3f}")
    print(f"  accuracy on covered rows   {covered_accuracy:.4f}")
    print(f"  accuracy (closed set)      {closed_metrics['accuracy']:.4f}")
    print(
        f"  balanced accuracy          "
        f"{closed_metrics['balanced_accuracy']:.4f}"
    )
    print(f"  macro-F1                   {closed_metrics['macro_f1']:.4f}")
    print(f"  weighted F1                {closed_metrics['weighted_f1']:.4f}")
    print(
        "  per class:\n"
        + per_class_report(
            y_test, closed_predictions, labels=labels
        ).round(3).to_string(index=False)
    )

summary_df = pd.DataFrame(summary)
summary_df.to_csv(OUTPUT / "manual_variations.csv", index=False)

# 3. Save predictions, the final confusion matrix and the rule listing.
prediction_frame.to_csv(OUTPUT / "manual_predictions.csv")

final_predictions = prediction_frame["manual_v3"]
final_labels = sorted(set(y_test) | set(final_predictions))
final_matrix = evaluate_predictions(
    y_test, final_predictions, labels=final_labels
)["confusion_matrix"]

pd.DataFrame(
    final_matrix,
    index=final_labels,
    columns=final_labels,
).to_csv(OUTPUT / "manual_confusion_matrix.csv")

listing = []
for variation, rules in VARIATIONS.items():
    listing.append(f"[{variation}]")
    for rule in rules:
        listing.append("  " + RuleEngine.describe(rule))
    listing.append("")

(OUTPUT / "manual_rules.txt").write_text(
    "\n".join(listing), encoding="utf-8"
)

print("\nSummary of the manual rule base variations:")
print(summary_df.round(4).to_string(index=False))
print(f"\nFiles saved in: {OUTPUT.resolve()}")
