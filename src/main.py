import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeClassifier, export_text
import matplotlib.pyplot as plt
import seaborn as sns

from config import RESULTS as OUTPUT
from data import load_car_data
from rule_engine import RuleEngine
from rule_induction import induce_rules, rules_to_text
from tree_rules import extract_leaf_rules
from tree_rules import rules_to_text as tree_rules_to_text

SEED = 42
DEPTHS = [2, 4, 6]


def score(y_true, y_pred):
    # The same four numbers for every model, so comparisons are fair.
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(
            y_true, y_pred, average="macro", zero_division=0
        ),
        "weighted_f1": f1_score(
            y_true, y_pred, average="weighted", zero_division=0
        ),
    }


def avg_conditions(rules):
    # Average number of tests per rule.
    if not rules:
        return 0
    return sum(len(rule.conditions) for rule in rules) / len(rules)


# 1. Load the data and show a quick summary.
X, y = load_car_data()

print("Dataset shape:", X.shape)
print("\nClass distribution:")
print(y.value_counts())
print("\nMissing values:", X.isna().sum().sum())

# 2. Hold out 20% for testing, keeping the class mix the same.
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=SEED,
    stratify=y,
)

# 3. One-hot encode so the tree never thinks "2" is less than "3".
encoder = OneHotEncoder(handle_unknown="ignore")
X_train_enc = encoder.fit_transform(X_train)
X_test_enc = encoder.transform(X_test)
feature_names = encoder.get_feature_names_out(X.columns)

# 4. Train a few trees at different depths.
results = []
all_predictions = pd.DataFrame(index=y_test.index)
all_predictions["actual"] = y_test

for depth in DEPTHS:
    model = DecisionTreeClassifier(max_depth=depth, random_state=SEED)
    model.fit(X_train_enc, y_train)

    # Turn the tree into rules and run them through the same engine as
    # the manual and induced rule bases.
    tree_rules, tree_default = extract_leaf_rules(model, encoder)
    engine = RuleEngine(tree_rules, default=tree_default)
    predictions, _ = engine.predict(X_test)

    # Just a sanity check: the rules should predict exactly like the tree.
    agreement = float(
        (np.asarray(predictions) == model.predict(X_test_enc)).mean()
    )
    print(f"Depth {depth}: engine matches tree on {agreement:.4f} of rows")

    all_predictions[f"depth_{depth}"] = predictions

    row = {
        "system": f"depth_{depth}",
        "max_depth": depth,
        "actual_depth": model.get_depth(),
    }
    row.update(score(y_test, predictions))
    row["rule_count"] = len(tree_rules)
    row["avg_conditions_per_rule"] = avg_conditions(tree_rules)
    results.append(row)

    # Save the rules, the tree text and a confusion matrix.
    (OUTPUT / f"rules_depth_{depth}.txt").write_text(
        tree_rules_to_text(
            tree_rules,
            default=tree_default,
            title=f"Tree-derived rule base, maximum depth {depth}",
        ),
        encoding="utf-8",
    )

    (OUTPUT / f"tree_depth_{depth}.txt").write_text(
        export_text(
            model,
            feature_names=list(feature_names),
            decimals=3,
        ),
        encoding="utf-8",
    )

    labels = model.classes_
    matrix = confusion_matrix(y_test, predictions, labels=labels)
    fig, ax = plt.subplots(figsize=(7, 5))
    sns.heatmap(
        matrix,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=labels,
        yticklabels=labels,
        ax=ax,
    )
    ax.set_xlabel("Predicted class")
    ax.set_ylabel("Actual class")
    ax.set_title(f"Confusion matrix: maximum depth {depth}")
    fig.tight_layout()
    fig.savefig(OUTPUT / f"confusion_depth_{depth}.png", dpi=160)
    plt.close(fig)

    print(f"\n--- Decision tree depth {depth} ---")
    print(classification_report(y_test, predictions, zero_division=0))
    print(tree_rules_to_text(tree_rules, default=tree_default))

# 5. Now grow a rule base from the training data only.
print("\n--- Induced rule base ---")

induced_rules, induced_default = induce_rules(
    X_train,
    y_train.astype(str),
    max_literals=4,
    min_support=10,
    min_gain=0.0,
)

engine = RuleEngine(
    [rule.to_rule() for rule in induced_rules],
    default=induced_default,
)
induced_predictions, _ = engine.predict(X_test)
all_predictions["induced_rules"] = induced_predictions

row = {
    "system": "induced_rules",
    "max_depth": None,
    "actual_depth": None,
}
row.update(score(y_test, induced_predictions))
row["rule_count"] = len(induced_rules)
row["avg_conditions_per_rule"] = avg_conditions(induced_rules)
results.append(row)

(OUTPUT / "rules_induced.txt").write_text(
    rules_to_text(induced_rules), encoding="utf-8"
)

print(f"Rules induced: {len(induced_rules)}")
print(f"Fallback class: {induced_default}")
print(classification_report(y_test, induced_predictions, zero_division=0))

# 6. Save the tables so the analysis script can pick them up.
results_df = pd.DataFrame(results)
results_df.to_csv(OUTPUT / "metrics.csv", index=False)
all_predictions.to_csv(OUTPUT / "test_predictions.csv")

print("\nSummary of experimental results:")
print(results_df.round(4).to_string(index=False))
print(f"\nFiles saved in: {OUTPUT.resolve()}")
