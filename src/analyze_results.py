import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeClassifier

from config import RESULTS
from data import load_car_data
from rule_engine import RuleEngine, per_class_report
from rule_induction import induce_rules

SEED = 42
LABELS = ["acc", "good", "unacc", "vgood"]


def score(y_true, y_pred):
    # Same four scores used everywhere else.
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


# 1. Pick up the predictions and tables the first two scripts saved.
predictions = pd.read_csv(
    RESULTS / "test_predictions.csv", index_col=0
)
metrics = pd.read_csv(RESULTS / "metrics.csv")
manual = pd.read_csv(
    RESULTS / "manual_predictions.csv", index_col=0
)

actual = predictions["actual"].astype(str)

model_columns = [
    column for column in predictions.columns if column != "actual"
]
manual_columns = [
    column for column in manual.columns
    if not column.endswith("_explanation") and column != "actual"
]

# 2. Build one big comparison table.
summary = []

for column in model_columns:
    summary.append({
        "system": column,
        **score(actual, predictions[column].astype(str)),
    })

for column in manual_columns:
    summary.append({
        "system": column,
        **score(actual, manual[column].astype(str)),
    })

summary_df = pd.DataFrame(summary)

# Rule counts and sizes come from the saved metrics.
complexity = metrics[
    ["system", "rule_count", "avg_conditions_per_rule"]
]

manual_complexity = pd.read_csv(
    RESULTS / "manual_variations.csv"
)[
    ["system", "rule_count", "avg_conditions_per_rule", "coverage"]
]

complexity = pd.concat(
    [complexity, manual_complexity], ignore_index=True
)
summary_df = summary_df.merge(complexity, on="system", how="left")
summary_df.to_csv(RESULTS / "full_analysis.csv", index=False)

print("=" * 78)
print("COMBINED COMPARISON OF EVERY RULE-BASED SYSTEM")
print("=" * 78)
print(summary_df.round(4).to_string(index=False))

# 3. Same results, but split out by class.
class_rows = []

for column in model_columns + manual_columns:
    source = predictions if column in model_columns else manual
    report = per_class_report(
        actual, source[column].astype(str), labels=LABELS
    )
    report.insert(0, "system", column)
    class_rows.append(report)

per_class_df = pd.concat(class_rows, ignore_index=True)
per_class_df.to_csv(RESULTS / "per_class_metrics.csv", index=False)

print("\n" + "=" * 78)
print("PER CLASS F1 SCORE")
print("=" * 78)
print(
    per_class_df.pivot(
        index="system", columns="class", values="f1"
    ).round(3).to_string()
)

# 4. Check the results are stable with 5-fold cross-validation.
#    This only touches the training rows, so the test set stays clean.
X, y = load_car_data()
y = y.astype(str)

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=SEED,
    stratify=y,
)

folds = StratifiedKFold(
    n_splits=5, shuffle=True, random_state=SEED
)

cv_rows = []

for fold_index, (train_index, valid_index) in enumerate(
    folds.split(X_train, y_train), start=1
):
    fold_train = X_train.iloc[train_index]
    fold_valid = X_train.iloc[valid_index]
    fold_y_train = y_train.iloc[train_index]
    fold_y_valid = y_train.iloc[valid_index]

    fold_encoder = OneHotEncoder(handle_unknown="ignore")
    fold_train_enc = fold_encoder.fit_transform(fold_train)
    fold_valid_enc = fold_encoder.transform(fold_valid)

    for depth in [2, 4, 6]:
        model = DecisionTreeClassifier(
            max_depth=depth, random_state=SEED
        )
        model.fit(fold_train_enc, fold_y_train)
        predicted = model.predict(fold_valid_enc)

        cv_rows.append({
            "fold": fold_index,
            "system": f"depth_{depth}",
            "rederived_in_fold": True,
            **score(fold_y_valid, predicted),
        })

    fold_rules, fold_default = induce_rules(
        fold_train,
        fold_y_train,
        max_literals=4,
        min_support=10,
        min_gain=0.0,
    )
    fold_engine = RuleEngine(
        [rule.to_rule() for rule in fold_rules],
        default=fold_default,
    )
    fold_predictions, _ = fold_engine.predict(fold_valid)

    cv_rows.append({
        "fold": fold_index,
        "system": "induced_rules",
        "rederived_in_fold": True,
        **score(fold_y_valid, fold_predictions),
    })

cv_df = pd.DataFrame(cv_rows)
cv_df.to_csv(RESULTS / "cross_validation.csv", index=False)

cv_summary = cv_df.groupby("system").agg(
    accuracy_mean=("accuracy", "mean"),
    accuracy_std=("accuracy", "std"),
    balanced_accuracy_mean=("balanced_accuracy", "mean"),
    balanced_accuracy_std=("balanced_accuracy", "std"),
    macro_f1_mean=("macro_f1", "mean"),
    macro_f1_std=("macro_f1", "std"),
    weighted_f1_mean=("weighted_f1", "mean"),
    weighted_f1_std=("weighted_f1", "std"),
).reset_index()

cv_summary.to_csv(
    RESULTS / "cross_validation_summary.csv", index=False
)

print("\n" + "=" * 78)
print("STRATIFIED 5 FOLD CROSS-VALIDATION INSIDE THE TRAINING PARTITION")
print("=" * 78)
print(cv_summary.round(4).to_string(index=False))

# 5. Draw the figures used in the report.
order = [
    "manual_v1",
    "manual_v2",
    "manual_v3",
    "depth_2",
    "depth_4",
    "depth_6",
    "induced_rules",
]
order = [name for name in order if name in set(summary_df["system"])]

plot_df = summary_df.set_index("system").loc[order].reset_index()

metric_columns = [
    "accuracy",
    "balanced_accuracy",
    "macro_f1",
    "weighted_f1",
]

fig, axes = plt.subplots(1, 4, figsize=(20, 5))

for axis, metric in zip(axes, metric_columns):
    sns.barplot(
        data=plot_df,
        x="system",
        y=metric,
        order=order,
        ax=axis,
        color="#3b7dd8",
    )
    axis.set_title(metric.replace("_", " ").upper())
    axis.set_xlabel("")
    axis.set_ylabel("")
    axis.set_ylim(0, 1)
    axis.tick_params(axis="x", rotation=30)

fig.suptitle(
    "Held-out test performance of every rule-based system",
    y=1.02,
)
fig.tight_layout()
fig.savefig(
    RESULTS / "performance_by_system.png",
    dpi=160,
    bbox_inches="tight",
)
plt.close(fig)

# Fewer rules is nicer, as long as the score stays high.
fig, axis = plt.subplots(figsize=(8, 6))
sns.scatterplot(
    data=plot_df,
    x="rule_count",
    y="macro_f1",
    hue="system",
    s=140,
    ax=axis,
)
for _, row in plot_df.iterrows():
    axis.annotate(
        row["system"],
        (row["rule_count"], row["macro_f1"]),
        textcoords="offset points",
        xytext=(8, 6),
        fontsize=8,
    )
axis.set_xlabel("Number of rules in the rule base")
axis.set_ylabel("Macro-F1 on the held-out test set")
axis.set_title("Rule base size against class balanced performance")
fig.tight_layout()
fig.savefig(RESULTS / "complexity_vs_macro_f1.png", dpi=160)
plt.close(fig)

# Cross-validation bars with error bars.
fig, axes = plt.subplots(1, 2, figsize=(13, 5))

for axis, metric, label in [
    (axes[0], "accuracy_mean", "Accuracy"),
    (axes[1], "macro_f1_mean", "Macro-F1"),
]:
    error = cv_summary[metric.replace("_mean", "_std")].to_numpy()
    axis.bar(
        cv_summary["system"],
        cv_summary[metric],
        yerr=error,
        capsize=5,
        color="#3b7dd8",
    )
    axis.set_title(f"{label} (5-fold cross-validation)")
    axis.set_ylabel(label)
    axis.tick_params(axis="x", rotation=30)

fig.tight_layout()
fig.savefig(
    RESULTS / "cross_validation_bars.png",
    dpi=160,
    bbox_inches="tight",
)
plt.close(fig)

# Heatmap of per-class F1, which makes weak classes obvious.
heatmap = per_class_df.pivot(
    index="system", columns="class", values="f1"
).loc[order]

fig, axis = plt.subplots(figsize=(8, 5))
sns.heatmap(
    heatmap,
    annot=True,
    fmt=".2f",
    cmap="YlGnBu",
    vmin=0,
    vmax=1,
    ax=axis,
)
axis.set_title("F1 score for each class by system")
fig.tight_layout()
fig.savefig(
    RESULTS / "per_class_f1_heatmap.png",
    dpi=160,
    bbox_inches="tight",
)
plt.close(fig)

print(f"\nFiles saved in: {RESULTS.resolve()}")
