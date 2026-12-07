from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
)


@dataclass
class Rule:
    name: str
    conditions: dict[str, Any]
    conclusion: str


class RuleEngine:
    # This pretty much just walks down the rule list and uses the first rule
    # that fits. If nothing fits we return the default class.

    def __init__(self, rules, default="unclassified"):
        self.rules = rules
        self.default = default

    @staticmethod
    def matches(expected, actual):
        # A list here just means "any of these values is fine".
        if isinstance(expected, (list, tuple, set, frozenset)):
            return actual in expected
        return actual == expected

    @staticmethod
    def describe(rule):
        # Turns a rule into the "IF this AND that THEN class" text.
        tests = []
        for feature, expected in rule.conditions.items():
            if isinstance(expected, (list, tuple, set, frozenset)):
                values = ", ".join(sorted(expected))
                tests.append(f"{feature} IN {{{values}}}")
            else:
                tests.append(f"{feature} = {expected}")
        return f"IF {' AND '.join(tests)} THEN {rule.conclusion}"

    def predict(self, dataframe):
        predictions = []
        explanations = []

        for _, row in dataframe.iterrows():
            record = row.to_dict()
            hit = None

            for rule in self.rules:
                fits = all(
                    self.matches(expected, record.get(feature))
                    for feature, expected in rule.conditions.items()
                )
                if fits:
                    hit = rule
                    break

            if hit is None:
                predictions.append(self.default)
                explanations.append("No rule fired")
            else:
                predictions.append(hit.conclusion)
                explanations.append(self.describe(hit))

        return predictions, explanations

    def complexity(self):
        # Just the number of rules and their average size.
        if not self.rules:
            return 0, 0.0

        sizes = [len(rule.conditions) for rule in self.rules]
        return len(self.rules), sum(sizes) / len(sizes)


def evaluate_predictions(y_true, y_pred, labels=None):
    # This just gives every system the same four scores.
    y_true = np.asarray(y_true).astype(str)
    y_pred = np.asarray(y_pred).astype(str)

    if labels is None:
        labels = sorted(set(y_true) | set(y_pred))

    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(
            y_true, y_pred, average="macro", zero_division=0
        ),
        "weighted_f1": f1_score(
            y_true, y_pred, average="weighted", zero_division=0
        ),
        "labels": labels,
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels),
    }


def per_class_report(y_true, y_pred, labels=None):
    # One row per class with precision, recall, F1 and support.
    y_true = np.asarray(y_true).astype(str)
    y_pred = np.asarray(y_pred).astype(str)

    if labels is None:
        labels = sorted(set(y_true) | set(y_pred))

    rows = []

    for label in labels:
        actual = y_true == label
        predicted = y_pred == label

        true_positive = int((actual & predicted).sum())
        false_positive = int((~actual & predicted).sum())
        false_negative = int((actual & ~predicted).sum())

        precision = (
            true_positive / (true_positive + false_positive)
            if true_positive + false_positive else 0.0
        )
        recall = (
            true_positive / (true_positive + false_negative)
            if true_positive + false_negative else 0.0
        )
        f1 = (
            2 * precision * recall / (precision + recall)
            if precision + recall else 0.0
        )

        rows.append({
            "class": label,
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "support": int(actual.sum()),
        })

    return pd.DataFrame(rows)
