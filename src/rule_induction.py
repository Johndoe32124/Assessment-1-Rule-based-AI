from dataclasses import dataclass
from itertools import combinations

import numpy as np
import pandas as pd

from rule_engine import Rule


@dataclass
class InducedRule:
    name: str
    conditions: dict[str, list]
    conclusion: str
    support: int
    confidence: float
    errors: int

    def to_rule(self):
        return Rule(self.name, dict(self.conditions), self.conclusion)


def build_literal_pool(frame):
    # Every possible "feature IN {some values}" test we are allowed to try.
    pool = []

    for feature in frame.columns:
        values = sorted(frame[feature].astype(str).unique())
        for size in range(1, len(values)):
            for chosen in combinations(values, size):
                pool.append((feature, list(chosen)))

    return pool


def literal_mask(frame, feature, values):
    return frame[feature].astype(str).isin(values).to_numpy()


def rule_gain(true_positive, false_positive):
    # Positive only when a rule is right more often than it is wrong.
    seen = true_positive + false_positive
    if seen == 0:
        return 0.0
    return (true_positive - false_positive) / seen


def score_candidate(mask, active, is_target):
    # How good is this test on the examples that are still uncovered?
    covered = mask & active
    coverage = int(covered.sum())

    if coverage == 0:
        return None

    true_positive = int((covered & is_target).sum())
    false_positive = coverage - true_positive

    return {
        "gain": rule_gain(true_positive, false_positive),
        "coverage": coverage,
        "true_positive": true_positive,
        "false_positive": false_positive,
    }


def grow_rule(frame, y, label, active, pool, max_literals):
    # Start with no conditions and keep adding the test that helps most.
    is_target = (y == label) & active
    base = np.ones(len(frame), dtype=bool)
    best = score_candidate(base, active, is_target)
    conditions = {}

    if best is None:
        return None

    used = set()

    for _ in range(max_literals):
        choice = None
        choice_conditions = None

        for feature, values in pool:
            if feature in used:
                continue

            mask = base & literal_mask(frame, feature, values)
            result = score_candidate(mask, active, is_target)

            if result is None:
                continue

            better = (
                choice is None
                or result["gain"] > choice["gain"]
                or (
                    result["gain"] == choice["gain"]
                    and result["coverage"] > choice["coverage"]
                )
            )

            if better:
                choice = result
                choice_conditions = (feature, list(values))

        # Nothing better left, so this rule is done.
        if choice is None or choice["gain"] <= best["gain"]:
            break

        feature, values = choice_conditions
        base = base & literal_mask(frame, feature, values)
        used.add(feature)
        best = choice
        conditions[feature] = list(values)

    return {"conclusion": label, "conditions": conditions, **best}


def rule_mask(frame, conditions):
    # Rows that satisfy every condition in a rule.
    mask = np.ones(len(frame), dtype=bool)

    for feature, values in conditions.items():
        mask = mask & literal_mask(frame, feature, values)

    return mask


def prune_rule(conditions, conclusion, frame, y):
    # Drop any condition that does not actually make the rule better.
    conditions = dict(conditions)

    changed = True
    while changed and len(conditions) > 1:
        changed = False

        for feature in list(conditions):
            trial = {
                key: value
                for key, value in conditions.items()
                if key != feature
            }

            if not trial:
                continue

            trial_mask = rule_mask(frame, trial)
            trial_coverage = int(trial_mask.sum())

            if trial_coverage == 0:
                continue

            trial_positive = int((trial_mask & (y == conclusion)).sum())
            old_mask = rule_mask(frame, conditions)
            old_coverage = int(old_mask.sum())
            old_positive = int((old_mask & (y == conclusion)).sum())

            trial_gain = rule_gain(
                trial_positive, trial_coverage - trial_positive
            )
            old_gain = rule_gain(
                old_positive, old_coverage - old_positive
            )

            if trial_gain >= old_gain:
                conditions = trial
                changed = True
                break

    return conditions


def induce_rules(frame, y, max_literals=4, min_support=10, min_gain=0.0):
    # Keep picking the best rule for whatever is still uncovered.
    frame = frame.astype(str)
    y = np.asarray(y).astype(str)
    pool = build_literal_pool(frame)

    class_counts = pd.Series(y).value_counts()
    class_order = list(class_counts.sort_values(ascending=True).index)

    active = np.ones(len(y), dtype=bool)
    selected = []
    seen = set()

    while active.any():
        best = None

        for label in class_order:
            found = grow_rule(
                frame, y, label, active, pool, max_literals
            )

            if (
                found is None
                or not found["conditions"]
                or found["coverage"] < min_support
                or found["gain"] < min_gain
            ):
                continue

            found["conditions"] = prune_rule(
                found["conditions"], label, frame, y
            )

            signature = (
                label,
                tuple(sorted(
                    (key, tuple(value))
                    for key, value in found["conditions"].items()
                )),
            )

            if signature in seen:
                continue

            if best is None or found["gain"] > best["gain"]:
                best = found
                best["signature"] = signature

        if best is None:
            break

        seen.add(best["signature"])
        selected.append(best)
        active = active & ~rule_mask(frame, best["conditions"])

    # Turn the winners into readable rule objects.
    rules = []
    for index, item in enumerate(selected, start=1):
        mask = rule_mask(frame, item["conditions"])
        coverage = int(mask.sum())
        correct = int((mask & (y == item["conclusion"])).sum())

        rules.append(InducedRule(
            name=f"IR{index:02d}",
            conditions=dict(item["conditions"]),
            conclusion=item["conclusion"],
            support=coverage,
            confidence=correct / coverage if coverage else 0.0,
            errors=coverage - correct,
        ))

    # Whatever is left over just gets the most common leftover class.
    if active.any():
        default_class = str(pd.Series(y[active]).value_counts().idxmax())
    else:
        default_class = str(class_counts.idxmax())

    return rules, default_class


def rules_to_text(rules, title="Induced rule base"):
    # Plain text listing, nice for the report appendix.
    lines = [title, "=" * len(title), ""]

    for rule in rules:
        tests = " AND ".join(
            f"{feature} IN {{{', '.join(values)}}}"
            for feature, values in rule.conditions.items()
        )
        lines.append(f"{rule.name}: IF {tests} THEN {rule.conclusion}")
        lines.append(
            f"    support={rule.support}  "
            f"confidence={rule.confidence:.3f}  "
            f"errors={rule.errors}"
        )

    return "\n".join(lines)
