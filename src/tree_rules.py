
# extract_leaf_rules and rules_to_text were bug fixed and error checked with AI

from dataclasses import dataclass

import numpy as np

from rule_engine import Rule, RuleEngine


@dataclass
class Path:
    included: dict
    excluded: dict


def column_map(encoder):
    # One-hot columns point back to the feature and category they test.
    pairs = []

    for feature, categories in zip(
        encoder.feature_names_in_, encoder.categories_
    ):
        for category in categories:
            pairs.append((str(feature), str(category)))

    return pairs


def allowed_values(feature, categories, path):
    # Work out which values of a feature are still allowed on this path.
    included = path.included.get(feature, set())
    if included:
        return sorted(included)

    excluded = path.excluded.get(feature, set())
    return sorted(set(categories) - excluded)


def extract_leaf_rules(model, encoder):
    # Walk the tree and make one rule for every leaf.
    tree = model.tree_
    columns = column_map(encoder)
    categories = {
        str(feature): [str(value) for value in values]
        for feature, values in zip(
            encoder.feature_names_in_, encoder.categories_
        )
    }

    rules = []

    def walk(node, path):
        left = tree.children_left[node]
        right = tree.children_right[node]

        # Same left and right child means we are at a leaf.
        if left == right:
            label = model.classes_[int(np.argmax(tree.value[node]))]
            conditions = {
                feature: allowed_values(
                    feature, categories[feature], path
                )
                for feature in set(path.included) | set(path.excluded)
            }
            rules.append(
                Rule(
                    name=f"T{len(rules) + 1:02d}",
                    conditions=conditions,
                    conclusion=str(label),
                )
            )
            return

        feature, category = columns[tree.feature[node]]

        # Left side means "not this category".
        left_excluded = dict(path.excluded)
        left_excluded[feature] = (
            left_excluded.get(feature, set()) | {category}
        )
        walk(left, Path(dict(path.included), left_excluded))

        # Right side means "yes, this category".
        right_included = dict(path.included)
        right_included[feature] = (
            right_included.get(feature, set()) | {category}
        )
        walk(right, Path(right_included, dict(path.excluded)))

    walk(0, Path({}, {}))

    default = str(model.classes_[int(np.argmax(tree.value[0]))])
    return rules, default


def rules_to_text(rules, default=None, title="Tree-derived rule base"):
    # Nice plain text version of the rules.
    lines = [title, "=" * len(title), ""]

    for rule in rules:
        lines.append(RuleEngine.describe(rule))

    if default is not None:
        lines.extend(["", f"ELSE {default}"])

    return "\n".join(lines) + "\n"
