from collections import defaultdict


def target_encoding(categories: list, targets: list) -> list:
    """Encode categorical features by replacing each category with the mean
    of the target variable for that category.

    Args:
        categories: list of categorical values (e.g. ['a', 'b', 'a', ...])
        targets:    list of numerical target values (same length as categories)

    Returns:
        list of floats — each element is the mean target for the
        corresponding category.
    """
    if len(categories) != len(targets):
        raise ValueError(
            f"categories ({len(categories)}) and targets ({len(targets)}) "
            "must have the same length"
        )

    # Accumulate sum and count per category in a single pass
    sums: dict = defaultdict(float)
    counts: dict = defaultdict(int)

    for cat, target in zip(categories, targets):
        sums[cat] += target
        counts[cat] += 1

    # Compute the mean for each category
    means = {cat: sums[cat] / counts[cat] for cat in sums}

    # Map each original category to its mean
    return [means[cat] for cat in categories]