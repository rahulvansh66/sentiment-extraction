"""Evaluation metrics."""


def jaccard(a, b):
    """Word-level Jaccard, the competition metric."""
    a, b = set(str(a).lower().split()), set(str(b).lower().split())
    if not a and not b:
        return 1.0
    return len(a & b) / len(a | b)
