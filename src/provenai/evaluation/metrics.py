"""Simple evaluation metrics."""


def accuracy(exact_matches: int, total: int) -> float:
    """Compute exact-match accuracy safely."""
    if total == 0:
        return 0.0
    return exact_matches / total
