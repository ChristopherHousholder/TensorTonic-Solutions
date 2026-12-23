def precision_recall_at_k(recommended: list, relevant: list, k: int) -> list[float]:
    """
    Returns [precision, recall] as a list of two floats.
    """
    if k <= 0:
        return [0.0, 0.0]

    relevant = set(relevant)
    hits = len(set(recommended[:k]) & relevant)

    precision = hits / k
    recall = hits / len(relevant) if relevant else 0.0

    return [precision, recall]
    pass