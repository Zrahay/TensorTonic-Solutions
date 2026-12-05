import numpy as np

def hinge_loss(y_true: list, y_score: list, margin: float = 1.0, reduction: str = "mean") -> float:
    """
    Returns the loss as a float.
    """
    # Write code here

    y_true = np.asarray(y_true, dtype=float)
    y_score = np.asarray(y_score, dtype=float)

    result = np.maximum(0, margin - (y_score * y_true))

    if reduction == "mean":
        result = result.mean()
        return float(result)
    elif reduction == "sum":
        result = result.sum()
        return float(result)

    return float(result)