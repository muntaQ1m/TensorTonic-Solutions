import numpy as np

def matrix_normalization(matrix: list, axis=None, norm_type: str = "l2") -> np.ndarray:
    """
    Returns a NumPy array with the same shape as matrix.
    """
    arr = np.asarray(matrix, dtype=float)
    if norm_type == "l1":
        norm = np.sum(np.abs(arr), axis=axis, keepdims=True)
    elif norm_type == "l2":
        norm = np.sqrt(np.sum(np.square(arr), axis=axis, keepdims=True))
    elif norm_type == "max":
        norm = np.max(np.abs(arr), axis=axis, keepdims=True)
    else:
        raise ValueError("norm_type must be 'l1', 'l2', or 'max'")

        # Avoid division by zero
    norm = np.where(norm == 0, 1, norm)

    return arr / norm