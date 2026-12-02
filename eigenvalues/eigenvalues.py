import numpy as np

def calculate_eigenvalues(matrix: list) -> np.ndarray:
    matrix = np.array (matrix, dtype=float)
    eigenvalues = np.linalg.eigvals(matrix)
    return np.sort (eigenvalues)
    