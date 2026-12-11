import numpy as np

def batch_norm_forward(x: list, gamma: list, beta: list, eps: float = 1e-5) -> np.ndarray:
    x = np.asarray(x)
    gamma = np.asarray(gamma)
    beta = np.asarray(beta)
    
    if x.ndim == 2:
        # Reduce over batch axis (axis 0), keepdims for broadcasting
        mean = np.mean(x, axis=0, keepdims=True)
        var = np.var(x, axis=0, keepdims=True)
        x_hat = (x - mean) / np.sqrt(var + eps)
        # gamma/beta have shape (D,), broadcast over (N, D)
        out = gamma * x_hat + beta
    elif x.ndim == 4:
        # Reduce over batch and spatial axes (0, 2, 3)
        mean = np.mean(x, axis=(0, 2, 3), keepdims=True)
        var = np.var(x, axis=(0, 2, 3), keepdims=True)
        x_hat = (x - mean) / np.sqrt(var + eps)
        # Reshape gamma/beta to (1, C, 1, 1) for broadcasting over (N, C, H, W)
        gamma = gamma.reshape(1, -1, 1, 1)
        beta = beta.reshape(1, -1, 1, 1)
        out = gamma * x_hat + beta
    else:
        raise ValueError(f"Unsupported input dimension: {x.ndim}. Expected 2 or 4.")
    
    return out