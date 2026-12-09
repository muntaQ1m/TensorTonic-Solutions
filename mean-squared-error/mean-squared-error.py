import numpy as np

def mean_squared_error(y_pred: list, y_true: list) -> float:
    y_pred_arr = np.asarray(y_pred, dtype=float)
    y_true_arr = np.asarray(y_true, dtype=float)
    
    mse = np.mean((y_pred_arr - y_true_arr) ** 2)
    
    return float(mse)