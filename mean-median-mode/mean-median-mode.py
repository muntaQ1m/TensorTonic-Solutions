from collections import Counter
import numpy as np

def mean_median_mode(x: list) -> dict:
    mean_val = np.mean(x)
    median_val = np.median(x)
    
    # Calculate mode using Counter
    counts = Counter(x)
    max_freq = max(counts.values())
    
    # Find the smallest key with the highest frequency
    mode_val = min(k for k, v in counts.items() if v == max_freq)
    
    return {
        'mean': mean_val,
        'median': median_val,
        'mode': mode_val
    }