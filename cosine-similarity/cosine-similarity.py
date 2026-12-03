import numpy as np

def cosine_similarity(a: list, b: list) -> float:
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)

    if np.linalg.norm(a) ==0:
        return 0
    elif np.linalg.norm (b) ==0:
        return 0
    else:
        result = np.dot (a,b)/ (np.linalg.norm(a)* np.linalg.norm(b))
    return result