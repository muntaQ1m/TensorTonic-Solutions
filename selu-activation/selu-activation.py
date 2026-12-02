import math

def selu(x: list) -> list:
    """
    Returns SELU values. Rounding to four decimal places is optional.
    """
    # Write code here
    x = np.asarray (x, dtype=float)
    Lambda = 1.0507009873554804934193349852946
    alpha = 1.6732632423543772848170429916717
    return np.where (x>0, Lambda*x, Lambda*alpha*(np.exp(x)-1))