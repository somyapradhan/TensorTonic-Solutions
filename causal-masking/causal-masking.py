import numpy as np

def apply_causal_mask(scores: np.ndarray, mask_value: float = -1e9) -> np.ndarray:
    """
    Returns a causally masked NumPy array matching the shape of scores.
    """
    causal_mask = np.copy(scores)
    n = scores.shape[-1]
    mask = np.triu(np.ones((n,n),dtype=bool),k=1)
    causal_mask[...,mask] = mask_value
    return causal_mask