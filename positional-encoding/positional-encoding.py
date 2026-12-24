import numpy as np

def positional_encoding(seq_len: int, d_model: int, base: float = 10000.0) -> np.ndarray:
    """
    Returns a NumPy array of shape (seq_len, d_model)
    containing sinusoidal positional encodings.
    """
    pe = np.zeros((seq_len, d_model))

    for pos in range(seq_len):
        for i in range(d_model):

            angle = pos / (base ** (2 * (i // 2) / d_model))

            if i % 2 == 0:
                pe[pos, i] = np.sin(angle)
            else:
                pe[pos, i] = np.cos(angle)

    return pe