import numpy as np

def pad_sequences(seqs: list, pad_value: int = 0, max_len: int | None = None) -> np.ndarray:
    """
    Returns: np.ndarray of shape (N, L) where:
      N = len(seqs)
      L = max_len if provided else max(len(seq) for seq in seqs) or 0
    """
    # res = [[0 for _ in range(n)] for _ in range(m)]
    n = len(seqs)
    m = 0
    for l in seqs:
        m = max(m,len(l))
    m = max_len if max_len is not None else m
    res = np.full((n, m), pad_value, dtype=int)
    for i in range(n):
        for j in range(min(len(seqs[i]),m)):
            res[i][j] = seqs[i][j]
    return res