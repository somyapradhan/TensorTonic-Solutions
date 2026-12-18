import numpy as np

def pad_sequences(seqs: list, pad_value: int = 0, max_len: int | None = None) -> np.ndarray:
    """
    Returns: np.ndarray of shape (N, L) where:
      N = len(seqs)
      L = max_len if provided else max(len(seq) for seq in seqs) or 0
    """
    # res = [[0 for _ in range(n)] for _ in range(m)]
    import numpy as np

def pad_sequences(seqs: list, pad_value: int = 0, max_len: int | None = None) -> np.ndarray:
    """
    Returns: np.ndarray of shape (N, L) where:
      N = len(seqs)
      L = max_len if provided else max(len(seq) for seq in seqs) or 0
    """
    # res = [[0 for _ in range(n)] for _ in range(m)]
    n = len(seqs)

    if n == 0:
        return np.empty((0, max_len or 0), dtype=int)

    lengths = np.array([len(s) for s in seqs])
    m = lengths.max() if max_len is None else max_len

    res = np.full((n, m), pad_value, dtype=int)

    rows = np.repeat(np.arange(n), np.minimum(lengths, m))
    cols = np.concatenate([np.arange(min(l, m)) for l in lengths])

    values = np.concatenate([np.asarray(s[:m], dtype=int) for s in seqs])

    res[rows, cols] = values

    return res