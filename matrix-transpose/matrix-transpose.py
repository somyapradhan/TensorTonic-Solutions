import numpy as np

def matrix_transpose(A: list) -> np.ndarray:
    """
    Returns the transposed matrix as a NumPy array.
    """
    n, m = len(A), len(A[0])
    res = np.empty((m, n)) 
    for i in range(n):
        for j in range(m):
            res[j][i] = A[i][j]
            
    return res
