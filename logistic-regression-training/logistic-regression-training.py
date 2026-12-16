import numpy as np

def _sigmoid(z: np.ndarray) -> np.ndarray:
    """
    Returns elementwise sigmoid values.
    """
    return np.where(z >= 0, 1/(1+np.exp(-z)), np.exp(z)/(1+np.exp(z)))

def train_logistic_regression(X: np.ndarray, y: np.ndarray, lr: float = 0.1, steps: int = 1000) -> tuple[np.ndarray, float]:
    """
    Returns the trained weights and bias as (w, b).
    """
    X = [[float(val) for val in row] for row in X]
    y = [float(label) for label in y]
    n = len(X)
    d = len(X[0])
    w = [0.0]*d
    b = 0.0
    for _ in range(steps):
        grad_w = [0.0]*d
        grad_b = 0.0
        for row, target in zip(X,y):
            z = b
            for j in range(d):
                z += row[j]*w[j]
            err = _sigmoid(z) - target
            for j in range(d):
                grad_w[j] += err*row[j]
            grad_b += err
        for j in range(d):
            w[j] -= lr*grad_w[j]/n
        b -= lr*grad_b/n
    return np.array(w), b
    
    