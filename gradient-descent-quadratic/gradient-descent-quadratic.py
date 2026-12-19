def gradient_descent_quadratic(a: float, b: float, c: float, x0: float, lr: float, steps: int) -> float:
    """
    Returns the final scalar x after the requested iterations.
    """
    x_old = x0
    for _ in range(steps):
        grad_w = 2*a*x_old + b
        x_new = x_old - lr*grad_w
        x_old = x_new

    return x_old