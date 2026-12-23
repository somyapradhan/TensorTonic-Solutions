import math

def gaussian_kernel(size: int, sigma: float) -> list:
    """
    Returns a square two-dimensional list.
    """
    res = []
    ui = (size)//2
    uj = ui
    total = 0.0
    for i in range(0,size):
        i = i - ui
        r = []
        for j in range(0,size):
            j = j - uj
            dist = i**2 + j**2
            z = -1 * (dist/(2*sigma**2))
            result = math.exp(z)
            r.append(result)
            total += result
        res.append(r)
    return [[ weight/total for weight in row] for row in res]