import math
import numpy as np

def gaussian_kernel(size: int, sigma: float) -> list:
    """
    Returns a square two-dimensional list.
    """
    center = (size - 1) / 2
    
    output = np.fromfunction(lambda x, y: np.exp(-(((x - center)**2 + (y - center)**2) / (2 * sigma**2))), (size, size))
    
    output /= np.sum(output)

    return output
    
    pass