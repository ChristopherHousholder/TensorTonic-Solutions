import numpy as np

def sigmoid(x: list | float) -> np.ndarray | float:
    """
    Returns the sigmoid value for a scalar or each element of a list.
    """
    
    return [sigmoid(_) if isinstance(_, list) else (1/(1+np.exp(-_))) for _ in x] if isinstance(x, list) else (1/(1+np.exp(-x)))
    pass