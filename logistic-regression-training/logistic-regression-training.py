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

    n = len(X)
    
    z = np.zeros(len(X))
    w, b = np.zeros(len(X[0])), 0

    for __ in range(0,steps):
        for _ in range(0,n):
            z[_] = X[_] @ w + b

        z = _sigmoid(z)
        
        err = z - y
        
        delw = (1/n)*(X.T)@(err)
        delb = (1/n)*err.sum()
        
        w = w - lr*delw
        b = b - lr*delb
    return (w,b)
    
    pass