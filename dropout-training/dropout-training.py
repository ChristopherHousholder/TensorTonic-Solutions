import numpy as np

def dropout(
    x: list,
    p: float = 0.5,
    rng: np.random.Generator = None,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Returns (output, dropout_pattern) as NumPy arrays matching the shape of x.
    """
    
    x = np.array(x)
    rng = (rng.random(x.shape)) if rng != None else (np.random.random(x.shape))
    rng = np.where(rng >= p, 1/(1-p), 0)
    output = x*rng

    return (output,rng)



    
    pass