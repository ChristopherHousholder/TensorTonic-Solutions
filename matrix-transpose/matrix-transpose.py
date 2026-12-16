import numpy as np

def matrix_transpose(A: list) -> np.ndarray:
    """
    Returns the transposed matrix as a NumPy array.
    """
    
    A = np.array(A)
    AT = np.zeros((A.shape[1], A.shape[0]))

    for _ in range(0,len(A)):
        for __ in range(0,len(A[_])):
            AT[__][_] = A[_][__]

    return AT
    pass
