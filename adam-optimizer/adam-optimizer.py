import numpy as np

def adam_step(
    param: list,
    grad: list,
    m: list,
    v: list,
    t: int,
    lr: float = 1e-3,
    beta1: float = 0.9,
    beta2: float = 0.999,
    eps: float = 1e-8,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Returns (param[t], m[t], v[t]) as NumPy arrays.
    """

    param_new, m_new, v_new = np.zeros(len(param)), np.zeros(len(m)), np.zeros(len(m))
    
    for _ in range(0, len(m)):
        m_new[_] = beta1*m[_] + (1-beta1)*grad[_]
        v_new[_] = beta2*v[_] + (1-beta2)*grad[_]**2
        param_new[_] = param[_] - lr*(
            (m_new[_]/(1-beta1**t)) / ((v_new[_] / (1 - beta2**t))**(1/2) + eps))
    
    return(param_new, m_new, v_new)
    
    pass