import numpy as np

def rmsprop_step(
    w: list,
    g: list,
    s: list,
    lr: float = 0.001,
    beta: float = 0.9,
    eps: float = 1e-8,
) -> tuple[list, list]:
    """
    Returns (new_w, new_s) with the same shapes as the inputs.
    """

    s, w, g = np.array(s), np.array(w), np.array(g)
    w_new, s_new = np.zeros(len(w)), np.zeros(len(s))

    s_new = beta * s + (1 - beta) * (g ** 2)
    w_new = w - (lr/(s_new + eps)**(1/2))*g

    return(w_new, s_new)
    
    pass