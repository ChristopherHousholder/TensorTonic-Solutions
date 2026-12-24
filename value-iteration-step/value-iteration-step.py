import numpy as np


def value_iteration_step(values, transitions, rewards, gamma):
    """
    Returns one updated floating-point value for every state.
    """
    T = np.asarray(transitions, dtype=np.float64)   # (S, A, S)
    R = np.asarray(rewards, dtype=np.float64)       # (S, A)
    V = np.asarray(values, dtype=np.float64)        # (S,)
    q = R + gamma * (T @ V)                         # (S, A)
    return q.max(axis=1).tolist()