import numpy as np

def pad_sequences(seqs: list, pad_value: int = 0, max_len: int | None = None) -> np.ndarray:
    """
    Returns: np.ndarray of shape (N, L) where:
      N = len(seqs)
      L = max_len if provided else max(len(seq) for seq in seqs) or 0
    """

    lens = [len(_) for _ in seqs] + [0]
    
    if not max_len:
        max_len = max(lens)

    for _ in seqs:
        while len(_) < max_len:
            _.append(pad_value)

        while len(_) > max_len:
            _.pop(-1)
            
    print(seqs)

    seqs = np.array(seqs, dtype=int)
    if seqs.shape == (0,):
        seqs = seqs.reshape(0,0)

    return seqs
    
    pass