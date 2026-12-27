from collections import Counter
from itertools import pairwise

def train_bpe(corpus: list[str], vocab_size: int) -> dict:
    """
    Returns a dictionary of learned vocab entries and ordered merges.
    """
    if vocab_size <= 256 or not corpus:
        return {"vocab": [], "merges": []}

    id_to_bytes: dict[int, bytes] = {i: bytes([i]) for i in range(256)}
    
    sequences: list[list[int]] = [list(s.encode("utf-8")) for s in corpus]
    
    vocab: list[list] = []
    merges: list[list[int]] = []
    
    num_merges = vocab_size - 256
    next_id = 256

    for _ in range(num_merges):
        pair_counts = Counter()
        for seq in sequences:
            if len(seq) >= 2:
                pair_counts.update(pairwise(seq))
                
        if not pair_counts:
            break
            
        best_pair = max(pair_counts, key=lambda p: (pair_counts[p], id_to_bytes[p[0]], id_to_bytes[p[1]]))
        
        p0, p1 = best_pair
        merged_bytes = id_to_bytes[p0] + id_to_bytes[p1]
        id_to_bytes[next_id] = merged_bytes

        vocab.append([next_id, list(merged_bytes)])
        merges.append([p0, p1, next_id])
        
        new_sequences = []
        for _ in sequences:
            new_seq = []
            __ = 0
            n = len(_)
            while __ < n:
                if __ < n - 1 and _[__] == p0 and _[__ + 1] == p1:
                    new_seq.append(next_id)
                    __ += 2
                else:
                    new_seq.append(_[__])
                    __ += 1
            new_sequences.append(new_seq)
            
        sequences = new_sequences
        next_id += 1

    return {"vocab": vocab, "merges": merges}
