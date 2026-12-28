def canonical_preference_pairs(records: list) -> dict:
    """
    Returns a dict with pairs: a list of prompt_id, winner_id, loser_id dictionaries.
    """
    pairs = []
    
    for _ in records:
        prompt_id = _["prompt_id"]
        candidates = _["candidates"]
        
        sorted_candidates = sorted(candidates, key=lambda c: c["rank"])
        
        for i in range(len(sorted_candidates)):
            for j in range(i + 1, len(sorted_candidates)):
                winner = sorted_candidates[i]
                loser = sorted_candidates[j]
                pairs.append({"prompt_id": prompt_id, "winner_id": winner["id"], "loser_id": loser["id"]})
    
    return {"pairs": pairs}