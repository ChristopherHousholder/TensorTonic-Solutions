from operator import mul


def value_iteration_step(values: list, transitions: list, rewards: list, gamma: float) -> list[float]:
    """
    Returns one updated floating-point value for every state.
    """
    return [
        float(max(r + gamma * sum(map(mul, probs, values))
                  for probs, r in zip(state_transitions, state_rewards)))
        for state_transitions, state_rewards in zip(transitions, rewards)
    ]