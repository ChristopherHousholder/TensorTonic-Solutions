def value_iteration_step(values: list, transitions: list, rewards: list, gamma: float) -> list[float]:
    """
    Returns one updated floating-point value for every state.
    """
    new_values: list[float] = []
    for state_transitions, state_rewards in zip(transitions, rewards):
        best = float("-inf")
        for action_probs, action_reward in zip(state_transitions, state_rewards):
            expected = 0.0
            for next_state, prob in enumerate(action_probs):
                expected += prob * values[next_state]
            q_value = action_reward + gamma * expected
            if q_value > best:
                best = q_value
        new_values.append(float(best))
    return new_values