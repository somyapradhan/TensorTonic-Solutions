def value_iteration_step(values: list, transitions: list, rewards: list, gamma: float) -> list[float]:
    """
    Returns one updated floating-point value for every state.
    """
    values_new = [0.0] * len(values)

    total_states = len(values)
    total_actions = len(rewards[0])

    for i in range(total_states):
        mx = float('-inf')

        for a in range(total_actions):
            reward = rewards[i][a]
            expected_value = 0.0

            for j in range(total_states):
                expected_value += transitions[i][a][j] * values[j]

            q_value = reward + gamma * expected_value
            mx = max(mx, q_value)

        values_new[i] = mx

    return values_new