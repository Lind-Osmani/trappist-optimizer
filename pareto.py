def dominates(a, b):
    if len(a) != len(b):
        raise ValueError("Objective vectors must have the same length")

    if len(a) == 0:
        raise ValueError("Objective vectors must have at least one element")

    better_in_at_least_one = False

    for value_a, value_b in zip(a, b):
        if value_a > value_b:
            return False

        if value_a < value_b:
            better_in_at_least_one = True

    return better_in_at_least_one


