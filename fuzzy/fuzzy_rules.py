def apply_rules(f_energy, f_obs):
    """
    Simple fuzzy rule base returning reward weight (-1..1)
    """
    if f_obs["Unsafe"] > 0.5:
        return -1.0
    if f_energy["Low"] > 0.5 and f_obs["Caution"] > 0.3:
        return -0.5
    if f_obs["Safe"] > 0.5 and f_energy["Medium"] > 0.3:
        return 0.5
    if f_energy["High"] > 0.5 and f_obs["Safe"] > 0.3:
        return 1.0
    return 0.0
