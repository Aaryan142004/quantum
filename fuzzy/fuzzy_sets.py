import numpy as np

def trapezoid(x, a, b, c, d):
    return np.maximum(0, np.minimum(np.minimum((x - a)/(b - a + 1e-6), 1),
                                    (d - x)/(d - c + 1e-6)))

def membership_energy(E):
    return {"Low": trapezoid(E, 0, 0, 0.2, 0.4),
            "Medium": trapezoid(E, 0.2, 0.5, 0.7, 0.9),
            "High": trapezoid(E, 0.7, 0.9, 1.0, 1.0)}

def membership_obs(d):
    return {"Unsafe": trapezoid(d, 0, 0, 2, 4),
            "Caution": trapezoid(d, 3, 5, 8, 12),
            "Safe": trapezoid(d, 10, 15, 100, 100)}
