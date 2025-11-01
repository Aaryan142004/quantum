import numpy as np

def simulated_annealing(Q, c, steps=2000, T0=2.0, Tf=0.01, seed=0):
    rng = np.random.default_rng(seed)
    n = Q.shape[0]
    x = rng.integers(0,2,size=n).astype(np.int8)
    def energy(x): return float(x @ Q @ x + c @ x)
    E = energy(x)
    for k in range(steps):
        i = rng.integers(0,n)
        x[i] ^= 1
        En = energy(x)
        T = T0*(Tf/T0)**(k/max(1,steps-1))
        if En < E or rng.random() < np.exp((E-En)/max(T,1e-6)):
            E = En
        else:
            x[i] ^= 1
    return x, E
