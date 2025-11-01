import numpy as np

def build_qubo(pred_states, H, options):
    n_opts = 3
    n_bits = 2 * n_opts * H
    Q = np.zeros((n_bits, n_bits))
    c = np.zeros(n_bits)

    idx = lambda step, group, k: step*2*n_opts + group*n_opts + k
    A = options.get("A_onehot", 4.0)
    w_prog = options.get("w_prog", -1.0)
    w_smooth = options.get("w_smooth", 0.3)
    w_energy = options.get("w_energy", 0.2)
    w_safe = options.get("w_safe", 3.0)

    for t in range(H):
        for g in (0,1):
            for i in range(n_opts):
                k_i = idx(t,g,i)
                c[k_i] += A
                for j in range(n_opts):
                    k_j = idx(t,g,j)
                    Q[k_i,k_j] += 2*A
        for i in range(n_opts):
            c[idx(t,0,i)] += w_prog * (t+1)/H
        if t>0:
            for i in range(n_opts):
                for j in range(n_opts):
                    Q[idx(t-1,1,i), idx(t,1,j)] += w_smooth
        c[idx(t,0,2)] += w_energy
        c[idx(t,0,1)] += w_energy*0.3
        d_obs = pred_states[t][6]
        if d_obs < options["safe_radius"]*2:
            for g in (0,1):
                for i in range(n_opts):
                    c[idx(t,g,i)] += w_safe * (2 - d_obs/options["safe_radius"])
    return Q, c
