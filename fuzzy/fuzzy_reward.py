import numpy as np
from fuzzy.fuzzy_sets import membership_energy, membership_obs
from fuzzy.fuzzy_rules import apply_rules

def compute_features(prev_state, state, goal, prev_psi):
    x,y,_,_,psi,E,d_obs,_,_ = state
    dist_to_goal = np.linalg.norm(state[:2] - goal)
    dpsi = abs(psi - prev_psi)
    progress = np.linalg.norm(prev_state[:2]-goal) - dist_to_goal
    return dict(dist=dist_to_goal, energy=E, obs=d_obs, progress=progress, smooth=dpsi)

def fuzzy_reward(feat, params):
    fE = membership_energy(feat["energy"])
    fO = membership_obs(feat["obs"])
    base = apply_rules(fE, fO)
    smooth_penalty  = -0.1 * np.clip(feat["smooth"]/0.2, 0, 1)     # was -0.2
    progress_bonus  =  0.6 * np.tanh(2.0 * feat["progress"])       # was 0.3
    return float(np.clip(base + smooth_penalty + progress_bonus, -1, 1))
