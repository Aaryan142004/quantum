from envs.uav_env import UAV2DEnv
from stable_baselines3 import PPO
from utils.plotting import plot_trajectory
from rl.train_ppo import FQIRLWrapper 
import numpy as np, yaml

def evaluate_agent():
    with open("configs/default.yaml") as f:
        cfg = yaml.safe_load(f)

    base_env = UAV2DEnv(cfg["env"])
    env = FQIRLWrapper(base_env, cfg)     # <-- wrap for fuzzy rewards

    model = PPO.load(cfg["train"]["save_path"])
    obs, _ = env.reset()
    traj = [obs[:2]]
    total_reward = 0.0

    for _ in range(cfg["env"]["max_steps"]):
        action, _ = model.predict(obs, deterministic=True)
        obs, r, done, _, info = env.step(action)
        traj.append(obs[:2])
        total_reward += r
        if done: break

    print("Total Reward (fuzzy):", round(float(total_reward), 3))
    plot_trajectory(traj, env.env.obstacles, env.env.goal)  # note: env.env to access base env
