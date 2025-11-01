import gymnasium as gym
from stable_baselines3 import PPO
from envs.uav_env import UAV2DEnv
from fuzzy.fuzzy_reward import compute_features, fuzzy_reward
import numpy as np
import yaml, os

class FQIRLWrapper(gym.Wrapper):
    def __init__(self, env, params):
        super().__init__(env)
        self.params = params
        self.prev_state = None
        self.prev_psi = 0.0

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self.prev_state = obs.copy()
        self.prev_psi = obs[4]
        return obs, info

    def step(self, action):
        obs, _, terminated, truncated, info = self.env.step(action)
        feat = compute_features(self.prev_state, obs, self.env.goal, self.prev_psi)
        reward = fuzzy_reward(feat, {"r_safe": self.env.r_safe})
        self.prev_state = obs.copy()
        self.prev_psi = obs[4]
        return obs, reward, terminated, truncated, info

def train_agent():
    with open("configs/default.yaml") as f:
        cfg = yaml.safe_load(f)
    env = FQIRLWrapper(UAV2DEnv(cfg["env"]), cfg)
    model = PPO("MlpPolicy", env,
                learning_rate=cfg["train"]["lr"],
                gamma=cfg["train"]["gamma"],
                n_steps=cfg["train"]["n_steps"],
                batch_size=cfg["train"]["batch_size"],
                verbose=1)
    os.makedirs(os.path.dirname(cfg["train"]["save_path"]), exist_ok=True)
    model.learn(total_timesteps=cfg["train"]["timesteps"])
    model.save(cfg["train"]["save_path"])
    print("✅ Model saved at:", cfg["train"]["save_path"])
