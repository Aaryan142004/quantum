import gymnasium as gym
import numpy as np

class UAV2DEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, cfg):
        super().__init__()
        self.dt = cfg["dt"]
        self.kT = cfg["kT"]; self.kD = cfg["kD"]; self.cT = cfg["cT"]
        self.bounds = np.array(cfg["bounds"])
        self.goal = np.array(cfg["goal"])
        self.r_goal = cfg["r_goal"]; self.r_safe = cfg["r_safe"]
        self.max_steps = cfg["max_steps"]
        self.obstacles = self._gen_obstacles(cfg["n_obs"], cfg["obs_r"])

        high = np.array([*self.bounds[1], 30, 30, np.pi, 1, 1e3, 10, 10], dtype=np.float32)
        self.observation_space = gym.spaces.Box(-high, high, dtype=np.float32)
        self.action_space = gym.spaces.Box(low=np.array([0.0,-0.2]),
                                           high=np.array([1.0, 0.2]),
                                           dtype=np.float32)
        self.reset(seed=cfg.get("seed", 0))

    def _gen_obstacles(self, n, r):
        centers = []
        for _ in range(n):
            c = np.random.uniform(self.bounds[0]+r, self.bounds[1]-r)
            centers.append((c, r))
        return centers

    def _nearest_obstacle(self, x):
        d = min(np.linalg.norm(x - c) - r for (c, r) in self.obstacles)
        return max(d, 0.0)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.steps = 0
        self.state = np.array([*np.random.uniform([5,5],[10,10]), 0,0, 0.0, 1.0, 0, 0,0], dtype=np.float32)
        self.prev_psi = 0.0
        return self._obs(), {}

    def _obs(self):
        x = self.state[:2]; d_obs = self._nearest_obstacle(x)
        obs = self.state.copy()
        obs[6] = d_obs
        return obs.astype(np.float32)

    def step(self, action):
        x,y,vx,vy,psi,E,_,wx,wy = self.state
        T = float(np.clip(action[0], 0.0, 1.0))
        dpsi = float(np.clip(action[1], -0.2, 0.2))

        psi += dpsi
        ax = self.kT*T*np.cos(psi) - self.kD*vx*abs(vx) + wx
        ay = self.kT*T*np.sin(psi) - self.kD*vy*abs(vy) + wy
        vx += ax*self.dt; vy += ay*self.dt
        x  += vx*self.dt; y  += vy*self.dt
        E  = max(0.0, E - self.cT*T*self.dt)

        wx = 0.95*wx + np.random.randn()*0.05
        wy = 0.95*wy + np.random.randn()*0.05

        self.state = np.array([x,y,vx,vy,psi,E,0.0,wx,wy], dtype=np.float32)
        obs = self._obs()

        done = False; info = {}
        if np.linalg.norm(np.array([x,y]) - self.goal) <= self.r_goal:
            done = True; info["success"] = True
        if E <= 0: done = True
        if not (self.bounds[0][0] <= x <= self.bounds[1][0] and
                self.bounds[0][1] <= y <= self.bounds[1][1]):
            done = True
        if obs[6] <= self.r_safe:
            done = True; info["collision"] = True

        self.steps += 1
        if self.steps >= self.max_steps: done = True
        return obs, 0.0, done, False, info
