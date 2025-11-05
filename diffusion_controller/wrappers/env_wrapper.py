import torch
import numpy as np


class EnvWrapper:
    def __init__(self, env, dt=None, goal_mask=None, device="cuda"):
        self.env = env
        self.observation_space = np.zeros(
            self.env.observation_space["observation"].shape[1]
        )
        self.action_space = np.zeros(self.env.action_space.shape[1])
        self.max_episode_length = env.spec.max_episode_steps
        self.device = torch.device(device)
        self.dt = dt
        self.goal_mask = goal_mask

    def reset(self):
        ob, _ = self.env.reset()
        return self.cast(ob["observation"], dtype=torch.float32)

    def step(self, actions):
        next_observations, rewards, terminated, truncated, infos = self.env.step(
            actions.cpu().numpy()
        )
        dones = np.logical_or(terminated, truncated)
        timeouts = torch.tensor(truncated).bool().to(self.device)
        successes = (
            torch.tensor(infos["success"]).to(self.device)
            if "success" in infos
            else torch.zeros(terminated.shape).to(self.device)
        )
        info_ret = {"time_outs": timeouts, "success": successes}
        return (
            self.cast(next_observations["observation"], dtype=torch.float32),
            self.cast(rewards),
            self.cast(dones).long(),
            info_ret,
        )

    def cast(self, x, dtype=None):
        return torch.tensor(x, dtype=dtype).to(self.device)
