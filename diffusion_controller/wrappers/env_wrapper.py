import torch
import numpy as np


class EnvWrapper:
    def __init__(self, env, dt=None):
        self.env = env
        self.observation_space = np.zeros(self.env.observation_space.shape[1])
        self.action_space = np.zeros(self.env.action_space.shape[1])
        self.max_episode_length = env.spec.max_episode_steps
        self.device = torch.device("cuda:0")
        self.dt = dt

    def reset(self):
        ob, _ = self.env.reset()
        return self.cast(ob, dtype=torch.float32)

    def step(self, actions):
        next_observations, rewards, terminated, truncated, infos = self.env.step(
            actions.cpu().numpy()
        )
        dones = np.logical_or(terminated, truncated)
        timeouts = torch.tensor(truncated).bool().to(self.device)
        successes = torch.tensor(terminated).to(self.device)
        info_ret = {"time_outs": timeouts, "success": successes}
        return (
            self.cast(next_observations, dtype=torch.float32),
            self.cast(rewards),
            self.cast(dones).long(),
            info_ret,
        )

    def cast(self, x, dtype=None):
        return torch.tensor(x, dtype=dtype).to(self.device)
