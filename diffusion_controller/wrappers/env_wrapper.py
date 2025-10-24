import torch
import numpy as np


class EnvWrapper:
    def __init__(self, env):
        self.env = env
        # self.observation_space = np.zeros(self.env.observation_space['observation'].shape[1])
        self.observation_space = np.zeros(self.env.observation_space.shape[1])
        self.action_space = np.zeros(self.env.action_space.shape[1])
        self.max_episode_length = 100
        self.device = torch.device("cuda:0")

    def reset(self):
        ob, _ = self.env.reset()
        # ob = self.cast(ob["observation"])
        ob = self.cast(ob, dtype=torch.float32)
        return self.cast(ob)

    def step(self, actions):
        actions = actions.cpu().numpy()
        next_obs, rewards, terminated, truncated, infos = self.env.step(actions)
        # next_obs = self.cast(next_obs["observation"])
        next_obs = self.cast(next_obs, dtype=torch.float32)
        dones = np.logical_or(terminated, truncated)
        timeout = torch.tensor(truncated).bool().to(self.device)
        success = torch.tensor(terminated).to(self.device)
        info_ret = {"time_outs": timeout, "success": success}
        return (
            self.cast(next_obs),
            self.cast(rewards),
            self.cast(dones).long(),
            info_ret,
        )

    def cast(self, x, dtype=None):
        x = torch.tensor(x, dtype=dtype).to(self.device)
        return x
