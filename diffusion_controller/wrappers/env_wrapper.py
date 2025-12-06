import torch
import numpy as np

from diffusion_controller.utils.common import ObservationTracker


class EnvWrapper:
    def __init__(
        self,
        env,
        observation_history_len,
        use_observation_history=False,
        eval_mode=False,
        device="cuda",
    ):
        self.env = env
        self.use_history = use_observation_history
        self.observation_tracker = ObservationTracker(
            self.env.observation_space["observation"],
            history_length=observation_history_len,
            eval_mode=eval_mode,
        )
        self.observation_space = np.zeros(
            self.env.observation_space["observation"].shape[1]
        )
        self.action_space = np.zeros(self.env.action_space.shape[1])
        self.successful_goals = np.zeros(self.env.num_envs)
        self.max_episode_length = env.spec.max_episode_steps
        self.device = torch.device(device)

    def reset(self):
        ob, _ = self.env.reset()
        ob_hist = self.observation_tracker.reset(ob["observation"])
        return self.cast(ob["observation"], dtype=torch.float32), self.cast(
            ob_hist, dtype=torch.float32
        ) if self.use_history else None

    def step(self, actions):
        next_observations, rewards, terminated, truncated, infos = self.env.step(
            actions.cpu().numpy()
        )
        next_observations_history = self.observation_tracker.update(
            next_observations["observation"]
        )
        dones = np.logical_or(terminated, truncated)
        timeouts = torch.tensor(truncated).bool().to(self.device)
        successes = (
            torch.tensor(infos["success"]).to(self.device)
            if "success" in infos
            else torch.zeros(terminated.shape).to(self.device)
        )
        info_ret = {"time_outs": timeouts, "success": successes}
        if "successful_goals" in infos:
            self.successful_goals = infos["successful_goals"]
        return (
            self.cast(next_observations["observation"], dtype=torch.float32),
            self.cast(rewards),
            self.cast(dones).long(),
            self.cast(next_observations_history, dtype=torch.float32)
            if self.use_history
            else None,
            info_ret,
        )

    def cast(self, x, dtype=None):
        return torch.tensor(x, dtype=dtype).to(self.device)
