import torch
import numpy as np

from ddiffpg.utils.common import ObservationTracker

from diffusion_controller.utils.action_util import EMA


class EnvWrapper:
    def __init__(
        self,
        env,
        observation_history_len,
        action_ema_beta,
        use_observation_history=False,
        eval_mode=False,
        device="cuda",
        seed=None,
    ):
        self.env = env
        self.env.action_space.seed(seed)  # for initial action sampling warm-up
        self.use_history = use_observation_history
        self.observation_tracker = ObservationTracker(
            self.env.observation_space["observation"],
            history_length=observation_history_len,
            eval_mode=eval_mode,
        )
        self.action_ema = EMA(
            self.env.action_space,
            action_ema_beta,
            horizon_steps=2 * observation_history_len,
        )
        self.observation_space = np.zeros(
            self.env.observation_space["observation"].shape[1]
        )
        self.action_space = np.zeros(self.env.action_space.shape[1])
        self.goal_observation_space = np.zeros(
            self.env.observation_space["achieved_goal"].shape[1]
        )
        self.successful_goals = np.zeros(self.env.num_envs)
        self.max_episode_length = env.spec.max_episode_steps
        self.device = torch.device(device)

    def reset(self, seed=None):
        ob, _ = self.env.reset(seed=seed)
        ob_hist = self.observation_tracker.reset(ob["observation"])
        self.action_ema.reset()
        return self.cast(ob, dtype=torch.float32), self.cast(
            ob_hist, dtype=torch.float32
        ) if self.use_history else None

    def step(self, actions):
        next_observations, rewards, terminated, truncated, infos = self.env.step(
            self.action_ema.update(actions.cpu().numpy())
        )
        dones = np.logical_or(terminated, truncated)
        # NOTE: Vector env will automatically call reset() on terminated or truncated to each single underlying env.
        # But we must make sure to reset the observation history accordingly as well.
        done_indices = dones.nonzero()[0]
        if len(done_indices) == 0:
            next_observations_history = self.observation_tracker.update(
                next_observations["observation"]
            )
        else:
            next_observations_history = self.observation_tracker.reset(
                next_observations["observation"], done_indices
            )
            self.action_ema.reset(action=None, indices=done_indices)
        timeouts = torch.tensor(truncated).bool().to(self.device)
        successes = (
            torch.tensor(infos["success"]).to(self.device)
            if "success" in infos
            else torch.zeros(terminated.shape).bool().to(self.device)
        )
        # NOTE: Vector env will exclude infos from envs, which were terminated or truncated and instead place the
        # corresponding infos in a 'final_info' element. If we want to still be able to differentiate between
        # successful and failed terminations we must extract the corresponding infos from 'final_info'.
        # DDiffPG simply let the episode truncate and only terminate when successful.
        if np.any(terminated) and "final_info" in infos:
            successes[infos["_final_info"]] = torch.tensor(
                [info["success"] for info in infos["final_info"][infos["_final_info"]]]
            ).to(self.device)
        info_ret = {"time_outs": timeouts, "success": successes}
        if "successful_goals" in infos:
            self.successful_goals = infos["successful_goals"]
        # NOTE: Doing the same 'final_info' extraction to always preserve the correct accumulation counts for all
        # environments and avoid zeroing out terminated or truncated ones.
        if np.any(dones) and "final_info" in infos:
            self.successful_goals[infos["_final_info"]] = np.array(
                [
                    info["successful_goals"]
                    for info in infos["final_info"][infos["_final_info"]]
                ]
            )
        return (
            self.cast(next_observations, dtype=torch.float32),
            self.cast(rewards),
            self.cast(dones).long(),
            self.cast(next_observations_history, dtype=torch.float32)
            if self.use_history
            else None,
            info_ret,
        )

    def cast(self, x, dtype=None):
        if isinstance(x, dict):
            return {
                k: torch.tensor(v, dtype=dtype).to(self.device) for k, v in x.items()
            }
        return torch.tensor(x, dtype=dtype).to(self.device)
