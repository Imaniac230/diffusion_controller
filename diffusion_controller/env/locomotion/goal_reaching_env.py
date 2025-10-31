import os
import numpy as np
from typing import Tuple
from gymnasium import spaces


def full_body_goal_sampler(np_random):
    angular = np_random.uniform(low=-np.pi, high=np.pi, size=3)
    linear = np_random.uniform(low=-1.0, high=1.0, size=3)
    return (np.concatenate([linear, angular]), [True, True, True, True, True, True])


def differential_goal_sampler(np_random):
    yaw_rate = np_random.uniform(low=-np.pi, high=np.pi)
    x_velocity = np_random.uniform(low=-1.0, high=1.0)
    return (np.array([x_velocity, yaw_rate]), [True, False, False, False, False, True])


def omnidirectional_goal_sampler(np_random):
    yaw_rate = np_random.uniform(low=-np.pi, high=np.pi)
    x_velocity = np_random.uniform(low=-1.0, high=1.0)
    y_velocity = np_random.uniform(low=-1.0, high=1.0)
    return (
        np.array([x_velocity, y_velocity, yaw_rate]),
        [True, True, False, False, False, True],
    )


class GoalReachingEnv(object):
    """General goal-reaching environment."""

    BASE_ENV = None

    def __init__(
        self,
        goal_sampler,
        success_reward_weight: float = 10.0,
        goal_cost_weight: float = 1.0,
        step_cost_weight: float = 1e-3,
        goal_norm_limit: float = 0.15,
        steps_until_success: int = 3,
        sparse_reward: bool = False,
        continuing_task: bool = True,
    ):
        assert self.BASE_ENV is not None, "Must be specified by child class."

        self._success_reward_weight = success_reward_weight
        self._goal_cost_weight = goal_cost_weight
        self._step_cost_weight = step_cost_weight
        self._norm_limit = goal_norm_limit
        self._steps_until_success = steps_until_success
        self._sparse_reward = sparse_reward
        self._continuing_task = continuing_task

        self._goal_sampler = goal_sampler

        self._goal, self._goal_mask = self._goal_sampler(self.np_random)
        assert len(self._goal.shape) == 1, "Goal must be a one-dimensional array."
        assert len(self._goal_mask) == len(self.velocity), (
            "Goal mask size must match the full velocity observation size."
        )
        assert self.velocity[self._goal_mask].shape == self._goal.shape, (
            "Achieved goal shape must match desired goal shape."
        )

        self._unsuccess_steps = 0
        self._success_steps = 0

        num_obs = len(self._goal)
        low = np.concatenate([self.observation_space.low, -np.inf * np.ones(num_obs)])
        high = np.concatenate([self.observation_space.high, np.inf * np.ones(num_obs)])
        shape = (self.observation_space.shape[0] + num_obs,)
        self.observation_space = spaces.Dict(
            dict(
                observation=spaces.Box(
                    low=low, high=high, shape=shape, dtype=self.observation_space.dtype
                ),
                desired_goal=spaces.Box(
                    low=-np.inf, high=np.inf, shape=(num_obs,), dtype=np.float64
                ),
                achieved_goal=spaces.Box(
                    low=-np.inf, high=np.inf, shape=(num_obs,), dtype=np.float64
                ),
            )
        )

    @property
    def achieved_goal(self):
        return self.velocity[self._goal_mask]

    def check_goal_dense(self) -> Tuple[bool, float]:
        cost = float(np.linalg.norm(self.achieved_goal - self._goal))
        if (cost <= self._norm_limit) and (
            self._success_steps >= self._steps_until_success
        ):
            self._unsuccess_steps = 0
            self._success_steps = 0
            return True, self._success_reward_weight

        if cost <= self._norm_limit:
            self._success_steps += 1
            return False, self._success_reward_weight

        self._success_steps = 0
        self._unsuccess_steps += 1
        return (
            False,
            -(cost * self._goal_cost_weight)
            - (self._unsuccess_steps * self._step_cost_weight),
        )

    def check_goal_sparse(self) -> Tuple[bool, float]:
        if np.linalg.norm(self.achieved_goal - self._goal) <= self._norm_limit:
            return True, self._success_reward_weight
        return False, 0.0

    def step(self, action):
        observations, reward, base_terminated, base_truncated, info = (
            self.BASE_ENV.step(self, action)
        )

        terminated = False
        if info["is_goal_success"]:
            if self._continuing_task:
                self.set_target_goal()
            else:
                terminated = True

        return (
            observations,
            reward,
            base_terminated or terminated,
            base_truncated,
            info,
        )

    def _get_obs(self):
        base_observations = self.BASE_ENV._get_obs(self)

        # TODO(goal-direction): use a simple element diff or tune more for lin/ang velocity, or just pass the goal explicitly?
        goal_direction = self._goal - self.achieved_goal

        if int(os.getenv("DEBUG", "0")) >= 1:
            print(f"goal direction: {[f'{gd:.9f}' for gd in goal_direction]}")
            print(f"goal achieved:  {[f'{v:.9f}' for v in self.achieved_goal]}")
            print(f"goal desired:   {[f'{g:.9f}' for g in self._goal]}")
            print()

        return {
            "observation": np.concatenate([base_observations, goal_direction]),
            "achieved_goal": self.achieved_goal,
            "desired_goal": self._goal,
        }

    def _get_rew(self, x_velocity: float):
        base_reward, base_info = self.BASE_ENV._get_rew(self, x_velocity)

        success, reward = (
            self.check_goal_sparse() if self._sparse_reward else self.check_goal_dense()
        )
        reward_info = {"is_goal_success": success, "reward_goal": reward}

        if not self._sparse_reward:
            reward += base_reward

        reward_info.update(base_info)
        reward_info["reward_total"] = reward

        if int(os.getenv("DEBUG", "0")) >= 2:
            info = {
                k: f"{v:.4f}" if isinstance(v, float) else v
                for k, v in reward_info.items()
            }
            print(f"{info=}\n")

        return reward, reward_info

    def reset_model(self):
        self._goal, _ = self._goal_sampler(self.np_random)
        return self.BASE_ENV.reset_model(self)

    def set_target_goal(self, goal=None):
        if goal is None:
            goal, _ = self._goal_sampler(self.np_random)
        self._goal = goal
