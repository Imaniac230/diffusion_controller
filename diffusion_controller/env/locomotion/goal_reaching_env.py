import os
import numpy as np
from gymnasium import spaces
from typing import Tuple, List, Union


def uniform_goal_sampler(
    np_random,
    max_linear: float,
    max_angular: float,
    lower_bound: float,
    linear_size: int,
    angular_size: int,
    mask: List[bool],
) -> Tuple[np.ndarray, List[bool]]:
    assert np.count_nonzero(mask) == (linear_size + angular_size), (
        "Mask does not match linear and angular sizes."
    )

    linear = np_random.uniform(low=-max_linear, high=max_linear, size=linear_size)
    angular = np_random.uniform(low=-max_angular, high=max_angular, size=angular_size)
    goal = np.concatenate([linear, angular])

    # TODO(bounded-goals): Test if we should strictly clip all of the values below lower_bound to zero,
    # or keep the variable randomness.
    # NOTE: Make sure that the goal contains at least one value that is above lower_bound,
    # i.e. some meaningful motion in at least one DOF.
    if np.all(np.abs(goal) < lower_bound):
        bounded_linear = np_random.choice(
            np.concatenate(
                [
                    np_random.uniform(
                        low=-max_linear, high=-lower_bound, size=linear_size
                    ),
                    np_random.uniform(
                        low=lower_bound, high=max_linear, size=linear_size
                    ),
                ]
            ),
            replace=False,
            size=linear_size,
        )
        bounded_angular = np_random.choice(
            np.concatenate(
                [
                    np_random.uniform(
                        low=-max_angular, high=-lower_bound, size=angular_size
                    ),
                    np_random.uniform(
                        low=lower_bound, high=max_angular, size=angular_size
                    ),
                ]
            ),
            replace=False,
            size=angular_size,
        )
        bounded_goal = np.concatenate([bounded_linear, bounded_angular])
        replace_idx = np_random.choice(goal.size)
        goal[replace_idx] = bounded_goal[replace_idx]

    return goal, mask


def normal_goal_sampler(
    np_random,
    std: float,
    max_linear: float,
    max_angular: float,
    lower_bound: float,
    linear_size: int,
    angular_size: int,
    mask: List[bool],
) -> Tuple[np.ndarray, List[bool]]:
    assert np.count_nonzero(mask) == (linear_size + angular_size), (
        "Mask does not match linear and angular sizes."
    )

    linear = np.clip(
        np_random.normal(loc=0.0, scale=std, size=linear_size), -max_linear, max_linear
    )
    angular = np.clip(
        np_random.normal(loc=0.0, scale=2 * std, size=angular_size),
        -max_angular,
        max_angular,
    )
    goal = np.concatenate([linear, angular])

    # TODO(bounded-goals): Test if we should strictly clip all of the values below lower_bound to zero,
    # or keep the variable randomness.
    # NOTE: Make sure that the goal contains at least one value that is above lower_bound,
    # i.e. some meaningful motion in at least one DOF.
    if np.all(np.abs(goal) < lower_bound):
        bounded_linear = np.concatenate(
            [
                np.clip(
                    -np.abs(np_random.normal(loc=0.0, scale=std, size=linear_size)),
                    -max_linear,
                    -lower_bound,
                ),
                np.clip(
                    np.abs(np_random.normal(loc=0.0, scale=std, size=linear_size)),
                    lower_bound,
                    max_linear,
                ),
            ]
        )
        bounded_linear = np_random.choice(
            bounded_linear, replace=False, size=linear_size
        )
        bounded_angular = np.concatenate(
            [
                np.clip(
                    -np.abs(
                        np_random.normal(loc=0.0, scale=2 * std, size=angular_size)
                    ),
                    -max_angular,
                    -lower_bound,
                ),
                np.clip(
                    np.abs(np_random.normal(loc=0.0, scale=2 * std, size=angular_size)),
                    lower_bound,
                    max_angular,
                ),
            ]
        )
        bounded_angular = np_random.choice(
            bounded_angular, replace=False, size=angular_size
        )
        bounded_goal = np.concatenate([bounded_linear, bounded_angular])
        replace_idx = np_random.choice(goal.size)
        goal[replace_idx] = bounded_goal[replace_idx]

    return goal, mask


def full_body_goal_sampler(
    np_random,
    max_linear: float = 1.0,
    max_angular: float = 2.0,
    lower_bound: float = 0.1,
) -> Tuple[np.ndarray, List[bool]]:
    return uniform_goal_sampler(
        np_random,
        max_linear,
        max_angular,
        lower_bound,
        linear_size=3,
        angular_size=3,
        mask=[True, True, True, True, True, True],
    )


def differential_goal_sampler(
    np_random,
    max_linear: float = 1.0,
    max_angular: float = 2.0,
    lower_bound: float = 0.1,
) -> Tuple[np.ndarray, List[bool]]:
    return uniform_goal_sampler(
        np_random,
        max_linear,
        max_angular,
        lower_bound,
        linear_size=1,
        angular_size=1,
        mask=[True, False, False, False, False, True],
    )


def differential_curriculum_goal_sampler(
    np_random,
    std: float = 1.0,
    max_linear: float = 1.0,
    max_angular: float = 2.0,
    lower_bound: float = 0.1,
) -> Tuple[np.ndarray, List[bool]]:

    return normal_goal_sampler(
        np_random,
        std,
        max_linear,
        max_angular,
        lower_bound,
        linear_size=1,
        angular_size=1,
        mask=[True, False, False, False, False, True],
    )


def omnidirectional_goal_sampler(
    np_random,
    max_linear: float = 1.0,
    max_angular: float = 2.0,
    lower_bound: float = 0.1,
) -> Tuple[np.ndarray, List[bool]]:
    return uniform_goal_sampler(
        np_random,
        max_linear,
        max_angular,
        lower_bound,
        linear_size=2,
        angular_size=1,
        mask=[True, True, False, False, False, True],
    )


class GoalScheduler:
    def __init__(
        self,
        np_random,
        goal_sampler,
        curriculum_goal_sampler,
        max_linear: float = 1.0,
        max_angular: float = 2.0,
        lower_bound: float = 0.1,
        random_noise_scale: float = 0.1,
        curriculum_goals: int = 60,
        use_curriculum: bool = False,
    ) -> None:
        self.np_random = np_random

        self._goal_sampler = goal_sampler
        self._curriculum_goal_sampler = curriculum_goal_sampler
        self._max_linear = max_linear
        self._max_angular = max_angular
        self._lower_bound = lower_bound
        self._random_noise_scale = random_noise_scale
        self._successful_goals: int = 0

        self._curriculum_schedule: Tuple[float, float, float] = (0.5, 0.2, 0.02)
        self._curriculum_step: int = curriculum_goals // len(self._curriculum_schedule)
        self._use_curriculum: bool = use_curriculum and bool(self._curriculum_step)
        self._curriculum_target: int = self._curriculum_step
        self._curriculum_idx: int = 0

        # NOTE: Initialize with a random goal from the given sampler
        if self._use_curriculum:
            self._goal, self._goal_mask = self._curriculum_goal_sampler(
                self.np_random,
                self._curriculum_schedule[self._curriculum_idx],
                self._max_linear,
                self._max_angular,
                self._lower_bound,
            )
        else:
            self._goal, self._goal_mask = self._goal_sampler(
                self.np_random, self._max_linear, self._max_angular, self._lower_bound
            )

    @property
    def goal(self) -> np.ndarray:
        return self._goal.copy()

    @property
    def goal_mask(self) -> List[bool]:
        return self._goal_mask

    @property
    def successful_goals(self) -> int:
        return self._successful_goals

    @property
    def curriculum_schedule(self) -> Tuple[float, float, float]:
        return self._curriculum_schedule

    @property
    def limits(self) -> Tuple[float, float]:
        return (self._max_linear, self._max_angular)

    def _step_curriculum(self):
        if self._use_curriculum:
            if self._successful_goals >= self._curriculum_target:
                self._curriculum_target += self._curriculum_step
                self._curriculum_idx += 1
            if self._curriculum_idx >= len(self._curriculum_schedule):
                self._use_curriculum = False

    def new_goal(self, success: bool, add_random_noise: bool = True):
        if success:
            self._successful_goals += 1
            self._step_curriculum()
            self.reset()
        elif add_random_noise:
            self._goal += self.np_random.uniform(
                low=-self._random_noise_scale,
                high=self._random_noise_scale,
                size=self._goal.size,
            )

    def reset(self, goal: Union[np.ndarray, None] = None):
        if goal is None:
            if self._use_curriculum:
                assert self._curriculum_idx < len(self._curriculum_schedule), (
                    "Curriculum sampling is enabled but index is out of bounds of current schedule."
                )
                self._goal, _ = self._curriculum_goal_sampler(
                    self.np_random,
                    self._curriculum_schedule[self._curriculum_idx],
                    self._max_linear,
                    self._max_angular,
                    self._lower_bound,
                )
            else:
                self._goal, _ = self._goal_sampler(
                    self.np_random,
                    self._max_linear,
                    self._max_angular,
                    self._lower_bound,
                )
        else:
            self._goal = goal


class GoalReachingEnv(object):
    """General goal-reaching environment."""

    BASE_ENV = None

    def __init__(
        self,
        goal_sampler,
        curriculum_goal_sampler,
        goal_max_linear: float = 1.0,
        goal_max_angular: float = 2.0,
        goal_lower_bound: float = 0.1,
        close_reward_max: float = 10.0,
        goal_reward_weight: float = 1.0,
        goal_reward_max: float = 100.0,
        goal_cost_weight: float = 1.0,
        step_cost_weight: float = 5e-3,
        goal_cost_max: float = 10.0,
        goal_norm_close_limit: float = 0.2,
        goal_norm_success_limit: float = 0.15,
        goal_norm_min_value: float = 1e-32,
        steps_until_success: int = 5,
        goal_random_noise_scale: float = 0.01,
        curriculum_goals: int = 60,
        max_episode_steps: int = 100,
        obs_random_noise_scales: Tuple[float, ...] = (0.005, 0.002),
        goal_add_random_noise: bool = True,
        sparse_reward: bool = False,
        continuing_task: bool = False,
        use_goal_curriculum: bool = False,
        piecewise_linear_reward: bool = True,
        use_goal_direction_in_observation: bool = False,
        obs_add_random_noise: bool = False,
    ):
        assert self.BASE_ENV is not None, "Must be specified by child class."

        self._close_reward_max = close_reward_max
        self._goal_reward_weight = goal_reward_weight
        self._goal_reward_max = goal_reward_max
        self._goal_cost_weight = goal_cost_weight
        self._step_cost_weight = step_cost_weight
        self._goal_cost_max = goal_cost_max
        self._norm_close_limit = goal_norm_close_limit
        self._norm_success_limit = goal_norm_success_limit
        self._norm_min_value = goal_norm_min_value
        self._steps_until_success = steps_until_success
        self._self_max_episode_steps = max_episode_steps
        self._goal_obs_random_noise_scales = obs_random_noise_scales
        self._goal_add_random_noise = goal_add_random_noise
        self._sparse_reward = sparse_reward
        self._continuing_task = continuing_task
        self._piecewise_linear_reward = piecewise_linear_reward
        self._use_goal_direction_in_observation = use_goal_direction_in_observation
        self._obs_add_random_noise = obs_add_random_noise

        self._goal_obs_noise_idx = ["linear", "angular"]
        assert len(self._goal_obs_noise_idx) == len(
            self._goal_obs_random_noise_scales
        ), "Observation noise indexes length must match the scales parameter length."

        self._goal_scheduler = GoalScheduler(
            self.np_random,
            goal_sampler,
            curriculum_goal_sampler,
            goal_max_linear,
            goal_max_angular,
            goal_lower_bound,
            goal_random_noise_scale,
            curriculum_goals,
            use_goal_curriculum,
        )
        assert len(self._goal_scheduler.goal.shape) == 1, (
            "Goal must be a one-dimensional array."
        )
        assert len(self._goal_scheduler.goal_mask) == len(self.velocity), (
            "Goal mask size must match the full velocity observation size."
        )
        assert (
            self.velocity[self._goal_scheduler.goal_mask].shape
            == self._goal_scheduler.goal.shape
        ), "Achieved goal shape must match desired goal shape."

        self._unsuccess_steps: int = 0
        self._success_steps: int = 0
        self._successful: bool = False

        num_obs = len(self._goal_scheduler.goal)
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
    def achieved_goal(self) -> np.ndarray:
        return self.velocity[self.goal_mask]

    @property
    def goal(self) -> np.ndarray:
        return self._goal_scheduler.goal

    @property
    def goal_mask(self) -> List[bool]:
        return self._goal_scheduler.goal_mask

    @property
    def goal_curriculum_schedule(self) -> List[float]:
        return list(self._goal_scheduler.curriculum_schedule)

    @property
    def goal_limits(self) -> Tuple[float, float]:
        return self._goal_scheduler.limits

    def goal_reward(self, cost) -> float:
        return np.clip(
            -np.log(
                np.clip(cost - self._norm_success_limit, self._norm_min_value, None)
            )
            * self._goal_reward_weight,
            -self._goal_cost_max,
            self._goal_reward_max,
        )

    @property
    def goal_cost(self) -> float:
        return float(np.linalg.norm(self.achieved_goal - self.goal))

    def goal_obs_noise_scale(self, name: str):
        return self._goal_obs_random_noise_scales[self._goal_obs_noise_idx.index(name)]

    def _get_rew_dense(self):
        cost = self.goal_cost
        goal_reward = self.goal_reward(cost)
        step_cost = 0.0
        success = False

        if (cost <= self._norm_success_limit) and (
            self._success_steps >= self._steps_until_success
        ):
            self._unsuccess_steps = 0
            self._success_steps = 0
            success = True
            if self._piecewise_linear_reward:
                goal_reward = self._goal_reward_max * (1.0 - cost)
        elif cost <= self._norm_success_limit:
            self._success_steps += 1
            if self._piecewise_linear_reward:
                goal_reward = self._goal_reward_max * (1.0 - cost)
        elif cost <= self._norm_close_limit:
            if self._piecewise_linear_reward:
                goal_reward = self._close_reward_max * (1.0 - cost)
        else:
            self._success_steps = 0
            self._unsuccess_steps = min(
                1 + self._unsuccess_steps, self._self_max_episode_steps * 2
            )
            step_cost = self._step_cost_weight**self._unsuccess_steps
            if self._piecewise_linear_reward:
                goal_reward = -cost * self._goal_cost_weight

        reward = goal_reward - step_cost
        info = {
            "success": success,
            "successful_goals": self._goal_scheduler.successful_goals,
            "reward_goal": goal_reward,
            "reward_step": -step_cost,
        }

        return reward, info

    def _get_rew_sparse(self):
        if self.goal_cost <= self._norm_success_limit:
            reward = self._goal_reward_max
            info = {
                "success": True,
                "successful_goals": self._goal_scheduler.successful_goals,
                "reward_goal": reward,
            }
        else:
            reward = 0.0
            info = {
                "success": False,
                "successful_goals": self._goal_scheduler.successful_goals,
                "reward_goal": reward,
            }

        return reward, info

    def step(self, action):
        observations, reward, base_terminated, base_truncated, info = (
            self.BASE_ENV.step(self, action)
        )

        if base_terminated:
            info["success"] = False

        terminated = False
        self._successful = info["success"]
        if self._successful:
            self.update_success_data()
            if self._continuing_task:
                self._goal_scheduler.new_goal(success=True)
            else:
                terminated = True

        return (
            observations,
            reward,
            base_terminated or terminated,
            base_truncated,
            info,
        )

    def _get_obs(self, action):
        base_observations = self.BASE_ENV._get_obs(self, action)

        goal_direction = self.goal - self.achieved_goal
        if self._obs_add_random_noise:
            # TODO(goal-obs-noise): this will only work with the differential goal mode,
            # and will have to be refactored if we'll want to support arbitrary DOF goals
            goal_direction[0] += self.np_random.normal(
                loc=0.0,
                scale=self.goal_obs_noise_scale("linear"),
                size=goal_direction[0].shape,
            )
            goal_direction[1] += self.np_random.normal(
                loc=0.0,
                scale=self.goal_obs_noise_scale("angular"),
                size=goal_direction[1].shape,
            )

        if int(os.getenv("DEBUG", "0")) == 1:
            print(f"goal direction: {[f'{gd:.9f}' for gd in goal_direction]}")
            print(f"goal achieved:  {[f'{v:.9f}' for v in self.achieved_goal]}")
            print(f"goal desired:   {[f'{g:.9f}' for g in self.goal]}")
            print()

        goal_observations = (
            goal_direction if self._use_goal_direction_in_observation else self.goal
        )
        return {
            "observation": np.concatenate([base_observations, goal_observations]),
            "achieved_goal": self.achieved_goal,
            "desired_goal": self.goal,
        }

    def _get_rew(self, x_velocity: float, last_wheel_angles: np.ndarray):
        base_reward, base_info = self.BASE_ENV._get_rew(
            self, x_velocity, last_wheel_angles
        )

        reward, reward_info = (
            self._get_rew_sparse() if self._sparse_reward else self._get_rew_dense()
        )

        if not self._sparse_reward:
            reward += base_reward

        reward_info.update(base_info)
        reward_info["reward_total"] = reward

        if int(os.getenv("DEBUG", "0")) == 2:
            info = {
                k: reward_info[k]
                for k in reward_info
                if k not in base_info or reward_info[k] != base_info.get(k)
            }
            info = {
                k: f"{v:.4f}" if isinstance(v, float) else v for k, v in info.items()
            }
            print(f"{info=}\n")

        return reward, reward_info

    def reset_model(self):
        self._goal_scheduler.new_goal(
            success=self._successful, add_random_noise=self._goal_add_random_noise
        )
        self._unsuccess_steps = 0
        self._success_steps = 0
        self._successful = False
        return self.BASE_ENV.reset_model(self)

    def set_target_goal(self, goal: Union[np.ndarray, None] = None):
        self._goal_scheduler.reset(goal)
