import numpy as np
import os

from gymnasium import utils, spaces
from gymnasium.envs.mujoco import mujoco_env

import diffusion_controller

GYM_ASSETS_DIR = os.path.join(diffusion_controller.LIB_PATH, "env/locomotion/assets")


class OrpheusEnv(mujoco_env.MujocoEnv, utils.EzPickle):
    """Basic orpheus locomotion environment."""

    FILE = os.path.join(GYM_ASSETS_DIR, "orpheusxr", "orpheusxr.xml")

    metadata = {
        "render_modes": [
            "human",
            "rgb_array",
            "depth_array",
        ],
        "render_fps": 20,
    }

    def __init__(
        self,
        file_path=None,
        expose_all_qpos=False,
        expose_body_coms=None,
        expose_body_comvels=None,
        non_zero_reset=False,
        random_init=False,
        **kwargs,
    ):
        if file_path is None:
            file_path = self.FILE

        self._expose_all_qpos = expose_all_qpos
        self._expose_body_coms = expose_body_coms
        self._expose_body_comvels = expose_body_comvels
        self._body_com_indices = {}
        self._body_comvel_indices = {}

        self._non_zero_reset = non_zero_reset
        self.random_init = random_init

        observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(16,), dtype=np.float64
        )

        mujoco_env.MujocoEnv.__init__(
            self, file_path, 5, observation_space=observation_space, **kwargs
        )
        utils.EzPickle.__init__(self, **kwargs)

    def _step(self, a):
        return self.step(a)

    def step(self, a):
        xposbefore = self.get_body_com("base_link")[0]
        self.do_simulation(a, self.frame_skip)
        xposafter = self.get_body_com("base_link")[0]
        forward_reward = (xposafter - xposbefore) / self.dt
        ctrl_cost = 0.5 * np.square(a).sum()
        contact_cost = (
            0.5 * 1e-3 * np.sum(np.square(np.clip(self.data.cfrc_ext, -1, 1)))
        )
        survive_reward = 1.0
        reward = forward_reward - ctrl_cost - contact_cost + survive_reward
        state = self.state_vector()
        notdone = np.isfinite(state).all() and state[2] >= 0.2 and state[2] <= 1.0
        done = not notdone
        ob = self._get_obs()
        if self.render_mode == "human":
            self.render()
        return (
            ob,
            reward,
            done,
            False,
            dict(
                reward_forward=forward_reward,
                reward_ctrl=-ctrl_cost,
                reward_contact=-contact_cost,
                reward_survive=survive_reward,
            ),
        )

    def _get_obs(self):
        # No cfrc observation.
        if self._expose_all_qpos:
            obs = np.concatenate(
                [
                    self.data.qpos.flat[:15],  # Ensures only ant obs.
                    self.data.qvel.flat[:14],
                ]
            )
        else:
            obs = np.concatenate(
                [
                    self.data.qpos.flat[2:15],
                    self.data.qvel.flat[:14],
                ]
            )

        if self._expose_body_coms is not None:
            for name in self._expose_body_coms:
                com = self.get_body_com(name)
                if name not in self._body_com_indices:
                    indices = range(len(obs), len(obs) + len(com))
                    self._body_com_indices[name] = indices
                obs = np.concatenate([obs, com])

        if self._expose_body_comvels is not None:
            for name in self._expose_body_comvels:
                comvel = self.get_body_comvel(name)
                if name not in self._body_comvel_indices:
                    indices = range(len(obs), len(obs) + len(comvel))
                    self._body_comvel_indices[name] = indices
                obs = np.concatenate([obs, comvel])
        return obs[:16]

    def reset_model(self):
        # if randomized pos
        qpos = self.init_qpos
        if self.random_init:
            qpos[:2] = self.np_random.uniform(size=2, low=-2, high=2)
        qvel = self.init_qvel  # + self.np_random.randn(self.model.nv) * .1

        if self._non_zero_reset:
            """Now the reset is supposed to be to a non-zero location"""
            reset_location = self._get_reset_location()
            qpos[:2] = reset_location

        # Set everything other than ant to original position and 0 velocity.
        qpos[15:] = self.init_qpos[15:]
        qvel[14:] = 0.0
        self.set_state(qpos, qvel)
        return self._get_obs()

    def viewer_setup(self):
        self.viewer.cam.distance = self.model.stat.extent * 1.5
        self.viewer.cam.elevation = -90
        self.viewer.cam.trackbodyid = -1
        # self.viewer.cam.lookat[0] += 0.5
        # self.viewer.cam.lookat[1] += 0.5
        # print(self.viewer.cam.lookat[3])

    def get_xy(self):
        return self.data.qpos[:2]

    def set_xy(self, xy):
        qpos = np.copy(self.data.qpos)
        qpos[0] = xy[0]
        qpos[1] = xy[1]
        qvel = self.data.qvel
        self.set_state(qpos, qvel)


class OrpheusLocomotionEnv(OrpheusEnv):
    """Ant locomotion rewarded for goal-reaching."""

    BASE_ENV = OrpheusEnv

    def __init__(
        self,
        # goal_sampler=goal_reaching_env.disk_goal_sampler,
        file_path=None,
        expose_all_qpos=False,
        non_zero_reset=False,
        eval=False,
        reward_type="dense",
        **kwargs,
    ):
        # goal_reaching_env.GoalReachingEnv.__init__(
        #     self, goal_sampler, eval=eval, reward_type=reward_type
        # )
        OrpheusEnv.__init__(
            self,
            file_path=file_path,
            expose_all_qpos=expose_all_qpos,
            expose_body_coms=None,
            expose_body_comvels=None,
            non_zero_reset=non_zero_reset,
            **kwargs,
        )
