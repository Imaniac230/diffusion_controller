import os
import numpy as np
import xml.etree.ElementTree as ET
from scipy.spatial.transform import Rotation as R
from scipy.ndimage import gaussian_filter
from typing import Union, Tuple
from dataclasses import dataclass

from gymnasium import utils, spaces
from gymnasium.envs.mujoco import mujoco_env

import diffusion_controller
from diffusion_controller.env.locomotion import goal_reaching_env

GYM_ASSETS_DIR = os.path.join(diffusion_controller.LIB_PATH, "env/locomotion/assets")


def xml_timestep(file_path) -> Union[float, None]:
    option_key = ET.parse(file_path).getroot().find("option")
    if option_key is not None and "timestep" in option_key.attrib:
        return float(option_key.attrib["timestep"])
    return None


# NOTE: The motor element in the xml expects actions to represent torque values between -1 and 1.
# We are using an internal velocity regulator to convert input angular velocity to torque defined by the motor xml element.
# If we're not limiting the velocity values then we override the action space sample method to generate wider unbounded
# Normal distribution samples of angular velocity instead of bounded Uniform samples of torque that would be inferred from the xml.
# If we specify a velocity limit then we can utilize the inferred Uniform samples identically.
# WARNING: This will be affected if we change the torque limits in the xml.
# NOTE: We are also using the override to enable sample injection of kinematically constrained action values.
class OrpheusUnboundedActionBox(spaces.Box):
    def __init__(self, box: spaces.Box, sample_injection_percent: float = 0.0):
        super().__init__(-np.inf, np.inf, box.shape, box.dtype)  # type: ignore
        self._sample_injection_percent = sample_injection_percent
        self._inject_samples = bool(self._sample_injection_percent)

    def sample(self, mask: None = None):
        sample = self.np_random.normal(loc=0.0, scale=4.0, size=self.shape).astype(
            self.dtype
        )
        if self._inject_samples and self.np_random.choice(
            [True, False],
            p=[self._sample_injection_percent, 1 - self._sample_injection_percent],
        ):
            # NOTE: Injected samples will always have left side and right side values in the same orientation.
            # WARNING: This strongly depends on the ordering of motor elements in the xml and will be affected by changes.
            injected_sample = np.ones_like(sample) * sample[0]
            injected_sample[[1, 3]] *= np.sign(sample[1])
            return injected_sample
        return sample


class OrpheusActionBox(spaces.Box):
    def __init__(self, box: spaces.Box, sample_injection_percent: float = 0.0):
        super().__init__(box.low, box.high, box.shape, box.dtype)  # type: ignore
        self._sample_injection_percent = sample_injection_percent
        self._inject_samples = bool(self._sample_injection_percent)

    def sample(self, mask: None = None):
        sample = super().sample()
        if self._inject_samples and self.np_random.choice(
            [True, False],
            p=[self._sample_injection_percent, 1 - self._sample_injection_percent],
        ):
            # NOTE: Injected samples will always have left side and right side values in the same orientation.
            # WARNING: This strongly depends on the ordering of motor elements in the xml and will be affected by changes.
            injected_sample = np.ones_like(sample) * sample[0]
            injected_sample[[1, 3]] *= np.sign(sample[1])
            return injected_sample
        return sample


class OrpheusEnv(mujoco_env.MujocoEnv, utils.EzPickle):
    """
    ## Description

    Basic orpheus locomotion environment.

    ## Action Space
    An action represents the velocities required at the wheel hinge joints.
    If `velocity_limit=False` is used, then the action space is a `Box(-Inf, Inf, (4,), float32)` with unbounded velocity limits,
    otherwise the action space is a `Box(-1, 1, (4,), float32)` with velocity scaled by the motor actuator gear.

    | Num | Action                                          | Control Min | Control Max | Name (in corresponding XML file)            | Joint | Unit                     |
    | --- | ----------------------------------------------- | ----------- | ----------- | ------------------------------------------- | ----- | ------------------------ |
    | 0   | Angular velocity of the front left wheel rotor  | -(1 or Inf) | (1 or Inf)  | front_left_wheel_joint (front_left_wheel)   | hinge | angular velocity (rad/s) |
    | 1   | Angular velocity of the front right wheel rotor | -(1 or Inf) | (1 or Inf)  | front_right_wheel_joint (front_right_wheel) | hinge | angular velocity (rad/s) |
    | 2   | Angular velocity of the rear left wheel rotor   | -(1 or Inf) | (1 or Inf)  | rear_left_wheel_joint (rear_left_wheel)     | hinge | angular velocity (rad/s) |
    | 3   | Angular velocity of the rear right wheel rotor  | -(1 or Inf) | (1 or Inf)  | rear_right_wheel_joint (rear_right_wheel)   | hinge | angular velocity (rad/s) |

    ## Observation Space
    If `exclude_current_position_from_observation=False` is used, then the observation Space is a `Box(-Inf, Inf, (16+2,), float64)`,
    where the first two elements correspond to `x_position` and `y_position`, respectively and the remaining elements correspond to the description below.
    If `exclude_current_velocity_from_observation=False` is used, then the observation Space is a `Box(-Inf, Inf, (16+3,), float64)`,
    where the fifth, sixth, and seventh elements correspond to `x_velocity`, `y_velocity` and `z_velocity`, respectively and the remaining elements correspond to the description below.
    If both options are used, then the observation Space is a `Box(-Inf, Inf, (16+2+3,), float64)`,
    where the first two elements correspond to `x_position` and `y_position`, respectively,
    the seventh, eighth, and ninth elements correspond to `x_velocity`, `y_velocity` and `z_velocity`, respectively and the remaining elements correspond to the description below.
    By default, the `x_position`, `y_position`, `x_velocity`, `y_velocity` and `z_velocity` are omitted and the observation Space is a `Box(-Inf, Inf, (16,), float64)`.
    The `z_position` and angular positions of wheels are always omitted.

    | Num        | Observation                                   | Min  | Max | Name (in corresponding XML file)            | Joint | Unit                     |
    | ---------- | --------------------------------------------- | ---- | --- | ------------------------------------------- | ----- | ------------------------ |
    | 0 excluded | x-coordinate of the base (centre)             | -Inf | Inf | base_link                                   | free  | position (m)             |
    | 1 excluded | y-coordinate of the base (centre)             | -Inf | Inf | base_link                                   | free  | position (m)             |
    | 0          | x-coordinate orientation of the base (centre) | -Inf | Inf | base_link                                   | free  | angle (rad)              |
    | 1          | y-coordinate orientation of the base (centre) | -Inf | Inf | base_link                                   | free  | angle (rad)              |
    | 2 excluded | x-coordinate velocity of the base             | -Inf | Inf | base_link                                   | free  | velocity (m/s)           |
    | 3 excluded | y-coordinate velocity of the base             | -Inf | Inf | base_link                                   | free  | velocity (m/s)           |
    | 4 excluded | z-coordinate velocity of the base             | -Inf | Inf | base_link                                   | free  | velocity (m/s)           |
    | 2          | x-coordinate angular velocity of the base     | -Inf | Inf | base_link                                   | free  | angular velocity (rad/s) |
    | 3          | y-coordinate angular velocity of the base     | -Inf | Inf | base_link                                   | free  | angular velocity (rad/s) |
    | 4          | z-coordinate angular velocity of the base     | -Inf | Inf | base_link                                   | free  | angular velocity (rad/s) |
    | 5          | angular velocity of the front left wheel      | -Inf | Inf | front_left_wheel_joint (front_left_wheel)   | hinge | angular velocity (rad/s) |
    | 6          | angular velocity of the front right wheel     | -Inf | Inf | front_right_wheel_joint (front_right_wheel) | hinge | angular velocity (rad/s) |
    | 7          | angular velocity of the rear left wheel       | -Inf | Inf | rear_left_wheel_joint (rear_left_wheel)     | hinge | angular velocity (rad/s) |
    | 8          | angular velocity of the rear right wheel      | -Inf | Inf | rear_right_wheel_joint (rear_right_wheel)   | hinge | angular velocity (rad/s) |
    | 9          | torque applied by the front left wheel        | -Inf | Inf | front_left_wheel_joint (front_left_wheel)   | hinge | torque (N m)             |
    | 10         | torque applied by the front right wheel       | -Inf | Inf | front_right_wheel_joint (front_right_wheel) | hinge | torque (N m)             |
    | 11         | torque applied by the rear left wheel         | -Inf | Inf | rear_left_wheel_joint (rear_left_wheel)     | hinge | torque (N m)             |
    | 12         | torque applied by the rear right wheel        | -Inf | Inf | rear_right_wheel_joint (rear_right_wheel)   | hinge | torque (N m)             |
    | 13         | x-coordinate acceleration of the base         | -Inf | Inf | base_link                                   | free  | acceleration (m/s^2)     |
    | 14         | y-coordinate acceleration of the base         | -Inf | Inf | base_link                                   | free  | acceleration (m/s^2)     |
    | 15         | z-coordinate acceleration of the base         | -Inf | Inf | base_link                                   | free  | acceleration (m/s^2)     |
    """

    DEFAULT_XML_PATH = os.path.join(GYM_ASSETS_DIR, "orpheusxr", "orpheusxr.xml")

    metadata = {
        "render_modes": [
            "human",
            "rgb_array",
            "depth_array",
        ]
    }

    def __init__(
        self,
        xml_path: str = DEFAULT_XML_PATH,
        frame_skip: int = 5,
        velocity_controller_kp: float = 0.1,
        velocity_controller_ki: float = 0.01,
        velocity_controller_kd: float = 0.001,
        healthy_reward_weight: float = 1.0,
        forward_reward_weight: float = 1.0,
        acc_reward_weight: float = 3.0,
        acc_reward_max: float = 3.0,
        unhealthy_cost_weight: float = 0.0,
        acc_cost_weight: float = 0.5,
        acc_cost_max: float = 0.0,
        ctrl_cost_weight: float = 0.5,
        contact_cost_weight: float = 5e-4,
        interaction_cost_weight: float = 5e-4,
        work_cost_weight: float = 5e-4,
        healthy_angle_range: Tuple[float, float] = (-0.785, 0.785),
        ctrl_torque_range: Tuple[float, float] = (-1.0, 1.0),
        contact_force_range: Tuple[float, float] = (-1.0, 1.0),
        interaction_force_range: Tuple[float, float] = (-1.0, 1.0),
        terrain_height_range: Tuple[float, float] = (0.0, 10.0),
        reset_noise_scale: float = 0.1,
        constrained_action_sample_percent: float = 0.2,
        flat_spawn_radius: float = 5.0,
        velocity_limit: float = 20.0,
        velocity_ramp_step: float = 1.57,
        model_randomization_ratio: float = 0.5,
        last_success_init_ratio: float = 0.25,
        model_randomization_scales: Tuple[float, ...] = (0.3,) * 11,
        obs_random_noise_scales: Tuple[float, ...] = (
            0.00002,
            0.002,
            0.05,
            0.0006,
            0.02,
        ),
        non_zero_reset: bool = False,
        random_init: bool = False,
        random_terrain_reset: bool = False,
        random_model_init: bool = False,
        exclude_current_position_from_observation: bool = True,
        exclude_current_velocity_from_observation: bool = True,
        include_action_in_observation: bool = True,
        include_cfrc_ext_in_const: bool = True,
        include_cfrc_int_in_cost: bool = True,
        include_work_in_cost: bool = True,
        obs_add_random_noise: bool = False,
        **kwargs,
    ):
        utils.EzPickle.__init__(
            self,
            xml_path,
            frame_skip,
            velocity_controller_kp,
            velocity_controller_ki,
            velocity_controller_kd,
            healthy_reward_weight,
            forward_reward_weight,
            acc_reward_weight,
            acc_reward_max,
            unhealthy_cost_weight,
            acc_cost_weight,
            acc_cost_max,
            ctrl_cost_weight,
            contact_cost_weight,
            interaction_cost_weight,
            work_cost_weight,
            healthy_angle_range,
            ctrl_torque_range,
            contact_force_range,
            interaction_force_range,
            terrain_height_range,
            reset_noise_scale,
            constrained_action_sample_percent,
            flat_spawn_radius,
            velocity_limit,
            velocity_ramp_step,
            model_randomization_ratio,
            last_success_init_ratio,
            model_randomization_scales,
            obs_random_noise_scales,
            non_zero_reset,
            random_init,
            random_terrain_reset,
            random_model_init,
            exclude_current_position_from_observation,
            exclude_current_velocity_from_observation,
            include_action_in_observation,
            include_cfrc_ext_in_const,
            include_cfrc_int_in_cost,
            include_work_in_cost,
            obs_add_random_noise,
            **kwargs,
        )

        timestep = xml_timestep(xml_path)
        if timestep is not None:
            self.metadata["render_fps"] = 1 / (timestep * frame_skip)

        self._velocity_controller_kp = velocity_controller_kp
        self._velocity_controller_ki = velocity_controller_ki
        self._velocity_controller_kd = velocity_controller_kd

        self._healthy_reward_weight = healthy_reward_weight
        self._forward_reward_weight = forward_reward_weight
        self._acc_reward_weight = acc_reward_weight
        self._acc_reward_max = acc_reward_max
        self._unhealthy_cost_weight = unhealthy_cost_weight
        self._acc_cost_weight = acc_cost_weight
        self._acc_cost_max = acc_cost_max
        self._ctrl_cost_weight = ctrl_cost_weight
        self._contact_cost_weight = contact_cost_weight
        self._interaction_cost_weight = interaction_cost_weight
        self._work_cost_weight = work_cost_weight

        self._healthy_angle_range = healthy_angle_range
        self._ctrl_torque_range = ctrl_torque_range
        self._contact_force_range = contact_force_range
        self._interaction_force_range = interaction_force_range
        self._terrain_height_range = terrain_height_range
        self._reset_noise_scale = reset_noise_scale
        self._constrained_action_sample_percent = constrained_action_sample_percent
        self._flat_spawn_radius = flat_spawn_radius
        self._model_randomization_ratio = model_randomization_ratio
        self._last_success_init_ratio = last_success_init_ratio
        self._model_randomization_scales = model_randomization_scales
        self._obs_random_noise_scales = obs_random_noise_scales

        self._non_zero_reset = non_zero_reset
        self._random_init = random_init
        self._random_terrain_reset = random_terrain_reset
        self._random_model_init = random_model_init
        self._exclude_current_position_from_observation = (
            exclude_current_position_from_observation
        )
        self._exclude_current_velocity_from_observation = (
            exclude_current_velocity_from_observation
        )
        self._include_action_in_observation = include_action_in_observation
        self._include_cfrc_ext_in_const = include_cfrc_ext_in_const
        self._include_cfrc_int_in_cost = include_cfrc_int_in_cost
        self._include_work_in_cost = include_work_in_cost
        self._obs_add_random_noise = obs_add_random_noise

        self._obs_noise_idx = ["pos", "vel_base", "vel_wheels", "frc", "acc"]
        assert len(self._obs_noise_idx) == len(self._obs_random_noise_scales), (
            "Observation noise indexes length must match the scales parameter length."
        )
        self._model_rand_idx = [
            "w_timestep",
            "w_density",
            "w_viscosity",
            "w_gravity",
            "w_wind",
            "g_friction",
            "g_timeconst",
            "g_margin",
            "g_damping",
            "g_armature",
            "g_mass",
        ]
        assert len(self._model_rand_idx) == len(self._model_randomization_scales), (
            "Model randomization scale indexes length must match the scales parameter length."
        )

        num_obs = 16
        if not exclude_current_position_from_observation:
            num_obs += 2
        if not exclude_current_velocity_from_observation:
            num_obs += 3
        if include_action_in_observation:
            num_obs += 4
        observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(num_obs,), dtype=np.float64
        )

        mujoco_env.MujocoEnv.__init__(
            self,
            xml_path,
            frame_skip,
            observation_space=observation_space,
            # NOTE: Setting the lookat point doesn't appear to have any effect on the position.
            default_camera_config={"distance": 3 * self._terrain_height_range[1]},
            **kwargs,
        )
        self.last_success_qvel = self.init_qvel.copy()

        self._terrain_configured: bool = False

        # model randomization
        self._initial_timestep = self.frame_skip
        self._initial_medium_density = self.model.opt.density
        self._initial_medium_viscosity = self.model.opt.viscosity
        self._initial_gravity = self.model.opt.gravity.copy()
        self._initial_medium_wind = self.model.opt.wind.copy()
        self._initial_friction = self.model.geom_friction.copy()
        self._initial_solref_timeconst = self.model.geom_solref.copy()[:, 0]
        self._initial_margin = self.model.geom_margin.copy()
        self._initial_damping = self.model.dof_damping.copy()
        self._initial_armature = self.model.dof_armature.copy()
        self._initial_mass = self.model.body_mass.copy()

        self._qpos_start_idx = 0 + (2 * int(exclude_current_position_from_observation))
        # NOTE: Always exclude Z-coordinate of base, full quaternion orientation of base, and angular orientations of wheels.
        self._qpos_end_idx = 2
        self._qvel_start_idx = 0 + (3 * int(exclude_current_velocity_from_observation))
        # NOTE: Always exclude angular accelerations of base and accelerations of wheels.
        self._qacc_end_idx = 3
        self.observation_structure = {
            "qpos": self.data.qpos.flat[self._qpos_start_idx : self._qpos_end_idx].size
            + len(self.roll_pitch),
            "qvel": self.data.qvel.flat[self._qvel_start_idx :].size,
            "actuator_force": self.data.actuator_force.size,
            # "qacc": self.data.qacc.flat[: self._qacc_end_idx].size,
            "cacc": self.data.cacc[1][-self._qacc_end_idx :].size,
        }
        if include_action_in_observation:
            self.observation_structure["action"] = self.action_space.shape[0]
        assert num_obs == sum(v for _, v in self.observation_structure.items())

        self._velocity_ramp_step = velocity_ramp_step * np.ones(self.action_space.shape)
        self._velocity_controller_esum = np.zeros(self.action_space.shape)
        self._velocity_controller_elast = np.zeros(self.action_space.shape)
        self._velocity_limit: Union[np.ndarray, None] = (
            velocity_limit * np.ones(self.action_space.shape)
            if velocity_limit
            else None
        )
        self._velocity_controller_esum_saturation = (
            self._velocity_limit if self._velocity_limit is not None else np.inf
        )
        if self._velocity_limit is None:
            self.action_space = OrpheusUnboundedActionBox(
                self.action_space,  # type: ignore
                self._constrained_action_sample_percent,
            )
        else:
            self.action_space = OrpheusActionBox(
                self.action_space,  # type: ignore
                self._constrained_action_sample_percent,
            )

    @property
    def acceleration_reward(self) -> float:
        return np.clip(
            4.0 * self._acc_reward_weight
            - np.log(np.square(self.data.qacc.flat.copy()[-4:])).sum()
            * self._acc_cost_weight,
            -self._acc_cost_max,
            self._acc_reward_max,
        )

    @property
    def healthy_reward(self) -> float:
        return (
            self._healthy_reward_weight
            if self.is_healthy
            else -self._unhealthy_cost_weight
        )

    @property
    def control_cost(self) -> float:
        min_torque, max_torque = self._ctrl_torque_range
        return (
            np.square(
                np.clip(self.data.actuator_force.copy(), min_torque, max_torque)
            ).sum()
            * self._ctrl_cost_weight
        )

    @property
    def contact_cost(self) -> float:
        min_force, max_force = self._contact_force_range
        return (
            np.square(np.clip(self.data.cfrc_ext.copy(), min_force, max_force)).sum()
            * self._contact_cost_weight
        )

    @property
    def interaction_cost(self) -> float:
        min_force, max_force = self._interaction_force_range
        # NOTE: Only joint interactions with base.
        return (
            np.square(
                np.clip(self.data.cfrc_int.copy()[3:], min_force, max_force)
            ).sum()
            * self._interaction_cost_weight
        )

    def work_cost(self, last_wheel_angles: np.ndarray) -> float:
        return (
            np.square(
                self.data.qfrc_actuator.flat.copy()[6:].T
                @ (self.data.qpos.flat.copy()[-4:] - last_wheel_angles)
            )
            * self._work_cost_weight
        )

    @property
    def is_alive(self) -> bool:
        min_angle, max_angle = self._healthy_angle_range
        roll, pitch = self.roll_pitch
        return (min_angle <= roll <= max_angle) and (min_angle <= pitch <= max_angle)

    # TODO: can we safely assume torque and acceleration divergence will also depend on position?
    @property
    def is_healthy(self) -> bool:
        return bool(np.isfinite(self.state_vector()).all()) and self.is_alive

    @property
    def terminated(self) -> bool:
        return not self.is_healthy

    @property
    def truncated(self) -> bool:
        # NOTE: time limit is handled by the `TimeLimit` wrapper added during `make`
        return False

    @property
    def roll_pitch(self) -> Tuple[float, float]:
        roll, pitch, _ = (
            R.from_quat(self.data.qpos.flat.copy()[3:7], scalar_first=True)
            .as_euler("xyz", degrees=False)
            .tolist()
        )
        return (roll, pitch)

    @property
    def base_transform(self):
        T = np.eye(4)
        T[0:3, 0:3] = R.from_quat(
            self.data.qpos.flat.copy()[3:7], scalar_first=True
        ).as_matrix()
        T[0:3, 3] = self.data.qpos.flat.copy()[0:3]
        return T

    def model_rand_scale(self, parameter: str):
        return self._model_randomization_scales[self._model_rand_idx.index(parameter)]

    def obs_noise_scale(self, name: str):
        return self._obs_random_noise_scales[self._obs_noise_idx.index(name)]

    def velocity_ramp(self, action):
        if self._velocity_limit is not None:
            action = np.clip(action, -1.0, 1.0) * self._velocity_limit

        current_velocity = self.data.qvel.flat.copy()[-4:]
        diff = action - current_velocity
        increment = np.max(
            np.stack(
                [
                    -self._velocity_ramp_step,
                    np.min(np.stack([diff, self._velocity_ramp_step]), axis=0),
                ]
            ),
            axis=0,
        )
        action = current_velocity + increment

        if self._velocity_limit is not None:
            return np.clip(action / self._velocity_limit, -1.0, 1.0)
        return action

    def velocity_controller(self, action):
        if self._velocity_limit is not None:
            action = np.clip(action, -1.0, 1.0) * self._velocity_limit

        e = self.data.qvel.flat.copy()[-4:] - action

        self._velocity_controller_esum = np.clip(
            self._velocity_controller_esum + e,
            -self._velocity_controller_esum_saturation,
            self._velocity_controller_esum_saturation,
        )
        diff = (self._velocity_controller_elast - e) / (self.dt + 1e-6)
        self._velocity_controller_elast = e

        return -(
            (self._velocity_controller_kp * e)
            + (self._velocity_controller_ki * self._velocity_controller_esum)
            + (self._velocity_controller_kd * diff)
        )

    def step(self, action):  # type: ignore
        last_wheel_angles = self.data.qpos.flat.copy()[-4:]
        self.do_simulation(
            self.velocity_controller(self.velocity_ramp(action)), self.frame_skip
        )

        reward, info = self._get_rew(self.data.qvel.flat.copy()[0], last_wheel_angles)

        if self.render_mode == "human":
            self.render()

        return (
            self._get_obs(action),
            reward,
            self.terminated,
            self.truncated,
            info,
        )

    def _get_obs(self, action):
        position = self.data.qpos.flat.copy()[self._qpos_start_idx : self._qpos_end_idx]
        position = np.concatenate([position, self.roll_pitch])
        if self._obs_add_random_noise:
            position += self.np_random.normal(
                loc=0.0, scale=self.obs_noise_scale("pos"), size=position.shape
            )

        velocity = self.data.qvel.flat.copy()[self._qvel_start_idx :]
        if self._qvel_start_idx == 0:
            velocity[0:3] = self.base_transform[0:3, 0:3].T @ velocity[0:3]
        if self._obs_add_random_noise:
            velocity[:-4] += self.np_random.normal(
                loc=0.0,
                scale=self.obs_noise_scale("vel_base"),
                size=velocity[:-4].shape,
            )
            velocity[-4:] += self.np_random.normal(
                loc=0.0,
                scale=self.obs_noise_scale("vel_wheels"),
                size=velocity[-4:].shape,
            )

        # clamped ctrlrange before gearing
        torque = self.data.actuator_force.flat.copy()
        # full after gearing
        # exclude torques of base
        # torque = self.data.qfrc_actuator.flat.copy()[6:]
        if self._obs_add_random_noise:
            torque += self.np_random.normal(
                loc=0.0, scale=self.obs_noise_scale("frc"), size=torque.shape
            )

        # without external forces (gravity, ...) (Coriolis?, centripetal?)
        # acceleration = self.data.qacc.flat.copy()[: self._qacc_end_idx]
        # transform into body local frame
        # including external forces (gravity, ...) (Coriolis?, centripetal?)
        # base only and exclude angular accelerations
        acceleration = self.data.cacc.copy()[1][-self._qacc_end_idx :]
        acceleration = self.base_transform[0:3, 0:3].T @ acceleration
        if self._obs_add_random_noise:
            acceleration += self.np_random.normal(
                loc=0.0, scale=self.obs_noise_scale("acc"), size=acceleration.shape
            )

        # NOTE: We're not adding any noise to the observed action,
        # since it comes directly from the policy.

        if int(os.getenv("DEBUG", "0")) == 1:
            print(f"positions:      {[f'{p:.9f}' for p in position]}")
            print(f"velocities:     {[f'{v:.9f}' for v in velocity]}")
            print(f"torques:        {[f'{t:.9f}' for t in torque]}")
            print(f"accelerations:  {[f'{a:.9f}' for a in acceleration]}")
            if self._include_action_in_observation:
                print(f"action:         {[f'{a:.9f}' for a in action]}")
            print()

        if int(os.getenv("DEBUG", "0")) == 3:
            self.print_mujoco_data()

        if self._include_action_in_observation:
            return np.concatenate([position, velocity, torque, acceleration, action])
        return np.concatenate([position, velocity, torque, acceleration])

    def _get_rew(self, x_velocity: float, last_wheel_angles: np.ndarray):
        forward_reward = x_velocity * self._forward_reward_weight
        healthy_reward = self.healthy_reward
        acceleration_reward = self.acceleration_reward
        rewards = forward_reward + healthy_reward + acceleration_reward

        ctrl_cost = self.control_cost
        contact_cost = self.contact_cost
        interaction_cost = self.interaction_cost
        work_cost = self.work_cost(last_wheel_angles)
        costs = ctrl_cost
        if self._include_cfrc_ext_in_const:
            costs += contact_cost
        if self._include_cfrc_int_in_cost:
            costs += interaction_cost
        if self._include_work_in_cost:
            costs += work_cost

        reward = rewards - costs

        reward_info = {
            "reward_forward": forward_reward,
            "reward_survive": healthy_reward,
            "reward_acceleration": acceleration_reward,
            "reward_ctrl": -ctrl_cost,
            "reward_contact": -contact_cost,
            "reward_interaction": -interaction_cost,
            "reward_work": -work_cost,
            "reward_total": reward,
        }

        if int(os.getenv("DEBUG", "0")) == 2:
            info = {
                k: f"{v:.4f}" if isinstance(v, float) else v
                for k, v in reward_info.items()
            }
            print(f"{info=}\n")

        return reward, reward_info

    def reset_model(self):
        if self._random_model_init:
            self.randomize_model()

        if not self._terrain_configured or self._random_terrain_reset:
            self.reset_terrain()

        qpos = self.init_qpos.copy()
        qpos[2] += self._hfield_z_pos_offset
        qpos[3:7] = (
            R.from_quat(qpos[3:7], scalar_first=True)
            * R.from_quat(self._hfield_quat_offset, scalar_first=True)
        ).as_quat(scalar_first=True)
        if self.np_random.choice(
            [True, False],
            p=[self._last_success_init_ratio, 1.0 - self._last_success_init_ratio],
        ):
            qvel = self.last_success_qvel.copy()
        else:
            qvel = self.init_qvel.copy()
        if self._random_init:
            qpos += self.np_random.uniform(
                low=-self._reset_noise_scale,
                high=self._reset_noise_scale,
                size=self.model.nq,
            )
            qvel += self._reset_noise_scale * self.np_random.standard_normal(
                self.model.nv
            )

        # if self._non_zero_reset:
        #     reset_location = self._get_reset_location()
        #     qpos[:2] = reset_location

        self.set_state(qpos, qvel)

        return self._get_obs(np.zeros(self.action_space.shape))

    def reset_terrain(self):
        # create a random height field
        nrow = int(self.model.hfield_nrow.copy()[0])
        ncol = int(self.model.hfield_ncol.copy()[0])
        y_center = nrow // 2
        x_center = ncol // 2
        height = self.np_random.uniform(
            low=self._terrain_height_range[0], high=self._terrain_height_range[1]
        )
        feature_size = self.np_random.uniform(
            low=self._terrain_height_range[1], high=(min(nrow, ncol) / 10) + 1
        )
        field = gaussian_filter(
            self.np_random.standard_normal(size=(nrow, ncol)), sigma=feature_size
        ).astype(np.float32)
        # smoothly blend in the origin
        if self._flat_spawn_radius:
            y_idx, x_idx = np.ogrid[:nrow, :ncol]
            dist_field = np.sqrt((y_idx - y_center) ** 2 + (x_idx - x_center) ** 2)
            origin_taper = (dist_field - self._flat_spawn_radius) / max(
                feature_size, self._flat_spawn_radius
            )
            field *= 0.5 * (1.0 - np.cos(np.pi * np.clip(origin_taper, 0.0, 1.0)))
        # normalize to the range [0 1]
        field -= field.min()
        field /= field.max()
        self.model.hfield_size[0, 2] = height
        self.model.hfield_data = field.flat[:]

        # compute required position and orientation offsets at origin
        self._hfield_z_pos_offset: float = (
            field[y_center, x_center] * height
        ) + self.model.hfield_size[0, 3]
        # NOTE: Body sizes appear to be in reversed order: Z, Y, X
        x_sample_size = self.model.geom_size[1, 2]
        y_sample_size = self.model.geom_size[1, 1]
        x_sample_idx = int(x_sample_size * ncol / (2.0 * self.model.hfield_size[0, 0]))
        y_sample_idx = int(y_sample_size * nrow / (2.0 * self.model.hfield_size[0, 1]))
        self._hfield_quat_offset = R.from_euler(
            "yx",
            [
                -np.arctan(
                    (
                        field[y_center, x_center + x_sample_idx]
                        - field[y_center, x_center - x_sample_idx]
                    )
                    * height
                    / (2.0 * x_sample_size)
                ),
                np.arctan(
                    (
                        field[y_center + y_sample_idx, x_center]
                        - field[y_center - y_sample_idx, x_center]
                    )
                    * height
                    / (2.0 * y_sample_size)
                ),
            ],
        ).as_quat(scalar_first=True)
        self._terrain_configured = True
        if self.render_mode == "human" and self.mujoco_renderer.viewer is not None:
            import mujoco

            mujoco.mjr_uploadHField(self.model, self.mujoco_renderer.viewer.con, 0)

    def randomize_model(self):
        if self.np_random.choice(
            [True, False],
            p=[self._model_randomization_ratio, 1.0 - self._model_randomization_ratio],
        ):
            # TODO(timestep-randomization): decide if we should sample a constant timestep at reset
            # or randomly sample with exponential prob at each step
            self.frame_skip = self.np_random.integers(
                low=self._initial_timestep,
                high=int(
                    (1.0 + self.model_rand_scale("w_timestep")) * self._initial_timestep
                ),
                endpoint=True,
            )
            self.metadata["render_fps"] = 1 / self.dt
            self.model.opt.density = self.np_random.uniform(
                low=(1.0 - self.model_rand_scale("w_density"))
                * self._initial_medium_density,
                high=(1.0 + self.model_rand_scale("w_density"))
                * self._initial_medium_density,
            )
            self.model.opt.viscosity = self.np_random.uniform(
                low=(1.0 - self.model_rand_scale("w_viscosity"))
                * self._initial_medium_viscosity,
                high=(1.0 + self.model_rand_scale("w_viscosity"))
                * self._initial_medium_viscosity,
            )
            self.model.opt.gravity = self._initial_gravity + self.np_random.normal(
                loc=0.0,
                scale=self.model_rand_scale("w_gravity"),
                size=self.model.opt.gravity.shape,
            )
            # ignore wind in Z axis
            self.model.opt.wind[:2] = self._initial_medium_wind[
                :2
            ] + self.np_random.normal(
                loc=0.0,
                scale=self.model_rand_scale("w_wind"),
                size=self.model.opt.wind[:2].shape,
            )

            self.model.geom_friction = self.np_random.uniform(
                low=(1.0 - self.model_rand_scale("g_friction"))
                * self._initial_friction,
                high=(1.0 + self.model_rand_scale("g_friction"))
                * self._initial_friction,
                size=self.model.geom_friction.shape,
            )
            self.model.geom_solref[:, 0] = self.np_random.uniform(
                low=np.clip(
                    (1.0 - self.model_rand_scale("g_timeconst"))
                    * self._initial_solref_timeconst,
                    2.0 * self.model.opt.timestep,
                    None,
                ),
                high=(1.0 + self.model_rand_scale("g_timeconst"))
                * self._initial_solref_timeconst,
                size=self.model.geom_solref.shape[0],
            )
            self.model.geom_margin = self.np_random.uniform(
                low=-self.model_rand_scale("g_margin") * self.model.geom_solimp[:, 2],
                high=0.0,
                size=self.model.geom_margin.shape[0],
            )
            self.model.dof_damping = self.np_random.uniform(
                low=(1.0 - self.model_rand_scale("g_damping")) * self._initial_damping,
                high=(1.0 + self.model_rand_scale("g_damping")) * self._initial_damping,
                size=self.model.dof_damping.shape[0],
            )
            self.model.dof_armature = self.np_random.uniform(
                low=(1.0 - self.model_rand_scale("g_armature"))
                * self._initial_armature,
                high=(1.0 + self.model_rand_scale("g_armature"))
                * self._initial_armature,
                size=self.model.dof_armature.shape[0],
            )
            self.model.body_mass = self.np_random.uniform(
                low=(1.0 - self.model_rand_scale("g_mass")) * self._initial_mass,
                high=(1.0 + self.model_rand_scale("g_mass")) * self._initial_mass,
                size=self.model.body_mass.shape[0],
            )
        else:
            self.frame_skip = self._initial_timestep
            self.model.opt.density = self._initial_medium_density
            self.model.opt.viscosity = self._initial_medium_viscosity
            self.model.opt.gravity = self._initial_gravity
            self.model.opt.wind = self._initial_medium_wind
            self.model.geom_friction = self._initial_friction
            self.model.geom_solref[:, 0] = self._initial_solref_timeconst
            self.model.geom_margin = self._initial_margin
            self.model.dof_damping = self._initial_damping
            self.model.dof_armature = self._initial_armature
            self.model.body_mass = self._initial_mass

    def print_mujoco_data(self):
        # https://github.com/google-deepmind/mujoco/blob/85e9cff0c11cda8d962e13bffe127e088a9b3010/include/mujoco/mjdata.h#L480
        # https://github.com/google-deepmind/mujoco/blob/85e9cff0c11cda8d962e13bffe127e088a9b3010/include/mujoco/mjmodel.h

        # global properties
        # potential, kinetic energy
        print(f"{self.data.energy=}")

        # main inputs and outputs of the computation
        # state
        # position                                         (nq x 1)
        print(f"{self.data.qpos=}")
        # velocity                                         (nv x 1)
        print(f"{self.data.qvel=}")
        # actuator activation                              (na x 1)
        print(f"{self.data.act=}")

        # control
        # actuator activation                              (na x 1)
        print(f"{self.data.ctrl=}")
        # applied generalized force                        (nv x 1)
        print(f"{self.data.qfrc_applied=}")
        # applied Cartesian force/torque                   (nbody x 6)
        print(f"{self.data.xfrc_applied=}")

        # dynamics
        # acceleration                                     (nv x 1)
        print(f"{self.data.qacc=}")
        # time-derivative of actuator activation           (na x 1)
        print(f"{self.data.act_dot=}")

        # POSITION dependent
        # computed by mj_fwdPosition/mj_kinematics
        # Cartesian position of body frame                 (nbody x 3)
        print(f"{self.data.xpos=}")
        # Cartesian orientation of body frame              (nbody x 4)
        print(f"{self.data.xquat=}")

        # computed by mj_fwdPosition/mj_transmission
        # actuator lengths                                 (nu x 1)
        print(f"{self.data.actuator_length=}")
        # actuator moments                                 (nJmom x 1)
        print(f"{self.data.actuator_moment=}")

        # computed by mj_fwdPosition/mj_makeM
        # com-based composite inertia and mass             (nbody x 10)
        print(f"{self.data.crb=}")

        # POSITION, VELOCITY dependent
        # computed by mj_fwdVelocity
        # actuator velocities                              (nu x 1)
        print(f"{self.data.actuator_velocity=}")

        # computed by mj_fwdVelocity/mj_comVel
        # com-based velocity (rot:lin)                     (nbody x 6)
        print(f"{self.data.cvel=}")

        # computed by mj_fwdVelocity/mj_rne (without acceleration)
        # C(qpos,qvel)                                     (nv x 1)
        print(f"{self.data.qfrc_bias=}")

        # computed by mj_fwdVelocity/mj_passive
        # total passive force                              (nv x 1)
        print(f"{self.data.qfrc_passive=}")

        # POSITION, VELOCITY, CONTROL/ACCELERATION dependent
        # computed by mj_fwdActuation
        # actuator force in actuation space                (nu x 1)
        print(f"{self.data.actuator_force=}")
        # actuator force                                   (nv x 1)
        print(f"{self.data.qfrc_actuator=}")

        # computed by mj_fwdAcceleration
        # net unconstrained force                          (nv x 1)
        print(f"{self.data.qfrc_smooth=}")
        # unconstrained acceleration                       (nv x 1)
        print(f"{self.data.qacc_smooth=}")

        # computed by mj_fwdConstraint/mj_inverse
        # constraint force                                 (nv x 1)
        print(f"{self.data.qfrc_constraint}")

        # computed by mj_inverse
        # net external force; should equal:
        # qfrc_applied + J'*xfrc_applied + qfrc_actuator   (nv x 1)
        print(f"{self.data.qfrc_inverse}")

        # computed by mj_sensorAcc/mj_rnePostConstraint if needed; rotation:translation format
        # com-based acceleration                           (nbody x 6)
        print(f"{self.data.cacc=}")
        # com-based interaction force with parent          (nbody x 6)
        print(f"{self.data.cfrc_int=}")
        # com-based external force on body                 (nbody x 6)
        print(f"{self.data.cfrc_ext=}")

        # computed by mj_makeConstraint
        # frictionloss (friction)                          (nefc x 1)
        print(f"{self.data.efc_frictionloss=}")

        print()

    @property
    def position_xy(self):
        return self.data.qpos.flat.copy()[:2]

    @property
    def velocity(self):
        velocity = self.data.qvel.flat.copy()[:6]
        velocity[0:3] = self.base_transform[0:3, 0:3].T @ velocity[0:3]
        return velocity

    def update_success_data(self):
        self.last_success_qvel = self.data.qvel.copy()


@dataclass
class OrpheusLocomotionConfig:
    timestep: float = 0
    frameskip: int = 0
    velocity_controller_kp: float = 0
    velocity_controller_ki: float = 0
    velocity_controller_kd: float = 0
    healthy_reward_weight: float = 0
    forward_reward_weight: float = 0
    acc_reward_weight: float = 0
    acc_reward_max: float = 0
    unhealthy_cost_weight: float = 0
    acc_cost_weight: float = 0
    acc_cost_max: float = 0
    ctrl_cost_weight: float = 0
    contact_cost_weight: float = 0
    interaction_cost_weight: float = 0
    work_cost_weight: float = 0
    healthy_angle_range: Tuple[float, float] = (0, 0)
    ctrl_torque_range: Tuple[float, float] = (0, 0)
    contact_force_range: Tuple[float, float] = (0, 0)
    interaction_force_range: Tuple[float, float] = (0, 0)
    terrain_height_range: Tuple[float, float] = (0, 0)
    reset_noise_scale: float = 0
    constrained_action_sample_percent: float = 0
    flat_spawn_radius: float = 0
    velocity_limit: float = 0
    velocity_ramp_step: float = 0
    model_randomization_ratio: float = 0
    last_success_init_ratio: float = 0
    model_randomization_scales: Tuple[float, ...] = (0,)
    obs_random_noise_scales: Tuple[float, ...] = (0,)
    non_zero_reset: bool = False
    random_init: bool = False
    random_terrain_reset: bool = False
    random_model_init: bool = False
    exclude_current_position_from_observation: bool = False
    exclude_current_velocity_from_observation: bool = False
    include_action_in_observation: bool = False
    include_cfrc_ext_in_const: bool = False
    include_cfrc_int_in_cost: bool = False
    include_work_in_cost: bool = False
    obs_add_random_noise: bool = False
    goal_max_linear: float = 0
    goal_max_angular: float = 0
    goal_lower_bound: float = 0
    close_reward_max: float = 0
    goal_reward_weight: float = 0
    goal_reward_max: float = 0
    goal_cost_weight: float = 0
    step_cost_weight: float = 0
    goal_cost_max: float = 0
    goal_norm_close_limit: float = 0
    goal_norm_success_limit: float = 0
    goal_norm_min_value: float = 0
    steps_until_success: int = 0
    goal_random_noise_scale: float = 0
    curriculum_goals: int = 0
    max_episode_steps: int = 0
    goal_add_random_noise: bool = False
    sparse_reward: bool = False
    continuing_task: bool = False
    use_goal_curriculum: bool = False
    piecewise_linear_reward: bool = False
    use_goal_direction_in_observation: bool = False
    goal_mask: Tuple[bool, bool, bool, bool, bool, bool] = (
        False,
        False,
        False,
        False,
        False,
        False,
    )
    goal_curriculum_schedule: Tuple[float, float, float] = (0, 0, 0)
    model_randomization_idx: Tuple[str, ...] = ("",)
    obs_random_noise_idx: Tuple[str, ...] = ("",)


class OrpheusLocomotionEnv(goal_reaching_env.GoalReachingEnv, OrpheusEnv):  # type: ignore
    """Orpheus locomotion rewarded for goal-reaching."""

    BASE_ENV = OrpheusEnv

    def __init__(
        self,
        xml_path: str = BASE_ENV.DEFAULT_XML_PATH,
        frame_skip: int = 5,
        velocity_controller_kp: float = 0.1,
        velocity_controller_ki: float = 0.01,
        velocity_controller_kd: float = 0.001,
        healthy_reward_weight: float = 0.5,
        forward_reward_weight: float = 0.0,
        acc_reward_weight: float = 4.5,
        acc_reward_max: float = 5.0,
        unhealthy_cost_weight: float = 10.0,
        acc_cost_weight: float = 0.65,
        acc_cost_max: float = float("inf"),
        ctrl_cost_weight: float = 0.5,
        contact_cost_weight: float = 0.0025,
        interaction_cost_weight: float = 0.0025,
        work_cost_weight: float = 1e-5,
        healthy_angle_range: Tuple[float, float] = (-np.pi / 2.0, np.pi / 2.0),
        ctrl_torque_range: Tuple[float, float] = (-1.0, 1.0),
        contact_force_range: Tuple[float, float] = (-1.0, 1.0),
        interaction_force_range: Tuple[float, float] = (-1.0, 1.0),
        terrain_height_range: Tuple[float, float] = (0.0, 10.0),
        reset_noise_scale: float = 0.01,
        constrained_action_sample_percent: float = 0.0,
        flat_spawn_radius: float = 0.0,
        velocity_limit: float = 3.0 * 2.0 * np.pi,
        velocity_ramp_step: float = 5.0 * 2.0 * np.pi,
        model_randomization_ratio: float = 0.7,
        last_success_init_ratio: float = 0.05,
        model_randomization_scales: Tuple[float, ...] = (
            0.6,
            1.0,
            1.0,
            0.4,
            1.0,
            0.25,
            1.0,
            1.0,
            0.5,
            0.5,
            0.5,
        ),
        obs_random_noise_scales: Tuple[float, ...] = (
            0.00002,
            0.002,
            0.05,
            0.0006,
            0.02,
            0.005,
            0.002,
        ),
        non_zero_reset: bool = False,
        random_init: bool = False,
        random_terrain_reset: bool = False,
        random_model_init: bool = False,
        exclude_current_position_from_observation: bool = True,
        exclude_current_velocity_from_observation: bool = True,
        include_action_in_observation: bool = True,
        include_cfrc_ext_in_const: bool = True,
        include_cfrc_int_in_cost: bool = True,
        include_work_in_cost: bool = True,
        obs_add_random_noise: bool = False,
        goal_sampler=goal_reaching_env.differential_goal_sampler,
        curriculum_goal_sampler=goal_reaching_env.differential_curriculum_goal_sampler,
        goal_max_linear: float = 1.0,
        goal_max_angular: float = 2.0,
        goal_lower_bound: float = 0.1,
        close_reward_max: float = 4.0,
        goal_reward_weight: float = 1.4,
        goal_reward_max: float = 24.0,
        goal_cost_weight: float = 0.1,
        step_cost_weight: float = 1.03,
        goal_cost_max: float = float("inf"),
        goal_norm_close_limit: float = 0.2,
        goal_norm_success_limit: float = 0.05,
        goal_norm_min_value: float = 1e-32,
        steps_until_success: int = 5,
        goal_random_noise_scale: float = 0.01,
        curriculum_goals: int = 60,
        max_episode_steps: int = 100,
        goal_add_random_noise: bool = False,
        sparse_reward: bool = False,
        continuing_task: bool = False,
        use_goal_curriculum: bool = False,
        piecewise_linear_reward: bool = False,
        use_goal_direction_in_observation: bool = False,
        **kwargs,
    ):
        OrpheusEnv.__init__(
            self,
            xml_path=xml_path,
            frame_skip=frame_skip,
            velocity_controller_kp=velocity_controller_kp,
            velocity_controller_ki=velocity_controller_ki,
            velocity_controller_kd=velocity_controller_kd,
            healthy_reward_weight=healthy_reward_weight,
            forward_reward_weight=forward_reward_weight,
            acc_reward_weight=acc_reward_weight,
            acc_reward_max=acc_reward_max,
            unhealthy_cost_weight=unhealthy_cost_weight,
            acc_cost_weight=acc_cost_weight,
            acc_cost_max=acc_cost_max,
            ctrl_cost_weight=ctrl_cost_weight,
            contact_cost_weight=contact_cost_weight,
            interaction_cost_weight=interaction_cost_weight,
            work_cost_weight=work_cost_weight,
            healthy_angle_range=healthy_angle_range,
            ctrl_torque_range=ctrl_torque_range,
            contact_force_range=contact_force_range,
            interaction_force_range=interaction_force_range,
            terrain_height_range=terrain_height_range,
            reset_noise_scale=reset_noise_scale,
            constrained_action_sample_percent=constrained_action_sample_percent,
            flat_spawn_radius=flat_spawn_radius,
            velocity_limit=velocity_limit,
            velocity_ramp_step=velocity_ramp_step,
            model_randomization_ratio=model_randomization_ratio,
            last_success_init_ratio=last_success_init_ratio,
            model_randomization_scales=model_randomization_scales,
            obs_random_noise_scales=obs_random_noise_scales[:-2],
            non_zero_reset=non_zero_reset,
            random_init=random_init,
            random_terrain_reset=random_terrain_reset,
            random_model_init=random_model_init,
            exclude_current_position_from_observation=exclude_current_position_from_observation,
            exclude_current_velocity_from_observation=exclude_current_velocity_from_observation,
            include_action_in_observation=include_action_in_observation,
            include_cfrc_ext_in_const=include_cfrc_ext_in_const,
            include_cfrc_int_in_cost=include_cfrc_int_in_cost,
            include_work_in_cost=include_work_in_cost,
            obs_add_random_noise=obs_add_random_noise,
            **kwargs,
        )
        goal_reaching_env.GoalReachingEnv.__init__(
            self,
            goal_sampler,
            curriculum_goal_sampler,
            goal_max_linear=goal_max_linear,
            goal_max_angular=goal_max_angular,
            goal_lower_bound=goal_lower_bound,
            close_reward_max=close_reward_max,
            goal_reward_weight=goal_reward_weight,
            goal_reward_max=goal_reward_max,
            goal_cost_weight=goal_cost_weight,
            step_cost_weight=step_cost_weight,
            goal_cost_max=goal_cost_max,
            goal_norm_close_limit=goal_norm_close_limit,
            goal_norm_success_limit=goal_norm_success_limit,
            goal_norm_min_value=goal_norm_min_value,
            steps_until_success=steps_until_success,
            goal_random_noise_scale=goal_random_noise_scale,
            curriculum_goals=curriculum_goals,
            max_episode_steps=max_episode_steps,
            obs_random_noise_scales=obs_random_noise_scales[-2:],
            goal_add_random_noise=goal_add_random_noise,
            sparse_reward=sparse_reward,
            continuing_task=continuing_task,
            use_goal_curriculum=use_goal_curriculum,
            piecewise_linear_reward=piecewise_linear_reward,
            use_goal_direction_in_observation=use_goal_direction_in_observation,
            obs_add_random_noise=obs_add_random_noise,
        )

        self.cfg = OrpheusLocomotionConfig(
            timestep=self.model.opt.timestep,
            frameskip=frame_skip,
            velocity_controller_kp=velocity_controller_kp,
            velocity_controller_ki=velocity_controller_ki,
            velocity_controller_kd=velocity_controller_kd,
            healthy_reward_weight=healthy_reward_weight,
            forward_reward_weight=forward_reward_weight,
            acc_reward_weight=acc_reward_weight,
            acc_reward_max=acc_reward_max,
            unhealthy_cost_weight=unhealthy_cost_weight,
            acc_cost_weight=acc_cost_weight,
            acc_cost_max=acc_cost_max,
            ctrl_cost_weight=ctrl_cost_weight,
            contact_cost_weight=contact_cost_weight,
            interaction_cost_weight=interaction_cost_weight,
            work_cost_weight=work_cost_weight,
            healthy_angle_range=healthy_angle_range,
            ctrl_torque_range=ctrl_torque_range,
            contact_force_range=contact_force_range,
            interaction_force_range=interaction_force_range,
            terrain_height_range=terrain_height_range,
            reset_noise_scale=reset_noise_scale,
            constrained_action_sample_percent=constrained_action_sample_percent,
            flat_spawn_radius=flat_spawn_radius,
            velocity_limit=velocity_limit,
            velocity_ramp_step=velocity_ramp_step,
            model_randomization_ratio=model_randomization_ratio,
            last_success_init_ratio=last_success_init_ratio,
            model_randomization_scales=model_randomization_scales,
            obs_random_noise_scales=obs_random_noise_scales,
            non_zero_reset=non_zero_reset,
            random_init=random_init,
            random_terrain_reset=random_terrain_reset,
            random_model_init=random_model_init,
            exclude_current_position_from_observation=exclude_current_position_from_observation,
            exclude_current_velocity_from_observation=exclude_current_velocity_from_observation,
            include_action_in_observation=include_action_in_observation,
            include_cfrc_ext_in_const=include_cfrc_ext_in_const,
            include_cfrc_int_in_cost=include_cfrc_int_in_cost,
            include_work_in_cost=include_work_in_cost,
            obs_add_random_noise=obs_add_random_noise,
            goal_max_linear=goal_max_linear,
            goal_max_angular=goal_max_angular,
            goal_lower_bound=goal_lower_bound,
            close_reward_max=close_reward_max,
            goal_reward_weight=goal_reward_weight,
            goal_reward_max=goal_reward_max,
            goal_cost_weight=goal_cost_weight,
            step_cost_weight=step_cost_weight,
            goal_cost_max=goal_cost_max,
            goal_norm_close_limit=goal_norm_close_limit,
            goal_norm_success_limit=goal_norm_success_limit,
            goal_norm_min_value=goal_norm_min_value,
            steps_until_success=steps_until_success,
            goal_random_noise_scale=goal_random_noise_scale,
            curriculum_goals=curriculum_goals,
            max_episode_steps=max_episode_steps,
            goal_add_random_noise=goal_add_random_noise,
            sparse_reward=sparse_reward,
            continuing_task=continuing_task,
            use_goal_curriculum=use_goal_curriculum,
            piecewise_linear_reward=piecewise_linear_reward,
            use_goal_direction_in_observation=use_goal_direction_in_observation,
            goal_mask=tuple(self.goal_mask),  # type: ignore
            goal_curriculum_schedule=tuple(self.goal_curriculum_schedule),  # type: ignore
            model_randomization_idx=tuple(self._model_rand_idx),  # type: ignore
            obs_random_noise_idx=tuple(self._obs_noise_idx + self._goal_obs_noise_idx),  # type: ignore
        )
