import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import gymnasium as gym

import diffusion_controller

sns.set_theme()


def rewards():
    env = gym.make("OrpheusLocomotion-v0").unwrapped
    cfg = env.cfg
    vals = int(1e6)

    plt.figure(figsize=(23, 13))

    plt.subplot(2, 3, 1)
    acc_max = 120.0
    acc = np.expand_dims(np.linspace(0, acc_max, vals), 0).repeat(4, 0)
    acc_rew_unclipped = 4.0 * cfg.acc_reward_weight - cfg.acc_cost_weight * np.log(
        np.square(acc)
    ).sum(axis=0)
    acc_rew = np.clip(acc_rew_unclipped, -cfg.acc_cost_max, cfg.acc_reward_max)
    # plt.plot(acc.sum(axis=0), acc_rew_unclipped, linestyle="--", color="b")
    plt.plot(acc.sum(axis=0), acc_rew, color="b")
    plt.title("acceleration")
    plt.grid(True, which="both", axis="both")
    plt.minorticks_on()
    plt.xlabel(r"$|\sum_{4}{a}|$ [$\frac{rad}{s^2}$]")
    plt.ylabel("cost/reward")

    plt.subplot(2, 3, 2)
    ctrl = np.expand_dims(np.linspace(0, cfg.ctrl_torque_range[1], vals), 0).repeat(
        4, 0
    )
    ctrl_rew = cfg.ctrl_cost_weight * np.square(ctrl).sum(axis=0)
    plt.plot(ctrl.sum(axis=0), -ctrl_rew, color="b")
    plt.title("torque")
    plt.grid(True, which="both", axis="both")
    plt.minorticks_on()
    plt.xlabel(r"$|\sum_{4}{\tau}|$ [-]")
    plt.ylabel("cost/reward")

    plt.subplot(2, 3, 3)
    ang_max = cfg.velocity_limit * env.unwrapped.dt
    wrk = np.expand_dims(
        np.linspace(0, env.model.actuator_gear[0, 0] * ang_max, vals), 0
    ).repeat(4, 0)
    wrk_rew = cfg.work_cost_weight * np.square(wrk.sum(axis=0))
    plt.plot(wrk.sum(axis=0), -wrk_rew, color="b")
    plt.title("work")
    plt.grid(True, which="both", axis="both")
    plt.minorticks_on()
    plt.xlabel(r"$|\sum_{4}{W}|$ [$N\cdot m\cdot rad$]")
    plt.ylabel("cost/reward")

    plt.subplot(2, 3, 4)
    step = np.linspace(0, cfg.max_episode_steps, vals)
    step_rew = cfg.step_cost_weight**step
    plt.plot(step, -step_rew, color="b")
    plt.title("goal steps")
    plt.grid(True, which="both", axis="both")
    plt.minorticks_on()
    plt.xlabel("step [-]")
    plt.ylabel("cost/reward")

    plt.subplot(2, 3, 5)
    goal = np.expand_dims(np.linspace(0, 2, vals), 0).repeat(2, 0)
    norm = np.linalg.norm(goal, axis=0)
    fail = norm > cfg.goal_norm_close_limit
    close = (norm <= cfg.goal_norm_close_limit) & (norm > cfg.goal_norm_success_limit)
    success = norm <= cfg.goal_norm_success_limit
    goal_rew1 = np.empty_like(norm)
    goal_rew1[fail] = -cfg.goal_cost_weight * norm[fail]
    goal_rew1[close] = cfg.close_reward_max * (1.0 - norm[close])
    goal_rew1[success] = cfg.goal_reward_max * (1.0 - norm[success])
    goal_rew_unclipped = -cfg.goal_reward_weight * np.log(
        np.clip(norm - cfg.goal_norm_success_limit, cfg.goal_norm_min_value, None)
    )
    goal_rew = np.clip(goal_rew_unclipped, -cfg.goal_cost_max, cfg.goal_reward_max)
    # plt.plot(goal[0], goal_rew_unclipped, linestyle="--", color="b")
    plt.plot(goal[0], goal_rew1, color="r")
    plt.plot(goal[0], goal_rew, color="b")
    plt.title("goal direction")
    plt.grid(True, which="both", axis="both")
    plt.minorticks_on()
    plt.xlabel(r"$|\delta v|$ [$\frac{m}{s}$] | $|\delta\omega|$ [$\frac{rad}{s}$]")
    plt.ylabel("cost/reward")

    plt.tight_layout()


if __name__ == "__main__":
    rewards()
    plt.show()
