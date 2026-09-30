import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import gymnasium as gym
from pathlib import Path

import diffusion_controller

sns.set_theme()


def rewards():
    axes = {
        "acceleration": (0, 0),
        "torque": (0, 1),
        "work": (0, 2),
        "goal": (1, 0),
        "step": (1, 1),
        "empty": (1, 2),
    }

    env = gym.make("OrpheusLocomotion-v0").unwrapped
    cfg = env.cfg
    vals = int(1e6)

    # plt.figure(figsize=(23, 13))
    fig, ax = plt.subplots(
        2, 3, figsize=[sz * 1.6 for sz in plt.rcParams["figure.figsize"]]
    )

    acc_max = 120.0
    acc = np.expand_dims(np.linspace(0, acc_max, vals), 0).repeat(4, 0)
    acc_rew_unclipped = 4.0 * cfg.acc_reward_weight - cfg.acc_cost_weight * np.log(
        np.square(acc)
    ).sum(axis=0)
    acc_rew = np.clip(acc_rew_unclipped, -cfg.acc_cost_max, cfg.acc_reward_max)
    ### alternative acceleration reward formulation with log of sums
    acc2 = np.expand_dims(np.linspace(0, acc_max, vals), 0).repeat(4, 0)
    acc2_rew_unclipped = 4.0 * 1.0 - 1.0 * np.log(np.square(acc2).sum(axis=0))
    acc2_rew = np.clip(acc2_rew_unclipped, -cfg.acc_cost_max, cfg.acc_reward_max)
    # ax[0].plot(acc.sum(axis=0), acc2_rew, color="r")
    ###
    # ax[0].plot(acc.sum(axis=0), acc_rew_unclipped, linestyle="--", color="b")
    ax[axes["acceleration"]].plot(acc.sum(axis=0), acc_rew, linewidth=linewidth)
    ax[axes["acceleration"]].set_title(
        "Acceleration\n" rf"$a_{{max}} = {acc_max:.0f}$", fontsize=fontsize
    )
    ax[axes["acceleration"]].set_xlabel(
        r"$|\sum_{4}{a}|$ [$\frac{rad}{s^2}$]", fontsize=fontsize
    )
    ax[axes["acceleration"]].set_ylabel("Reward/Cost [-]", fontsize=fontsize)

    ctrl = np.expand_dims(np.linspace(0, cfg.ctrl_torque_range[1], vals), 0).repeat(
        4, 0
    )
    ctrl_rew = cfg.ctrl_cost_weight * np.square(ctrl).sum(axis=0)
    ax[axes["torque"]].plot(ctrl.sum(axis=0), -ctrl_rew, linewidth=linewidth)
    ax[axes["torque"]].set_title(
        "Torque\n" rf"$\tilde\tau_{{max}} = {cfg.ctrl_torque_range[1]:.0f}$",
        fontsize=fontsize,
    )
    ax[axes["torque"]].set_xlabel(r"$|\sum_{4}{\tilde\tau}|$ [-]", fontsize=fontsize)
    # ax[axes["torque"]].set_ylabel("Reward/Cost [-]", fontsize=fontsize)

    ang_max = cfg.velocity_limit * env.unwrapped.dt
    wrk = np.expand_dims(
        np.linspace(0, env.model.actuator_gear[0, 0] * ang_max, vals), 0
    ).repeat(4, 0)
    wrk_rew = cfg.work_cost_weight * np.square(wrk.sum(axis=0))
    ax[axes["work"]].plot(wrk.sum(axis=0), -wrk_rew, linewidth=linewidth)
    ax[axes["work"]].set_title(
        "Work\n" rf"$W_{{max}} = {env.model.actuator_gear[0, 0] * ang_max:.0f}$",
        fontsize=fontsize,
    )
    ax[axes["work"]].set_xlabel(
        r"$|\sum_{4}{W}|$ [$N\cdot m\cdot rad$]", fontsize=fontsize
    )
    # ax[axes["work"]].set_ylabel("Reward/Cost [-]", fontsize=fontsize)

    step = np.linspace(0, cfg.max_episode_steps, vals)
    step_rew = cfg.step_cost_weight**step
    ax[axes["step"]].plot(step, -step_rew, linewidth=linewidth)
    ax[axes["step"]].set_title(
        "Goal Steps\n" rf"$max = {cfg.max_episode_steps:.0f}$", fontsize=fontsize
    )
    ax[axes["step"]].set_xlabel("Step [-]", fontsize=fontsize)
    # ax[axes["step"]].set_ylabel("Reward/Cost [-]", fontsize=fontsize)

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
    # ax[axes["goal"]].plot(goal[0], goal_rew1, color="r")
    ax[axes["goal"]].plot(goal[0], goal_rew, linewidth=linewidth)
    ax[axes["goal"]].set_title(
        "Goal Direction\n" r"$\Delta_{{max}} = 2$", fontsize=fontsize
    )
    ax[axes["goal"]].set_xlabel(
        r"$|\Delta v|$ [$\frac{m}{s}$] or $|\Delta\omega|$ [$\frac{rad}{s}$]",
        fontsize=fontsize,
    )
    ax[axes["goal"]].set_ylabel("Reward/Cost [-]", fontsize=fontsize)

    for x in ax.flat:
        x.grid(True, which="both", axis="both")
        x.minorticks_on()
        x.tick_params(axis="x", labelsize=fontsize)
        x.tick_params(axis="y", labelsize=fontsize)

    ax[axes["empty"]].set_axis_off()

    figure_file = Path("outputs", "ais", "images", f"reward_shapes.{file_format}")
    fig.tight_layout()
    fig.savefig(
        fname=figure_file.as_posix(),
        format=file_format,
        bbox_inches="tight",
        pad_inches=0.0,
    )


if __name__ == "__main__":
    linewidth: float = 4.0
    fontsize: int = 20
    file_format: str = "pdf"
    rewards()
    plt.show()
