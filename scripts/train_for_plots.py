import hydra
import torch
import json
import datetime
import time
import dataclasses
import gymnasium as gym
import numpy as np
from itertools import count
from loguru import logger
from omegaconf import DictConfig
from PIL import Image
from pathlib import Path
from collections import deque
from copy import deepcopy

from ddiffpg.algo import alg_name_to_path
from ddiffpg.replay.simple_replay import ReplayBuffer
from ddiffpg.utils.common import (
    load_class_from_path,
    capture_keyboard_interrupt,
    Tracker,
)
from ddiffpg.utils.plot_util import plot_hierarchy
from ddiffpg.utils.torch_util import add_embedding
from ddiffpg.utils.stats import visualize

import diffusion_controller
from diffusion_controller.wrappers.env_wrapper import EnvWrapper
from diffusion_controller.utils.common import set_random_seed
from diffusion_controller.utils.model_util import load_model, save_model

import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.patches import Circle
from umap import UMAP
from matplotlib.ticker import EngFormatter

sns.set_theme()

colors = [
    "#808080",
    "#3cb44b",
    "#ffe119",
    "#4363d8",
    "#f58231",
    "#911eb4",
    "#46f0f0",
    "#f032e6",
    "#bcf60c",
    "#fabebe",
    "#008080",
    "#e6beff",
    "#9a6324",
    "#fffac8",
    "#800000",
    "#aaffc3",
    "#808000",
    "#ffd8b1",
    "#000075",
    "#ffffff",
    "#000000",
]


def plot_goals(
    desired, achieved, x_lim=None, y_lim=None, norm=None, steps=0, file_name: str = ""
):
    linewidth_scale: float = 0.5
    fontsize_scale: float = 1.8
    scattersize_scale: float = 1.0
    fig_scale: float = 1.0

    fig, ax = plt.subplots(
        figsize=[sz * fig_scale for sz in plt.rcParams["figure.figsize"]]
    )
    # compute limits
    if x_lim is not None:
        x_lim = (min(x_lim[0], min(achieved[:, 0])), max(x_lim[1], max(achieved[:, 0])))
        ax.set_xlim(x_lim)
    if y_lim is not None:
        y_lim = (min(y_lim[0], min(achieved[:, 1])), max(y_lim[1], max(achieved[:, 1])))
        ax.set_ylim(y_lim)
    if x_lim is not None and y_lim is not None:
        ax.set_aspect(
            (ax.get_xlim()[1] - ax.get_xlim()[0])
            / (ax.get_ylim()[1] - ax.get_ylim()[0]),
            "box",
        )
    # draw points
    ax.scatter(
        achieved[:, 0],
        achieved[:, 1],
        s=scattersize * scattersize_scale,
        color=colors[0],
    )
    # draw start and goal positions
    if norm is not None:
        ax.add_patch(
            Circle(
                (0, 0),
                norm,
                fill=False,
                ec="r",
                label="start",
                linewidth=linewidth * linewidth_scale,
            )
        )
        for d in desired[:-1]:
            ax.add_patch(
                Circle(
                    (d[0], d[1]),
                    norm,
                    fill=False,
                    ec="b",
                    linewidth=linewidth * linewidth_scale,
                )
            )
        ax.add_patch(
            Circle(
                (desired[-1, 0], desired[-1, 1]),
                norm,
                fill=False,
                ec="b",
                label="goal",
                linewidth=linewidth * linewidth_scale,
            )
        )
    else:
        ax.plot(0, 0, "ro", label="start")
        ax.plot(desired[:, 0], desired[:, 1], "bo", label="goal")
    # annotate axes
    ax.set_xlabel(
        r"$v_{x}$ [$\frac{\mathrm{m}}{\mathrm{s}}$]", fontsize=fontsize * fontsize_scale
    )
    ax.set_ylabel(
        r"$\omega_{z}$ [$\frac{\mathrm{rad}}{\mathrm{s}}$]",
        fontsize=fontsize * fontsize_scale,
    )
    ax.set_title(
        f"Steps: {EngFormatter(places=1).format_eng(steps)}",
        fontsize=fontsize * fontsize_scale,
    )
    ax.tick_params(axis="x", labelsize=fontsize * fontsize_scale)
    ax.tick_params(axis="y", labelsize=fontsize * fontsize_scale)
    leg = ax.legend(
        handlelength=0.5,
        borderpad=0.05,
        labelspacing=0.2,
        fontsize=fontsize * fontsize_scale * 0.75,
        columnspacing=0.2,
        handletextpad=0.2,
        # loc="upper left",
        # ncol=1,
        # bbox_to_anchor=(0.0, 0.5),
        # bbox_transform=fig.transFigure,
    )
    for leg_line in leg.get_patches():
        leg_line.set_linewidth(linewidth * linewidth_scale * 2.0)
    fig.tight_layout()
    if file_name:
        fig.savefig(
            fname=Path(file_name).as_posix(),
            format=file_format,
            bbox_inches="tight",
            pad_inches=0.0,
        )
    fig.canvas.draw()  # Draw the canvas, cache the renderer
    # image_flat = np.frombuffer(fig.canvas.tostring_rgb(), dtype='uint8')  # (H * W * 3,)
    image_flat = np.asarray(fig.canvas.renderer.buffer_rgba())[:, :, :3]  # (H * W * 3,)
    # reversed converts (W, H) from get_width_height to (H, W)
    image = image_flat.reshape(*reversed(fig.canvas.get_width_height()), 3)
    plt.close()
    return image


def plot_wheel_cluster(traj, clusters, approximate=False, file_name: str = ""):
    fontsize_scale: float = 1.2
    scattersize_scale: float = 1.0
    fig_scale: float = 1.5

    fig = plt.figure(figsize=[sz * fig_scale for sz in plt.rcParams["figure.figsize"]])
    ax_grid_shape = (6, 6)
    ax_left = plt.subplot2grid(ax_grid_shape, (0, 2), rowspan=2, colspan=2)
    ax_right = plt.subplot2grid(ax_grid_shape, (0, 4), rowspan=2, colspan=2)
    ax_front = plt.subplot2grid(ax_grid_shape, (0, 0), rowspan=2, colspan=2)
    ax_rear = plt.subplot2grid(ax_grid_shape, (2, 0), rowspan=2, colspan=2)
    if approximate:
        ax_umap = plt.subplot2grid(ax_grid_shape, (2, 2), rowspan=3, colspan=3)

    # draw current training clusters
    for i in range(len(clusters)):
        points = []
        for j in range(len(clusters[i])):
            points.append(traj[clusters[i][j]])
        if len(points) != 0:
            points = np.concatenate(points)
            ax_left.scatter(
                points[:, 2],
                points[:, 0],
                s=scattersize * scattersize_scale,
                color=colors[i],
            )
            ax_right.scatter(
                points[:, 3],
                points[:, 1],
                s=scattersize * scattersize_scale,
                color=colors[i],
            )
            ax_front.scatter(
                points[:, 1],
                points[:, 0],
                s=scattersize * scattersize_scale,
                color=colors[i],
            )
            ax_rear.scatter(
                points[:, 3],
                points[:, 2],
                s=scattersize * scattersize_scale,
                color=colors[i],
            )

    # draw independent UMAP clusters
    if approximate and (len(traj) != 0):
        features = np.concatenate(traj)
        embedding = UMAP(n_neighbors=30, random_state=None).fit_transform(features)
        ax_umap.scatter(
            embedding[:, 0], embedding[:, 1], s=scattersize * scattersize_scale
        )

    # annotate axes
    ax_left.set_title("Left Side", fontsize=fontsize * fontsize_scale)
    ax_left.set_xlabel(
        r"$\omega_{\text{rear}}$ [$\frac{\mathrm{rad}}{\mathrm{s}}$]",
        fontsize=fontsize * fontsize_scale,
    )
    ax_left.set_ylabel(
        r"$\omega_{\text{front}}$ [$\frac{\mathrm{rad}}{\mathrm{s}}$]",
        fontsize=fontsize * fontsize_scale,
    )
    ax_left.set_aspect("equal", "box")
    ax_right.set_title("Right Side", fontsize=fontsize * fontsize_scale)
    ax_right.set_xlabel(
        r"$\omega_{\text{rear}}$ [$\frac{\mathrm{rad}}{\mathrm{s}}$]",
        fontsize=fontsize * fontsize_scale,
    )
    ax_right.set_aspect("equal", "box")
    ax_front.set_title("Front Axle", fontsize=fontsize * fontsize_scale)
    ax_front.set_ylabel(
        r"$\omega_{\text{left}}$ [$\frac{\mathrm{rad}}{\mathrm{s}}$]",
        fontsize=fontsize * fontsize_scale,
    )
    ax_front.set_aspect("equal", "box")
    ax_rear.set_title("Rear Axle", fontsize=fontsize * fontsize_scale)
    ax_rear.set_xlabel(
        r"$\omega_{\text{right}}$ [$\frac{\mathrm{rad}}{\mathrm{s}}$]",
        fontsize=fontsize * fontsize_scale,
    )
    ax_rear.set_ylabel(
        r"$\omega_{\text{left}}$ [$\frac{\mathrm{rad}}{\mathrm{s}}$]",
        fontsize=fontsize * fontsize_scale,
    )
    ax_rear.set_aspect("equal", "box")
    if approximate:
        ax_umap.set_title("UMAP clusters", fontsize=fontsize * fontsize_scale)
        ax_umap.set_aspect("equal", "box")
    ax_left.tick_params(axis="x", labelsize=fontsize * fontsize_scale)
    ax_left.tick_params(axis="y", labelsize=fontsize * fontsize_scale)
    ax_right.tick_params(axis="x", labelsize=fontsize * fontsize_scale)
    ax_right.tick_params(axis="y", labelsize=fontsize * fontsize_scale)
    ax_front.tick_params(axis="x", labelsize=fontsize * fontsize_scale)
    ax_front.tick_params(axis="y", labelsize=fontsize * fontsize_scale)
    ax_rear.tick_params(axis="x", labelsize=fontsize * fontsize_scale)
    ax_rear.tick_params(axis="y", labelsize=fontsize * fontsize_scale)
    if approximate:
        ax_umap.tick_params(axis="x", labelsize=fontsize * fontsize_scale)
        ax_umap.tick_params(axis="y", labelsize=fontsize * fontsize_scale)
    fig.tight_layout(pad=0)

    if file_name:
        fig.savefig(
            fname=Path(file_name).as_posix(),
            format=file_format,
            bbox_inches="tight",
            pad_inches=0.0,
        )
    fig.canvas.draw()  # Draw the canvas, cache the renderer
    # image_flat = np.frombuffer(fig.canvas.tostring_rgb(), dtype='uint8')  # (H * W * 3,)
    image_flat = np.asarray(fig.canvas.renderer.buffer_rgba())[:, :, :3]  # (H * W * 3,)
    # reversed converts (W, H) from get_width_height to (H, W)
    image = image_flat.reshape(*reversed(fig.canvas.get_width_height()), 3)
    plt.close()
    return image


# NOTE: Additional setter method required in our ddifpg GoalTracker:
# def set_pretty_plot(self, plot_fn):
#     self.plot_heatmap_pretty = plot_fn
def plot_heatmap_pretty(
    self, in_mat: torch.Tensor, vmax: float = 100, file_name: str = ""
):
    fontsize_scale: float = 1.2
    fig_scale: float = 1.3

    fig, ax = plt.subplots(
        figsize=[sz * fig_scale for sz in plt.rcParams["figure.figsize"]]
    )
    mat = deepcopy(in_mat)
    with sns.axes_style("white"):
        ax = sns.heatmap(
            mat,
            vmax=vmax,
            square=True,
            cmap="Reds",
            linewidths=0,
            rasterized=True,
            cbar=vmax > 1,
        )
        xticks = np.arange(mat.shape[1], step=20)
        yticks = np.arange(mat.shape[0], step=20)
        ax.set_xticks(
            ticks=xticks,
            labels=[round(self.idx_to_goal_x(idx), ndigits=1) for idx in xticks],
        )
        ax.set_yticks(
            ticks=yticks,
            labels=[round(self.idx_to_goal_y(idx), ndigits=1) for idx in yticks],
        )
        ax.set_xlabel(
            r"$v_{x}$ [$\frac{\mathrm{m}}{\mathrm{s}}$]",
            fontsize=fontsize * fontsize_scale,
        )
        ax.set_ylabel(
            r"$\omega_{z}$ [$\frac{\mathrm{rad}}{\mathrm{s}}$]",
            fontsize=fontsize * fontsize_scale,
        )
        ax.tick_params(axis="x", labelsize=fontsize * fontsize_scale)
        ax.tick_params(axis="y", labelsize=fontsize * fontsize_scale)
        ax.figure.axes[-1].tick_params(axis="y", labelsize=fontsize * fontsize_scale)
        fig.tight_layout()
        if file_name:
            fig.savefig(
                fname=Path(file_name).as_posix(),
                format=file_format,
                bbox_inches="tight",
                pad_inches=0.0,
            )
        fig.canvas.draw()  # Draw the canvas, cache the renderer
        # image_flat = np.frombuffer(fig.canvas.tostring_rgb(), dtype='uint8')  # (H * W * 3,)
        image_flat = np.asarray(fig.canvas.renderer.buffer_rgba())[
            :, :, :3
        ]  # (H * W * 3,)
        # reversed converts (W, H) from get_width_height to (H, W)
        image = image_flat.reshape(*reversed(fig.canvas.get_width_height()), 3)
        plt.close()
    return image


def count_params(module, depth=1, non_embedding=True):
    def count():
        return {
            f"depth_{depth}": {
                f"{n}": sum(
                    0 if (non_embedding and n.endswith("wpe.weight")) else p.numel()
                    for n, p in m.named_parameters()
                )
                for n, m in module.named_children()
            }
        }

    if depth > 1:
        out = count()
        for m in module.children():
            out.update(count_params(m, depth=depth - 1))
        return out

    return count()


@hydra.main(
    config_path=diffusion_controller.LIB_PATH.joinpath("cfg").as_posix(),
    config_name="default",
)
def main(cfg: DictConfig):
    # torch.autograd.set_detect_anomaly(True)

    # TODO: finish proper checkpointing with all necessary states and buffers,
    # verify that continuing from a checkpoint produces the exact same results as a continuous training run of the same total length (if not finetuning)
    is_off_policy = cfg.algo.name != "PPO"
    is_multimodal_policy = cfg.algo.name in ["DDiffPG", "DTDiffPG"]
    is_transformer_policy = cfg.algo.name in ["DTDiffPG", "TDIPO"]
    set_random_seed(cfg)
    # capture_keyboard_interrupt()
    Path("models").mkdir(parents=True, exist_ok=True)
    Path("images").mkdir(parents=True, exist_ok=True)
    Path("stats").mkdir(parents=True, exist_ok=True)
    stats_file: str = "stats/stats.jsonl"
    time_file: str = "stats/time.txt"
    env_file: str = "stats/environment.json"
    start_time = time.time()
    with open(stats_file, "w") as f:
        f.write("")
    with open(time_file, "w") as f:
        f.write(f"train start: {datetime.datetime.now():%Y-%m-%d %H:%M:%S}\n")

    logger.info(f"Creating {cfg.num_envs} '{cfg.env.name}' environments.")
    from typing import List, Tuple

    def constant_goal_sampler(
        np_random,
        max_linear: float = 1.0,
        max_angular: float = 2.0,
        lower_bound: float = 0.1,
    ) -> Tuple[np.ndarray, List[bool]]:
        return (
            np.array([0.8, 0.4]),
            [True, False, False, False, False, True],
        )

    single_env = gym.make(
        cfg.env.name,
        # goal_sampler=constant_goal_sampler,
        sparse_reward=cfg.env.reward_type == "sparse",
        random_init=cfg.env.random_init,
        random_terrain_reset=cfg.env.random_terrain_reset,
        random_model_init=cfg.env.random_model_init,
        goal_add_random_noise=cfg.env.goal_add_random_noise,
        obs_add_random_noise=cfg.env.obs_add_random_noise,
        velocity_limit=cfg.env.velocity_limit,
        velocity_ramp_step=cfg.env.velocity_ramp_step,
        goal_max_linear=cfg.env.goal_max_linear,
        goal_max_angular=cfg.env.goal_max_angular,
        use_goal_direction_in_observation=cfg.env.use_goal_direction_in_observation,
    )
    # NOTE: Vector env will automatically call reset() on terminated or truncated to each single underlying env.
    env = EnvWrapper(
        gym.make_vec(
            cfg.env.name,
            # goal_sampler=constant_goal_sampler,
            sparse_reward=cfg.env.reward_type == "sparse",
            random_init=cfg.env.random_init,
            random_terrain_reset=cfg.env.random_terrain_reset,
            random_model_init=cfg.env.random_model_init,
            goal_add_random_noise=cfg.env.goal_add_random_noise,
            obs_add_random_noise=cfg.env.obs_add_random_noise,
            velocity_limit=cfg.env.velocity_limit,
            velocity_ramp_step=cfg.env.velocity_ramp_step,
            goal_max_linear=cfg.env.goal_max_linear,
            goal_max_angular=cfg.env.goal_max_angular,
            use_goal_direction_in_observation=cfg.env.use_goal_direction_in_observation,
            num_envs=cfg.num_envs,
        ),
        observation_history_len=cfg.observation_history_len,
        action_ema_beta=cfg.action_ema_beta,
        use_observation_history=cfg.use_obs_history,
        device=cfg.device,
        seed=cfg.seed,
    )
    eval_env = EnvWrapper(
        gym.make_vec(
            cfg.env.name,
            # goal_sampler=constant_goal_sampler,
            sparse_reward=cfg.env.reward_type == "sparse",
            random_init=cfg.env.random_init,
            random_terrain_reset=cfg.env.random_terrain_reset,
            random_model_init=cfg.env.random_model_init,
            goal_add_random_noise=cfg.env.goal_add_random_noise,
            obs_add_random_noise=cfg.env.obs_add_random_noise,
            velocity_limit=cfg.env.velocity_limit,
            velocity_ramp_step=cfg.env.velocity_ramp_step,
            goal_max_linear=cfg.env.goal_max_linear,
            goal_max_angular=cfg.env.goal_max_angular,
            use_goal_direction_in_observation=cfg.env.use_goal_direction_in_observation,
            continuing_task=False,
            use_goal_curriculum=False,
            num_envs=cfg.eval_num_envs,
        ),
        observation_history_len=cfg.observation_history_len,
        action_ema_beta=cfg.eval_action_ema_beta,
        use_observation_history=cfg.use_obs_history,
        eval_mode=True,
        device=cfg.device,
    )

    with open(env_file, "w") as f:
        json.dump(dataclasses.asdict(single_env.unwrapped.cfg), f, indent=2)

    algo_name = cfg.algo.name
    if "Agent" not in algo_name:
        algo_name = "Agent" + algo_name
    logger.info(f"Creating '{algo_name}' agent.")
    agent_class = load_class_from_path(algo_name, alg_name_to_path[algo_name])
    agent = agent_class(env=env, cfg=cfg)

    if cfg.artifact is not None:
        load_model(agent.actor, "actor", cfg)
        load_model(agent.critic, "critic", cfg)
        if cfg.algo.obs_norm:
            load_model(agent.obs_rms, "obs_rms", cfg)
        if is_multimodal_policy and cfg.algo.use_embedding:
            load_model(agent.embedder, "embedder", cfg)

    logger.info(f"params actor: {count_params(agent.actor, depth=1)}")
    logger.info(f"params critic: {count_params(agent.critic, depth=1)}")
    logger.info(f"params intrinsic: {count_params(agent.intrinsic.rnd_model, depth=1)}")
    if cfg.algo.obs_norm:
        logger.info(f"params obs_rms: {count_params(agent.obs_rms, depth=1)}")
    if is_multimodal_policy and cfg.algo.use_embedding:
        logger.info(f"params embedder: {count_params(agent.embedder, depth=1)}")

    global_steps = 0
    agent.reset_agent(seed=cfg.seed)
    ret_max = float("-inf")
    checkpoint_target: float = 10.0
    eval_episode: int = 0

    if is_off_policy and not is_multimodal_policy:
        memory = ReplayBuffer(
            capacity=int(cfg.algo.memory_size),
            obs_dim=agent.obs_dim,
            action_dim=agent.action_dim,
            obs_hist_dim=agent.obs_hist_dim,
            goal_obs_dim=agent.goal_obs_dim,
            horizon_len=cfg.algo.horizon_len,
            device=cfg.device,
        )

    logger.info(
        f"Exploring randomly for {cfg.algo.warm_up * (cfg.algo.horizon_len if is_transformer_policy else 1)} steps."
    )
    trajectory, steps = agent.explore_env(env, cfg.algo.warm_up, random=True)
    if is_off_policy and trajectory is not None:
        memory.add_to_buffer(trajectory)
    if is_multimodal_policy:
        agent.diffusion_buffer.update_cluster()
        agent.explore_embedding = agent.diffusion_buffer.embeddings[0]

    if is_transformer_policy:
        # sequence of batched actions of shape (B, action_dim)
        actions = deque([], maxlen=cfg.algo.target_horizon_len)

    eval_count, goal_count, cluster_count, hierarchy_count, unsuccess_count = (
        0,
        0,
        0,
        0,
        0,
    )
    agent.goal_tracker.set_pretty_plot(plot_heatmap_pretty)

    for iter_t in count():
        # evaluation
        if iter_t % cfg.eval_freq == 0:
            # update cluster
            if is_multimodal_policy:
                agent.diffusion_buffer.update_cluster()

            num_envs = cfg.eval_num_envs
            max_step = eval_env.max_episode_length
            actor = agent.actor
            normalizer = agent.obs_rms
            embedder = agent.embedder if is_multimodal_policy else None
            return_tracker = Tracker(num_envs)
            step_tracker = Tracker(num_envs)
            current_returns = torch.zeros(
                num_envs, dtype=torch.float32, device=cfg.device
            )
            current_lengths = torch.zeros(
                num_envs, dtype=torch.float32, device=cfg.device
            )
            desired_goals, achieved_goals = [], []
            obs, obs_hist = eval_env.reset(seed=cfg.seed + cfg.num_envs + eval_episode)
            eval_episode += 1
            desired_goals.append(obs["desired_goal"].cpu().numpy())
            achieved_goals.append(obs["achieved_goal"].cpu().numpy())
            obs = obs["observation"]
            if is_transformer_policy:
                actions.clear()
                # TODO(multi-env-horizon): a lot of this horizon and special action management code now has to be duplicated
                # around in multiple places, we should instead create a nice reusable helper module for that
                target_horizon_lens = (
                    torch.ones(num_envs).to(cfg.device) * cfg.algo.target_horizon_len
                )
                horizon_start_indices = torch.arange(num_envs, device=cfg.device)
            for _ in range(max_step):  # run an episode
                if is_transformer_policy:
                    target_horizon_start_indices = torch.where(
                        target_horizon_lens <= 0
                    )[0]
                    new_horizon_indices = torch.cat(
                        [target_horizon_start_indices, horizon_start_indices]
                    ).unique()
                    if len(new_horizon_indices) != 0:
                        actions_bcp = deepcopy(actions)
                        if cfg.algo.obs_norm:
                            action = actor(normalizer.normalize(obs), obs_hist)
                        else:
                            if is_multimodal_policy:
                                # add random embedding [zeros] and predicted mode embeddings
                                obs = add_embedding(
                                    obs,
                                    torch.zeros(
                                        cfg.algo.embedding_dim, device=obs.device
                                    ),
                                    p=agent.p,
                                    modes=embedder(obs)
                                    if cfg.algo.use_embedding
                                    and cfg.eval_use_learned_embedding
                                    else [],
                                )
                            action = actor(obs, obs_hist).detach()

                        # generate actions according to prediction type (as in diffusion_policy)
                        if cfg.algo.predict_only_future_actions:
                            # (B, T, action_dim) -> (T, B, action_dim)
                            actions.extend(action.transpose(0, 1))
                        else:
                            start = cfg.observation_history_len - 1
                            end = start + cfg.algo.target_horizon_len
                            # (B, T, action_dim) -> (T, B, action_dim)
                            actions.extend(action[:, start:end].transpose(0, 1))

                        # NOTE: We're generating new actions for envs, where a new horizon has started or a target horizon was depleted,
                        # but must still keep all previously predicted actions from envs, where any horizon is still valid.
                        inverse_indices = [
                            env_id
                            for env_id in range(num_envs)
                            if env_id not in new_horizon_indices
                        ]
                        if len(inverse_indices) != 0:
                            for t, a in enumerate(actions_bcp):
                                actions[t][inverse_indices, :] = a[inverse_indices, :]
                        target_horizon_lens[new_horizon_indices] = (
                            cfg.algo.target_horizon_len
                        )
                    assert len(actions) != 0
                    action = actions.popleft()
                    target_horizon_lens -= 1
                else:
                    if cfg.algo.obs_norm:
                        action = actor(normalizer.normalize(obs), obs_hist)
                    else:
                        if is_multimodal_policy:
                            # add random embedding [zeros] and predicted mode embeddings
                            obs = add_embedding(
                                obs,
                                torch.zeros(cfg.algo.embedding_dim, device=obs.device),
                                p=agent.p,
                                modes=embedder(obs)
                                if cfg.algo.use_embedding
                                and cfg.eval_use_learned_embedding
                                else [],
                            )
                        action = actor(obs, obs_hist).detach()
                next_obs, reward, done, next_obs_hist, _ = eval_env.step(action)
                desired_goals.append(next_obs["desired_goal"].cpu().numpy())
                achieved_goals.append(next_obs["achieved_goal"].cpu().numpy())
                next_obs = next_obs["observation"]
                current_returns += reward
                current_lengths += 1
                env_done_indices = torch.where(done)[0]
                if is_transformer_policy:
                    horizon_start_indices = env_done_indices
                return_tracker.update(current_returns[env_done_indices])
                step_tracker.update(current_lengths[env_done_indices])
                current_returns[env_done_indices] = 0
                current_lengths[env_done_indices] = 0
                obs = next_obs
                obs_hist = next_obs_hist

            ret_mean = return_tracker.mean()
            step_mean = step_tracker.mean()
            if ret_mean >= ret_max:
                ret_max = ret_mean

            if len(achieved_goals) != 0:
                file_name = f"images/eval_map_{eval_count}."
                img = plot_goals(
                    np.concatenate(desired_goals, axis=0),
                    np.concatenate(achieved_goals, axis=0),
                    x_lim=(-cfg.env.goal_max_linear, cfg.env.goal_max_linear),
                    y_lim=(-cfg.env.goal_max_angular, cfg.env.goal_max_angular),
                    norm=single_env.unwrapped._norm_success_limit,
                    steps=global_steps,
                    file_name=file_name + file_format,
                )
                Image.fromarray(img).save(file_name + "png")
                eval_count += 1

            if iter_t % (cfg.eval_freq * 5) == 0:
                file_name = f"images/goal_exploration_map_{goal_count}."
                explore_img = agent.goal_tracker.plot_heatmap_pretty(
                    agent.goal_tracker,
                    agent.goal_tracker.exploration_mat,
                    vmax=50,
                    file_name=file_name + file_format,
                )
                Image.fromarray(explore_img).save(file_name + "png")
                file_name = f"images/goal_coverage_map_{goal_count}."
                cover_img = agent.goal_tracker.plot_heatmap_pretty(
                    agent.goal_tracker,
                    agent.goal_tracker.coverage_mat,
                    vmax=1,
                    file_name=file_name + file_format,
                )
                Image.fromarray(cover_img).save(file_name + "png")
                goal_count += 1

                if is_multimodal_policy:
                    if agent.diffusion_buffer.plot is not None:
                        traj_list, clusters, Z = agent.diffusion_buffer.plot
                        file_name = f"images/cluster_{cluster_count}."
                        cluster_img = plot_wheel_cluster(
                            traj_list, clusters, True, file_name=file_name + file_format
                        )
                        # cluster_img = wandb.Image(cluster_img)
                        # wandb.log({'cluster': cluster_img})
                        Image.fromarray(cluster_img).save(file_name + "png")
                        cluster_count += 1
                        if Z is not None:
                            print("Hierarchy threshold:", 0.7 * max(Z[:, 2]))
                            hierarchy_img = plot_hierarchy(Z)
                            Image.fromarray(hierarchy_img).save(
                                f"images/hierarchy_{hierarchy_count}.png"
                            )
                            hierarchy_count += 1
                    if agent.diffusion_buffer.unsuccess_plot is not None:
                        traj_list, clusters = agent.diffusion_buffer.unsuccess_plot
                        file_name = f"images/unsuccess_cluster_{unsuccess_count}."
                        cluster_img = plot_wheel_cluster(
                            traj_list,
                            clusters,
                            False,
                            file_name=file_name + file_format,
                        )
                        # cluster_img = wandb.Image(cluster_img)
                        # wandb.log({'unsuccess_cluster': cluster_img})
                        Image.fromarray(cluster_img).save(file_name + "png")
                        unsuccess_count += 1

                    Q_dicts = []
                    for Q in agent.diffusion_buffer.Qs:
                        Q_dicts.append(Q["Q"].state_dict())
                else:
                    Q_dicts = agent.critic.state_dict()
                save_model(
                    path="models/model.pth",
                    actor=actor.state_dict(),
                    critic=Q_dicts,
                    rms=normalizer.get_states() if cfg.algo.obs_norm else None,
                    embedder=embedder.state_dict()
                    if is_multimodal_policy and cfg.algo.use_embedding
                    else None,
                    ret_max=f"{ret_mean}",
                    embedding=agent.diffusion_buffer.embeddings
                    if is_multimodal_policy
                    else None,
                    coverage=agent.goal_tracker.coverage_mat,
                )

            if (ret_mean - checkpoint_target) > 5:
                if is_multimodal_policy:
                    Q_dicts = []
                    for Q in agent.diffusion_buffer.Qs:
                        Q_dicts.append(Q["Q"].state_dict())
                else:
                    Q_dicts = agent.critic.state_dict()
                save_model(
                    path="models/model_best.pth",
                    actor=actor.state_dict(),
                    critic=Q_dicts,
                    rms=normalizer.get_states() if cfg.algo.obs_norm else None,
                    embedder=embedder.state_dict()
                    if is_multimodal_policy and cfg.algo.use_embedding
                    else None,
                    ret_max=f"{ret_mean}",
                    embedding=agent.diffusion_buffer.embeddings
                    if is_multimodal_policy
                    else None,
                    coverage=agent.goal_tracker.coverage_mat,
                )
                checkpoint_target = ret_mean

            eval_info = {
                "eval/return": ret_mean,
                "eval/episode_length": step_mean,
                "eval/successful_goals": eval_env.successful_goals.mean(),
                "global_steps": global_steps,
            }
            eval_info = {
                k: v.item() if hasattr(v, "item") else v for k, v in eval_info.items()
            }
            with open(stats_file, "a") as f:
                json.dump(eval_info, f)
                f.write("\n")
            eval_info = {
                k: f"{v:.4f}" if isinstance(v, float) else v
                for k, v in eval_info.items()
            }
            logger.info(f"{eval_info}")
            visualize(stats_file)

        if is_multimodal_policy:
            trajectory, steps = agent.explore_env(
                env,
                1 if is_transformer_policy else cfg.algo.horizon_len,
                random=False,
                total_steps=global_steps,
            )
        else:
            trajectory, steps = agent.explore_env(
                env,
                1 if is_transformer_policy else cfg.algo.horizon_len,
                random=False,
            )
        global_steps += steps

        agent.update_actor_lr(global_steps)

        if is_multimodal_policy:
            log_info = agent.update_net()
        elif is_off_policy:
            if trajectory is not None:
                memory.add_to_buffer(trajectory)
            log_info = agent.update_net(memory)
        else:
            log_info = agent.update_net(trajectory)

        if iter_t % cfg.log_freq == 0:
            log_info["train/successful_goals"] = env.successful_goals.mean()
            log_info["train/actor_lr"] = agent.actor_lr
            log_info["global_steps"] = global_steps
            log_info["total_time"] = time.time() - start_time
            log_info = {
                k: v.item() if hasattr(v, "item") else v for k, v in log_info.items()
            }
            with open(stats_file, "a") as f:
                json.dump(log_info, f)
                f.write("\n")
            log_info = {
                k: f"{v:.4f}" if isinstance(v, float) else v
                for k, v in log_info.items()
            }
            logger.info(f"{log_info}")

        if global_steps > cfg.max_step:
            break

    visualize(stats_file)
    total_time = time.time() - start_time
    with open(time_file, "a") as f:
        f.write(f"train end: {datetime.datetime.now():%Y-%m-%d %H:%M:%S}\n")
        f.write(f"total train time: {total_time / (60 * 60)} h ({total_time} s)\n")


if __name__ == "__main__":
    file_format: str = "pdf"
    linewidth: float = 2.0
    alpha: float = 0.2
    fontsize: float = 15.0
    markersize: float = 10
    scattersize: float = 1.0

    main()
