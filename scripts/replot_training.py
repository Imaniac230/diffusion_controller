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
from omegaconf import OmegaConf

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
from ddiffpg.utils.common import GoalTracker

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
    fontsize_scale: float = 1.4  # coverage 1.4,
    fig_scale: float = 2.0  # coverage 2.0,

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


def main(args):
    cfg = OmegaConf.load(f"{args.path}/.hydra/config.yaml")
    cfg.artifact = f"{args.path}/models/model.pth"
    cfg.device = "cpu"
    cfg.env.goal_coverage_resolution = [101, 201]  # [201, 401]
    weights = torch.load(
        Path(diffusion_controller.LIB_PATH.parent.joinpath(cfg.artifact).as_posix()),
        map_location=torch.device(cfg.device),
    )
    goal_tracker = GoalTracker(
        limits=(cfg.env.goal_max_linear, cfg.env.goal_max_angular),
        resolution=cfg.env.goal_coverage_resolution,
    )
    goal_tracker.set_pretty_plot(plot_heatmap_pretty)
    goal_tracker.cov_mat = weights["coverage"][
        : cfg.env.goal_coverage_resolution[1], : cfg.env.goal_coverage_resolution[0]
    ]
    file_name = f"{args.path}/images/goal_coverage_map_5_replot_test."
    cover_img = goal_tracker.plot_heatmap_pretty(
        goal_tracker,
        goal_tracker.coverage_mat,
        vmax=1,
        file_name=file_name + file_format,
    )
    Image.fromarray(cover_img).save(file_name + "png")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--path", type=str, required=True)
    args = parser.parse_args()

    file_format: str = "pdf"
    linewidth: float = 2.0
    alpha: float = 0.2
    fontsize: float = 15.0
    markersize: float = 10
    scattersize: float = 1.0

    main(args)
