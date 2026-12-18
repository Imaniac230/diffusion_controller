import numpy as np
import csv
import os
import pickle
import itertools
from pathlib import Path
from loguru import logger
from typing import List, Optional, Tuple, Dict
from copy import deepcopy
from scipy.interpolate import interp1d

from diffusion_controller import force_pip_installed_matplotlib

force_pip_installed_matplotlib()

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
import seaborn as sns

sns.set_theme()


def should_ignore(
    root_path: str, type_path: str, part_path: str, file_name: str
) -> bool:
    if (
        ("ignore" in root_path)
        or ("ignore" in type_path)
        or ("ignore" in part_path)
        or ("ignore" in file_name)
    ):
        return True
    if file_name == "floor_ccw_kinematics_2.csv":
        return True
    if file_name == "floor_ccw_kinematics_3.csv":
        return True
    if file_name == "floor_cw_kinematics_3.csv":
        return True
    if file_name == "autonomy_c_22.csv":
        return True
    if file_name == "autonomy_c_222.csv":
        return True
    if file_name == "autonomy_c_2222.csv":
        return True
    if ".mp4" in file_name:
        return True
    return False


def parse_experiment(root_path: str, data_file: str):
    data = {}
    paths = os.listdir(root_path)
    if data_file in paths:
        paths.remove(data_file)
    for type_path in paths:
        data[type_path] = {}
        for part_path in os.listdir(Path(root_path, type_path)):
            data[type_path][part_path] = {algo: [] for algo in controllers}
            for file_name in os.listdir(Path(root_path, type_path, part_path)):
                if should_ignore(root_path, type_path, part_path, file_name):
                    continue
                file_path = Path(root_path, type_path, part_path, file_name)
                d = np.genfromtxt(file_path, delimiter=",", skip_header=1)
                with open(file_path) as f:
                    topic_names = next(csv.reader(f, delimiter=","))
                assert d.shape[1] == len(topic_names)
                if int(os.getenv("DEBUG", "0")) == 1:
                    logger.info(f"{file_name}: {d.shape}")
                if (
                    ("dtdiffpg5xg" in file_name)
                    or ("dtdiffpgxg" in file_name)
                    or ("autonomy" in file_name)
                    or ("video" in file_name)
                ):
                    data[type_path][part_path][controllers[0]].append((topic_names, d))
                elif "dtdiffpg6xgd" in file_name:
                    data[type_path][part_path][controllers[1]].append((topic_names, d))
                elif "kinematics" in file_name:
                    data[type_path][part_path][controllers[2]].append((topic_names, d))
                else:
                    logger.error("Unknown data file !")
    return data


def parse_simulation_experiment(root_path: str, data_file: str):
    data = {}
    paths = os.listdir(root_path)
    if data_file in paths:
        paths.remove(data_file)
    for type_path in paths:
        data[type_path] = {}
        for part_path in os.listdir(Path(root_path, type_path)):
            data[type_path][part_path] = {algo: [] for algo in simulation_controllers}
            for file_name in os.listdir(Path(root_path, type_path, part_path)):
                if should_ignore(root_path, type_path, part_path, file_name):
                    continue
                file_path = Path(root_path, type_path, part_path, file_name)
                d = np.genfromtxt(file_path, delimiter=",", skip_header=1)
                with open(file_path) as f:
                    topic_names = next(csv.reader(f, delimiter=","))
                assert d.shape[1] == len(topic_names)
                if int(os.getenv("DEBUG", "0")) == 1:
                    logger.info(f"{file_name}: {d.shape}")
                if "dtdiffpgx" in file_name:
                    data[type_path][part_path][simulation_controllers[6]].append(
                        (topic_names, d)
                    )
                elif "dtdiffpga" in file_name:
                    data[type_path][part_path][simulation_controllers[5]].append(
                        (topic_names, d)
                    )
                elif "tdipox" in file_name:
                    data[type_path][part_path][simulation_controllers[4]].append(
                        (topic_names, d)
                    )
                elif "tdipoa" in file_name:
                    data[type_path][part_path][simulation_controllers[3]].append(
                        (topic_names, d)
                    )
                elif "ddiffpg" in file_name:
                    data[type_path][part_path][simulation_controllers[2]].append(
                        (topic_names, d)
                    )
                elif "dipo" in file_name:
                    data[type_path][part_path][simulation_controllers[1]].append(
                        (topic_names, d)
                    )
                elif "consistac" in file_name:
                    data[type_path][part_path][simulation_controllers[0]].append(
                        (topic_names, d)
                    )
                else:
                    logger.error("Unknown data file !")
    return data


def load_experiment(root_path: str, reload: bool = False, simulation: bool = False):
    data_file: str = f"{Path(root_path).parts[-1]}.pkl"
    if reload:
        logger.warning(
            "Reloading and parsing data from logs, this might take a while ..."
        )
        data = (
            parse_simulation_experiment(root_path, data_file)
            if simulation
            else parse_experiment(root_path, data_file)
        )
        with open(Path(root_path, data_file), "wb") as f:
            pickle.dump(data, f)
    else:
        with open(Path(root_path, data_file), "rb") as f:
            data = pickle.load(f)
    return data


def get_data(data, topic_name: str, part_name: str, icr_correction: bool = True):
    out = {}
    for t, d_list in data.items():
        if d_list:
            expected: int = 0
            if "small_grass_gradual_" in part_name:
                if len(d_list) != 2:
                    expected = 2
            elif ("simulation_" in part_name) or ("_video_" in part_name):
                if len(d_list) != 1:
                    expected = 1
            elif len(d_list) != 3:
                expected = 3
            if expected != 0:
                logger.warning(
                    f"{part_name}: {t} data contains {len(d_list)} repetitions, but we expect exactly {expected} !"
                )
        out[t] = []
        for topic_names, d in d_list:
            # for some experiments we didn't initialize the GPS localization package
            if topic_name not in topic_names:
                continue
            idx_data = topic_names.index(topic_name)
            idx_time = ~np.isnan(d[:, idx_data])
            x, y = d[idx_time, 0], d[idx_time, idx_data]
            if ("/gnss_velocity/ground" in topic_name) and ("backward" in part_name):
                y *= -1
            # NOTE: Our kinematics implementation does not apply ICR correction at the inverse kinematics
            # desired wheel speed calculation, but instead applies ICR compensation at odometry calculation.
            # That means that we were effectively tracking an angular velocity that was 1xICR smaller than
            # it should have really been, so we scale it up here.
            # NOTE: We can scale the raw wheel velocities the same way for in-place rotations, since we're
            # applying zero linear velocity, but this will NOT hold for the combined "circles" commands.
            if (
                icr_correction
                and (t == "kinematics")
                and (
                    ("/imu/angular_velocity/z" in topic_name)
                    or ("/odometry/local/twist/twist/angular/z" in topic_name)
                    or (
                        ("_wheel_joint/velocity" in topic_name)
                        and ("cw" in part_name)
                        and ("circle" not in part_name)
                    )
                )
            ):
                y *= icr_coefficient
            out[t].append((x, y))
    return out


def plot(
    ax,
    xy,
    color: str,
    label: str,
    linewidth: float,
    linestyle: str = "-",
    x_relative: bool = False,
    x_reference: Optional[np.ndarray] = None,
    zorder: Optional[int] = None,
):
    if x_relative and x_reference is not None:
        assert len(x_reference) == len(xy), (
            f"Length of XY data pair ({len(xy)}) and reference X ({len(x_reference)}) don't match !"
        )
    for i, (x, y) in enumerate(xy):
        if x_relative:
            if x_reference is not None:
                x -= x_reference[i]
            else:
                x -= x[0]
        ax.plot(
            x,
            y,
            label=label if i == 0 else "",
            linestyle=linestyle,
            color=color,
            linewidth=linewidth,
            zorder=zorder,
        )


def plot_hills(args):
    plot_scale: float = 3.0
    axes = {
        hill_parts[0]: (0, 0),
        hill_parts[1]: (0, 1),
        hill_parts[2]: (1, 0),
        hill_parts[3]: (1, 1),
    }
    fig, ax = [], []
    for _ in range(len(hill_types)):
        f, a = plt.subplots(
            2, 2, figsize=[sz * plot_scale for sz in plt.rcParams["figure.figsize"]]
        )
        fig.append(f)
        ax.append(a)

    for tp, d_type in load_experiment(args.path + "/hill/", args.reload).items():
        if tp not in hill_types:
            continue
        for pt, d in d_type.items():
            x_reference = {}
            linear_ground, linear_down = {}, {}
            for n, pairs in get_data(
                d, topic_names["linear_cmd"], pt, icr_correction
            ).items():
                x_reference[n] = [x[0] for x, _ in pairs]
                plot(
                    ax=ax[hill_types.index(tp)][axes[pt.replace(tp, "")]],
                    xy=pairs,
                    color=colors[n][1],
                    label=n + " cmd",
                    linewidth=linewidth,
                    x_relative=x_relative,
                )
            for n, pairs in get_data(
                d, topic_names["linear_ground"], pt, icr_correction
            ).items():
                linear_ground[n] = pairs
            for n, pairs in get_data(
                d, topic_names["linear_down"], pt, icr_correction
            ).items():
                linear_down[n] = pairs
            # for n, pairs in get_data(
            #     d, topic_names["linear_odom"], pt, icr_correction
            # ).items():
            #     plot(
            #         ax=ax[hill_types.index(tp)][axes[pt.replace(tp, "")]],
            #         xy=pairs,
            #         color=colors[n][0],
            #         label=n + " odom",
            #         linewidth=linewidth,
            #         linestyle="--",
            #         x_relative=x_relative,
            #         x_reference=x_reference[n],
            #     )
            for n in reversed(controllers):
                pairs = [
                    (g[0], np.sqrt((g[1] ** 2) + (d[1] ** 2)) * np.sign(g[1]))
                    for g, d in zip(linear_ground[n], linear_down[n])
                ]
                plot(
                    ax=ax[hill_types.index(tp)][axes[pt.replace(tp, "")]],
                    xy=pairs,
                    color=colors[n][0],
                    label=n + " true",
                    linewidth=linewidth,
                    x_relative=x_relative,
                    x_reference=x_reference[n],
                )

        fig[hill_types.index(tp)].suptitle(tp)

    for x in itertools.chain(*[x.flat for x in ax]):
        x.grid(True, which="both", axis="both")
        x.minorticks_on()
        x.legend()

    for x in ax:
        x[axes[hill_parts[0]]].set_title("Forward Up")
        x[axes[hill_parts[0]]].set_ylabel(r"$v_{x}$ [$\frac{m}{s}$]")
        x[axes[hill_parts[1]]].set_title("Backward Up")
        x[axes[hill_parts[2]]].set_title("Forward Down")
        x[axes[hill_parts[2]]].set_xlabel("Time [s]")
        x[axes[hill_parts[2]]].set_ylabel(r"$v_{x}$ [$\frac{m}{s}$]")
        x[axes[hill_parts[3]]].set_title("Backward Down")
        x[axes[hill_parts[3]]].set_xlabel("Time [s]")

    for i, f in enumerate(fig):
        figure_file = Path(args.path, "images", f"hills_{hill_types[i]}.{file_format}")
        f.tight_layout()
        f.savefig(
            fname=figure_file.as_posix(),
            format=file_format,
            bbox_inches="tight",
            pad_inches=0.0,
        )
        logger.info(f"saved to: {figure_file}")
    if not args.show:
        plt.close()


def plot_rotations(args):
    plot_scale: float = 2.0
    axes = {rotation_parts[0]: 0, rotation_parts[1]: 1}
    fig, ax = [], []
    for _ in range(len(rotation_types)):
        f, a = plt.subplots(
            2, 1, figsize=[sz * plot_scale for sz in plt.rcParams["figure.figsize"]]
        )
        fig.append(f)
        ax.append(a)

    for tp, d_type in load_experiment(args.path + "/rotation/", args.reload).items():
        if tp not in rotation_types:
            continue
        for pt, d in d_type.items():
            x_reference = {}
            for n, pairs in get_data(
                d, topic_names["angular_cmd"], pt, icr_correction
            ).items():
                x_reference[n] = [x[0] for x, _ in pairs]
                plot(
                    ax=ax[rotation_types.index(tp)][axes[pt.replace(tp, "")]],
                    xy=pairs,
                    color=colors[n][1],
                    label=n + " cmd",
                    linewidth=linewidth,
                    x_relative=x_relative,
                )
            for n, pairs in get_data(
                d, topic_names["angular_imu"], pt, icr_correction
            ).items():
                plot(
                    ax=ax[rotation_types.index(tp)][axes[pt.replace(tp, "")]],
                    xy=pairs,
                    color=colors[n][0],
                    label=n + " true",
                    linewidth=linewidth,
                    x_relative=x_relative,
                    x_reference=x_reference[n],
                )
            # for n, pairs in get_data(
            #     d, topic_names["angular_odom"], pt, icr_correction
            # ).items():
            #     plot(
            #         ax=ax[rotation_types.index(tp)][axes[pt.replace(tp, "")]],
            #         xy=pairs,
            #         color=colors[n][0],
            #         label=n + " odom",
            #         linewidth=linewidth,
            #         linestyle="--",
            #         x_relative=x_relative,
            #         x_reference=x_reference[n],
            #     )

        fig[rotation_types.index(tp)].suptitle(tp)

    for x in itertools.chain(*[x.flat for x in ax]):
        x.grid(True, which="both", axis="both")
        x.minorticks_on()
        x.legend()

    for x in ax:
        x[axes[rotation_parts[0]]].set_title("Clockwise")
        x[axes[rotation_parts[0]]].set_ylabel(r"$\omega_{z}$ [$\frac{rad}{s}$]")
        x[axes[rotation_parts[1]]].set_title("Counter-Clockwise")
        x[axes[rotation_parts[1]]].set_xlabel("Time [s]")
        x[axes[rotation_parts[1]]].set_ylabel(r"$\omega_{z}$ [$\frac{rad}{s}$]")

    for i, f in enumerate(fig):
        figure_file = Path(
            args.path, "images", f"rotations_{rotation_types[i]}.{file_format}"
        )
        f.tight_layout()
        f.savefig(
            fname=figure_file.as_posix(),
            format=file_format,
            bbox_inches="tight",
            pad_inches=0.0,
        )
        logger.info(f"saved to: {figure_file}")
    if not args.show:
        plt.close()


def plot_circles(args):
    plot_scale: float = 2.5
    axes = {
        circle_parts[0]: (0, 0),
        circle_parts[2]: (0, 1),
        circle_parts[1]: (1, 0),
        circle_parts[3]: (1, 1),
    }
    fig_a, ax_a, fig_l, ax_l = [], [], [], []
    for _ in range(len(circle_types)):
        f, a = plt.subplots(
            2, 2, figsize=[sz * plot_scale for sz in plt.rcParams["figure.figsize"]]
        )
        fig_a.append(f)
        ax_a.append(a)
        f, a = plt.subplots(
            2, 2, figsize=[sz * plot_scale for sz in plt.rcParams["figure.figsize"]]
        )
        fig_l.append(f)
        ax_l.append(a)

    for tp, d_type in load_experiment(args.path + "/circle/", args.reload).items():
        if tp not in circle_types:
            continue
        for pt, d in d_type.items():
            x_reference = {}
            linear_ground, linear_down = {}, {}
            for n, pairs in get_data(
                d, topic_names["linear_cmd"], pt, icr_correction
            ).items():
                x_reference[n] = [x[0] for x, _ in pairs]
                plot(
                    ax=ax_l[circle_types.index(tp)][axes[pt.replace(tp, "")]],
                    xy=pairs,
                    color=colors[n][1],
                    label=n + " cmd",
                    linewidth=linewidth,
                    x_relative=x_relative,
                )
            for n, pairs in get_data(
                d, topic_names["linear_ground"], pt, icr_correction
            ).items():
                linear_ground[n] = pairs
            for n, pairs in get_data(
                d, topic_names["linear_down"], pt, icr_correction
            ).items():
                linear_down[n] = pairs
            # for n, pairs in get_data(
            #     d, topic_names["linear_odom"], pt, icr_correction
            # ).items():
            #     plot(
            #         ax=ax_l[circle_types.index(tp)][axes[pt.replace(tp, "")]],
            #         xy=pairs,
            #         color=colors[n][0],
            #         label=n + " odom",
            #         linewidth=linewidth,
            #         linestyle="--",
            #         x_relative=x_relative,
            #         x_reference=x_reference[n],
            #     )
            for n in reversed(controllers):
                pairs = [
                    (g[0], np.sqrt((g[1] ** 2) + (d[1] ** 2)) * np.sign(g[1]))
                    for g, d in zip(linear_ground[n], linear_down[n])
                ]
                plot(
                    ax=ax_l[circle_types.index(tp)][axes[pt.replace(tp, "")]],
                    xy=pairs,
                    color=colors[n][0],
                    label=n + " true",
                    linewidth=linewidth,
                    x_relative=x_relative,
                    x_reference=x_reference[n],
                )

            x_reference = {}
            for n, pairs in get_data(
                d, topic_names["angular_cmd"], pt, icr_correction
            ).items():
                x_reference[n] = [x[0] for x, _ in pairs]
                plot(
                    ax=ax_a[circle_types.index(tp)][axes[pt.replace(tp, "")]],
                    xy=pairs,
                    color=colors[n][1],
                    label=n + " cmd",
                    linewidth=linewidth,
                    x_relative=x_relative,
                )
            for n, pairs in get_data(
                d, topic_names["angular_imu"], pt, icr_correction
            ).items():
                plot(
                    ax=ax_a[circle_types.index(tp)][axes[pt.replace(tp, "")]],
                    xy=pairs,
                    color=colors[n][0],
                    label=n + " true",
                    linewidth=linewidth,
                    x_relative=x_relative,
                    x_reference=x_reference[n],
                )
            # for n, pairs in get_data(
            #     d, topic_names["angular_odom"], pt, icr_correction
            # ).items():
            #     plot(
            #         ax=ax_a[circle_types.index(tp)][axes[pt.replace(tp, "")]],
            #         xy=pairs,
            #         color=colors[n][0],
            #         label=n + " odom",
            #         linewidth=linewidth,
            #         linestyle="--",
            #         x_relative=x_relative,
            #         x_reference=x_reference[n],
            #     )

        fig_l[circle_types.index(tp)].suptitle(tp)
        fig_a[circle_types.index(tp)].suptitle(tp)

    for x in itertools.chain(*[x.flat for x in ax_a + ax_l]):
        x.grid(True, which="both", axis="both")
        x.minorticks_on()
        x.legend()

    for x in ax_a + ax_l:
        x[axes[circle_parts[0]]].set_title("Clockwise Forward")
        x[axes[circle_parts[2]]].set_title("Counter-Clockwise Forward")
        x[axes[circle_parts[1]]].set_title("Clockwise Backward")
        x[axes[circle_parts[1]]].set_xlabel("Time [s]")
        x[axes[circle_parts[3]]].set_title("Counter-Clockwise Backward")
        x[axes[circle_parts[3]]].set_xlabel("Time [s]")
    for x in ax_a:
        x[axes[circle_parts[0]]].set_ylabel(r"$\omega_{z}$ [$\frac{rad}{s}$]")
        x[axes[circle_parts[1]]].set_ylabel(r"$\omega_{z}$ [$\frac{rad}{s}$]")
    for x in ax_l:
        x[axes[circle_parts[0]]].set_ylabel(r"$v_{x}$ [$\frac{m}{s}$]")
        x[axes[circle_parts[1]]].set_ylabel(r"$v_{x}$ [$\frac{m}{s}$]")

    types: List[str] = ["linear", "angular"]
    for i, fig in enumerate([fig_l, fig_a]):
        for j, f in enumerate(fig):
            figure_file = Path(
                args.path,
                "images",
                f"circles_{types[i]}_{circle_types[j]}.{file_format}",
            )
            f.tight_layout()
            f.savefig(
                fname=figure_file.as_posix(),
                format=file_format,
                bbox_inches="tight",
                pad_inches=0.0,
            )
            logger.info(f"saved to: {figure_file}")
    if not args.show:
        plt.close()


def extract_data(
    xy,
    is_reference: bool,
    x_reference=None,
    x_range=None,
    tail_offsets: Tuple[float, float] = (0, 0),
):
    if is_reference:
        x_reference, x_range = [], []
    xy_out = []
    for i, (x, y) in enumerate(xy):
        if is_reference:
            x_reference.append(x[0])
            x -= x[0]
            x = x[y != 0]
            y = y[y != 0]
            if len(y) == 0:
                logger.warning("No non-zero reference values found.")
                continue
            if int(os.getenv("DEBUG", "0")) == 2:
                plt.plot(x, y, color="grey")
            y = y[x >= x[0] + tail_offsets[0]]
            x = x[x >= x[0] + tail_offsets[0]]
            y = y[x <= x[-1] - tail_offsets[1]]
            x = x[x <= x[-1] - tail_offsets[1]]
            if len(x) <= 2:
                logger.error(
                    "Not enough data in extracted slice - offset intervals are too big."
                )
            x_range.append([x[0], x[-1]])
            if int(os.getenv("DEBUG", "0")) == 2:
                plt.plot(x, y, color="r")
        else:
            assert (x_reference is not None) and (x_range is not None), (
                "Data is not reference, but no external reference was provided !"
            )
            x -= x_reference[i]
            if int(os.getenv("DEBUG", "0")) == 2:
                plt.plot(x, y, color="grey")
            y = y[x >= x_range[i][0]]
            x = x[x >= x_range[i][0]]
            y = y[x <= x_range[i][1]]
            x = x[x <= x_range[i][1]]
            if int(os.getenv("DEBUG", "0")) == 2:
                plt.plot(x, y, color="b")
        xy_out.append((x, y))
    return (xy_out, (x_reference, x_range) if is_reference else None)


def process_data(command, actual, interpolation: str, part: str = ""):
    assert len(command) == len(actual)
    errors, biases = np.zeros(len(command)), np.zeros(len(command))
    for i in range(len(command)):
        xc, yc = command[i]
        xa, ya = actual[i]
        biases[i] = np.abs(np.mean(yc) - np.mean(ya))
        if len(yc) > len(ya):
            interp_func = interp1d(xa, ya, kind=interpolation, fill_value="extrapolate")
            ya = interp_func(xc)
            if int(os.getenv("DEBUG", "0")) == 2:
                plt.plot(xc, yc, color="r")
                plt.plot(xc, ya, color="b")
        else:
            interp_func = interp1d(xc, yc, kind=interpolation, fill_value="extrapolate")
            yc = interp_func(xa)
            if int(os.getenv("DEBUG", "0")) == 2:
                plt.plot(xa, yc, color="r")
                plt.plot(xa, ya, color="b")
        # MAE
        errors[i] = np.mean(np.abs(yc - ya))
        # RMSE
        # errors[i] = np.sqrt(np.mean((yc - ya) ** 2))
    # restore the direction sign
    # if ("_backward" in part) or ("_cw" in part):
    #     errors *= -1
    #     biases *= -1
    return errors, biases


def plot_hills_stats(args):
    fontsize_scale: float = 1.1
    linewidth_scale: float = 1.3
    plot_scale: float = 1.6
    ax_up, ax_dn = 0, 1
    fig, ax = [], []
    for _ in range(2):
        f, x = plt.subplots(
            3,  # fake axes for plot scaling
            len(hill_types),
            figsize=[sz * plot_scale for sz in plt.rcParams["figure.figsize"]],
        )
        fig.append(f)
        ax.append(x)
    for x in itertools.chain(*[x[1:].flat for x in ax]):
        x.set_axis_off()

    for tp, d_type in load_experiment(args.path + "/hill/", args.reload).items():
        if tp not in hill_types:
            continue
        diffs = {}
        for pt, d in d_type.items():
            if pt.replace(tp, "") not in hill_parts:
                continue
            cmd, actual = {}, {}
            linear_ground, linear_down = {}, {}
            if int(os.getenv("DEBUG", "0")) == 2:
                plt.figure(f"debug_{pt}")
            for n, pairs in get_data(
                d, topic_names["linear_cmd"], pt, icr_correction
            ).items():
                cmd[n] = extract_data(
                    pairs,
                    is_reference=True,
                    tail_offsets=hill_offsets[tp][pt.replace(tp, "")],
                )
            for n, pairs in get_data(
                d, topic_names["linear_ground"], pt, icr_correction
            ).items():
                linear_ground[n] = extract_data(
                    pairs,
                    is_reference=False,
                    x_reference=cmd[n][1][0],
                    x_range=cmd[n][1][1],
                )
            for n, pairs in get_data(
                d, topic_names["linear_down"], pt, icr_correction
            ).items():
                linear_down[n] = extract_data(
                    pairs,
                    is_reference=False,
                    x_reference=cmd[n][1][0],
                    x_range=cmd[n][1][1],
                )
            actual = {
                algo: [
                    (g[0], np.sqrt((g[1] ** 2) + (d[1] ** 2)) * np.sign(g[1]))
                    for g, d in zip(linear_ground[algo][0], linear_down[algo][0])
                ]
                for algo in controllers
            }
            diff = {
                pt.replace(tp, ""): {
                    algo: process_data(cmd[algo][0], actual[algo], interpolation, pt)
                    if args.split
                    else np.mean(
                        process_data(cmd[algo][0], actual[algo], interpolation, pt),
                        axis=-1,
                        keepdims=True,
                    )
                    for algo in controllers
                }
            }
            if tp in diffs:
                diffs[tp].update(diff)
            else:
                diffs[tp] = diff

        for direction, xtick in zip(hill_parts, hill_part_positions):
            if direction in diffs[tp]:
                for controller in controllers:
                    y = diffs[tp][direction][controller]
                    x = xtick + algo_offsets[controller]
                    if not args.split:
                        ax[ax_dn if "_down" in direction else ax_up][
                            0, hill_types.index(tp)
                        ].plot(
                            [x, x],
                            y,
                            marker="",
                            color=colors[controller][0],
                            linestyle=":",
                            linewidth=linewidth * linewidth_scale,
                        )
                    ax[ax_dn if "_down" in direction else ax_up][
                        0, hill_types.index(tp)
                    ].scatter(
                        [x] * len(y[0]),
                        y[0],
                        marker=stats_marker[0],
                        color=colors[controller][0],
                        s=stats_markersize[0],
                        linewidths=stats_markerwidth[0],
                    )
                    ax[ax_dn if "_down" in direction else ax_up][
                        0, hill_types.index(tp)
                    ].scatter(
                        [x] * len(y[1]),
                        y[1],
                        marker=stats_marker[1],
                        color=colors[controller][0],
                        s=stats_markersize[1],
                        linewidths=stats_markerwidth[1],
                    )
        for x in ax:
            x[0, hill_types.index(tp)].set_title(
                hill_names[hill_types.index(tp)], fontsize=fontsize * fontsize_scale
            )

    fig[ax_up].suptitle("Hill Climbing", fontsize=fontsize * fontsize_scale)
    fig[ax_dn].suptitle("Hill Descending", fontsize=fontsize * fontsize_scale)
    for x in itertools.chain(*[x.flat for x in ax]):
        x.grid(True, which="both", axis="y")
        x.grid(True, which="major", axis="x")
        x.minorticks_on()
        x.tick_params(axis="x", labelsize=fontsize * fontsize_scale)
        x.tick_params(axis="y", labelsize=fontsize * fontsize_scale)
        x.set_xticks(hill_part_positions[: len(hill_labels)])
        x.set_xticklabels(hill_labels)
        if args.split:
            x.set_ylim([0.0, 0.33])
        else:
            x.set_ylim([0.0, 0.29])  # 0.4 with goal_dir
    for x in ax:
        x[0, 0].set_ylabel(
            r"$v_{x}$ Absolute Error [$\frac{\mathrm{m}}{\mathrm{s}}$]",
            fontsize=fontsize * fontsize_scale,
        )
    legend = [
        Line2D(
            [0],
            [0],
            marker="o",
            color=colors[controller][0],
            linestyle="",
            label=controller_labels[controllers.index(controller)],
        )
        for controller in controllers
    ]
    legend += [
        Line2D(
            [0],
            [0],
            marker=marker,
            color="gray",
            linestyle="",
            markeredgewidth=stats_markerwidth[stats_marker.index(marker)],
            markersize=10,
            label=stats_marker_labels[stats_marker.index(marker)],
        )
        for marker in stats_marker
    ]
    for x in ax:
        x[0, -1].legend(
            handles=legend,
            handlelength=0.5,
            borderpad=0.05,
            labelspacing=0.2,
            fontsize=fontsize * fontsize_scale * 0.75,
            columnspacing=0.2,
            handletextpad=0.2,
            # loc="upper center",
            # ncol=1,
            # bbox_to_anchor=(0.5, 0.0),
            # bbox_transform=fig.transFigure,
        )

    dirs: List[str] = ["up", "down"]
    for i, f in enumerate(fig):
        figure_file = Path(args.path, "images", f"hills_{dirs[i]}_stats.{file_format}")
        f.tight_layout()
        f.savefig(
            fname=figure_file.as_posix(),
            format=file_format,
            bbox_inches="tight",
            pad_inches=0.0,
        )
        logger.info(f"saved to: {figure_file}")
    if not args.show:
        plt.close()


def plot_rotations_stats(args):
    fontsize_scale: float = 1.1
    linewidth_scale: float = 1.3
    plot_scale: float = 1.8
    fig, ax = plt.subplots(
        3,  # fake axes for plot scaling
        len(rotation_types),
        figsize=[sz * plot_scale for sz in plt.rcParams["figure.figsize"]],
    )
    for x in ax[1:].flat:
        x.set_axis_off()

    for tp, d_type in load_experiment(args.path + "/rotation/", args.reload).items():
        if tp not in rotation_types:
            continue
        diffs = {}
        for pt, d in d_type.items():
            if pt.replace(tp, "") not in rotation_parts:
                continue
            cmd, actual = {}, {}
            if int(os.getenv("DEBUG", "0")) == 2:
                plt.figure(f"debug_{pt}")
            for n, pairs in get_data(
                d, topic_names["angular_cmd"], pt, icr_correction
            ).items():
                cmd[n] = extract_data(
                    pairs,
                    is_reference=True,
                    tail_offsets=rotation_offsets[tp][pt.replace(tp, "")],
                )
            for n, pairs in get_data(
                d, topic_names["angular_imu"], pt, icr_correction
            ).items():
                actual[n] = extract_data(
                    pairs,
                    is_reference=False,
                    x_reference=cmd[n][1][0],
                    x_range=cmd[n][1][1],
                )
            diff = {
                pt.replace(tp, ""): {
                    algo: process_data(cmd[algo][0], actual[algo][0], interpolation, pt)
                    if args.split
                    else np.mean(
                        process_data(cmd[algo][0], actual[algo][0], interpolation, pt),
                        axis=-1,
                        keepdims=True,
                    )
                    for algo in controllers
                }
            }
            if tp in diffs:
                diffs[tp].update(diff)
            else:
                diffs[tp] = diff

        for direction, xtick in zip(rotation_parts, rotation_part_positions):
            if direction in diffs[tp]:
                for controller in controllers:
                    y = diffs[tp][direction][controller]
                    x = xtick + algo_offsets[controller]
                    if not args.split:
                        ax[0, rotation_types.index(tp)].plot(
                            [x, x],
                            y,
                            marker="",
                            color=colors[controller][0],
                            linestyle=":",
                            linewidth=linewidth * linewidth_scale,
                        )
                    ax[0, rotation_types.index(tp)].scatter(
                        [x] * len(y[0]),
                        y[0],
                        marker=stats_marker[0],
                        color=colors[controller][0],
                        s=stats_markersize[0],
                        linewidths=stats_markerwidth[0],
                    )
                    ax[0, rotation_types.index(tp)].scatter(
                        [x] * len(y[1]),
                        y[1],
                        marker=stats_marker[1],
                        color=colors[controller][0],
                        s=stats_markersize[1],
                        linewidths=stats_markerwidth[1],
                    )
        ax[0, rotation_types.index(tp)].set_title(
            rotation_names[rotation_types.index(tp)], fontsize=fontsize * fontsize_scale
        )

    fig.suptitle("In-place Rotations", fontsize=fontsize * fontsize_scale)
    for x in ax.flat:
        x.grid(True, which="both", axis="y")
        x.grid(True, which="major", axis="x")
        x.minorticks_on()
        x.tick_params(axis="x", labelsize=fontsize * fontsize_scale)
        x.tick_params(axis="y", labelsize=fontsize * fontsize_scale)
        x.set_xticks(rotation_part_positions[: len(rotation_labels)])
        x.set_xticklabels(rotation_labels)
        if args.split:
            x.set_ylim([0.0, 0.46])
        else:
            x.set_ylim([0.0, 0.4])
    ax[0, 0].set_ylabel(
        r"$\omega_{z}$ Absolute Error [$\frac{\mathrm{rad}}{\mathrm{s}}$]",
        fontsize=fontsize * fontsize_scale,
    )
    legend = [
        Line2D(
            [0],
            [0],
            marker="o",
            color=colors[controller][0],
            linestyle="",
            label=controller_labels[controllers.index(controller)],
        )
        for controller in controllers
    ]
    legend += [
        Line2D(
            [0],
            [0],
            marker=marker,
            color="gray",
            linestyle="",
            markeredgewidth=stats_markerwidth[stats_marker.index(marker)],
            markersize=10,
            label=stats_marker_labels[stats_marker.index(marker)],
        )
        for marker in stats_marker
    ]
    ax[0, -1].legend(
        handles=legend,
        handlelength=0.5,
        borderpad=0.05,
        labelspacing=0.2,
        fontsize=fontsize * fontsize_scale * 0.7,
        columnspacing=0.2,
        handletextpad=0.2,
        # loc="upper center",
        # ncol=1,
        # bbox_to_anchor=(0.5, 0.0),
        # bbox_transform=fig.transFigure,
    )

    figure_file = Path(args.path, "images", f"rotations_stats.{file_format}")
    fig.tight_layout()
    fig.savefig(
        fname=figure_file.as_posix(),
        format=file_format,
        bbox_inches="tight",
        pad_inches=0.0,
    )
    logger.info(f"saved to: {figure_file}")
    if not args.show:
        plt.close()


def plot_circles_stats(args):
    fontsize_scale: float = 1.1
    linewidth_scale: float = 1.3
    plot_scale: float = 1.2
    ax_linear, ax_angular = 0, 1
    fig, ax = plt.subplots(
        2,
        len(circle_types),
        figsize=[sz * plot_scale for sz in plt.rcParams["figure.figsize"]],
    )

    for tp, d_type in load_experiment(args.path + "/circle/", args.reload).items():
        if tp not in circle_types:
            continue
        diffs_linear, diffs_angular = {}, {}
        for pt, d in d_type.items():
            if pt.replace(tp, "") not in circle_parts:
                continue
            cmd_linear, actual_linear = {}, {}
            linear_ground, linear_down = {}, {}
            cmd_angular, actual_angular = {}, {}
            if int(os.getenv("DEBUG", "0")) == 2:
                plt.figure(f"debug_{pt}")
            for n, pairs in get_data(
                d, topic_names["linear_cmd"], pt, icr_correction
            ).items():
                cmd_linear[n] = extract_data(
                    pairs,
                    is_reference=True,
                    tail_offsets=circle_offsets[tp][pt.replace(tp, "")],
                )
            for n, pairs in get_data(
                d, topic_names["linear_ground"], pt, icr_correction
            ).items():
                linear_ground[n] = extract_data(
                    pairs,
                    is_reference=False,
                    x_reference=cmd_linear[n][1][0],
                    x_range=cmd_linear[n][1][1],
                )
            for n, pairs in get_data(
                d, topic_names["linear_down"], pt, icr_correction
            ).items():
                linear_down[n] = extract_data(
                    pairs,
                    is_reference=False,
                    x_reference=cmd_linear[n][1][0],
                    x_range=cmd_linear[n][1][1],
                )
            actual_linear = {
                algo: [
                    (g[0], np.sqrt((g[1] ** 2) + (d[1] ** 2)) * np.sign(g[1]))
                    for g, d in zip(linear_ground[algo][0], linear_down[algo][0])
                ]
                for algo in controllers
            }
            diff = {
                pt.replace(tp, ""): {
                    algo: np.mean(
                        process_data(
                            cmd_linear[algo][0],
                            actual_linear[algo],
                            interpolation,
                            pt.replace("_cw", ""),
                        ),
                        axis=-1,
                        keepdims=True,
                    )
                    for algo in controllers
                }
            }
            if tp in diffs_linear:
                diffs_linear[tp].update(diff)
            else:
                diffs_linear[tp] = diff
            for n, pairs in get_data(
                d, topic_names["angular_cmd"], pt, icr_correction
            ).items():
                cmd_angular[n] = extract_data(
                    pairs,
                    is_reference=True,
                    tail_offsets=circle_offsets[tp][pt.replace(tp, "")],
                )
            for n, pairs in get_data(
                d, topic_names["angular_imu"], pt, icr_correction
            ).items():
                actual_angular[n] = extract_data(
                    pairs,
                    is_reference=False,
                    x_reference=cmd_angular[n][1][0],
                    x_range=cmd_angular[n][1][1],
                )
            diff = {
                pt.replace(tp, ""): {
                    algo: np.mean(
                        process_data(
                            cmd_angular[algo][0],
                            actual_angular[algo][0],
                            interpolation,
                            pt.replace("_backward", ""),
                        ),
                        axis=-1,
                        keepdims=True,
                    )
                    for algo in controllers
                }
            }
            if tp in diffs_angular:
                diffs_angular[tp].update(diff)
            else:
                diffs_angular[tp] = diff

        for direction, xtick in zip(circle_parts, circle_part_positions):
            if direction in diffs_linear[tp]:
                for controller in controllers:
                    y = diffs_linear[tp][direction][controller]
                    x = xtick + algo_offsets[controller]
                    ax[ax_linear, circle_types.index(tp)].plot(
                        [x, x],
                        y,
                        marker="",
                        color=colors[controller][0],
                        linestyle=":",
                        linewidth=linewidth * linewidth_scale,
                    )
                    ax[ax_linear, circle_types.index(tp)].scatter(
                        x,
                        y[0],
                        marker=stats_marker[0],
                        color=colors[controller][0],
                        s=stats_markersize[0],
                        linewidths=stats_markerwidth[0],
                    )
                    ax[ax_linear, circle_types.index(tp)].scatter(
                        x,
                        y[1],
                        marker=stats_marker[1],
                        color=colors[controller][0],
                        s=stats_markersize[1],
                        linewidths=stats_markerwidth[1],
                    )
            if direction in diffs_angular[tp]:
                for controller in controllers:
                    y = diffs_angular[tp][direction][controller]
                    x = xtick + algo_offsets[controller]
                    ax[ax_angular, circle_types.index(tp)].plot(
                        [x, x],
                        y,
                        marker="",
                        color=colors[controller][0],
                        linestyle=":",
                        linewidth=linewidth * linewidth_scale,
                    )
                    ax[ax_angular, circle_types.index(tp)].scatter(
                        x,
                        y[0],
                        marker=stats_marker[0],
                        color=colors[controller][0],
                        s=stats_markersize[0],
                        linewidths=stats_markerwidth[0],
                    )
                    ax[ax_angular, circle_types.index(tp)].scatter(
                        x,
                        y[1],
                        marker=stats_marker[1],
                        color=colors[controller][0],
                        s=stats_markersize[1],
                        linewidths=stats_markerwidth[1],
                    )
        ax[ax_linear, circle_types.index(tp)].set_title(
            circle_names[circle_types.index(tp)], fontsize=fontsize * fontsize_scale
        )
        ax[ax_angular, circle_types.index(tp)].set_title(
            circle_names[circle_types.index(tp)], fontsize=fontsize * fontsize_scale
        )

    fig.suptitle("Circles", fontsize=fontsize * fontsize_scale)
    for x in ax.flat:
        x.grid(True, which="both", axis="y")
        x.grid(True, which="major", axis="x")
        x.minorticks_on()
        x.tick_params(axis="x", labelsize=fontsize * fontsize_scale)
        x.tick_params(axis="y", labelsize=fontsize * fontsize_scale)
        x.set_xticks(circle_part_positions[: len(circle_labels)])
        x.set_xticklabels(circle_labels)
        x.set_ylim([0.0, 0.5])
    ax[ax_linear, 0].set_ylabel(
        r"$v_{x}$ Absolute Error [$\frac{m}{s}$]",
        fontsize=fontsize * fontsize_scale,
    )
    ax[ax_angular, 0].set_ylabel(
        r"$\omega_{z}$ Absolute Error [$\frac{rad}{s}$]",
        fontsize=fontsize * fontsize_scale,
    )
    legend = [
        Line2D(
            [0],
            [0],
            marker="o",
            color=colors[controller][0],
            linestyle="",
            label=controller_labels[controllers.index(controller)],
        )
        for controller in controllers
    ]
    legend += [
        Line2D(
            [0],
            [0],
            marker=marker,
            color="gray",
            linestyle="",
            markeredgewidth=stats_markerwidth[stats_marker.index(marker)],
            markersize=10,
            label=stats_marker_labels[stats_marker.index(marker)],
        )
        for marker in stats_marker
    ]
    ax[0, -1].legend(
        handles=legend,
        handlelength=0.5,
        borderpad=0.05,
        labelspacing=0.2,
        fontsize=fontsize * fontsize_scale * 0.75,
        columnspacing=0.2,
        handletextpad=0.2,
        # loc="upper center",
        # ncol=1,
        # bbox_to_anchor=(0.5, 0.0),
        # bbox_transform=fig.transFigure,
    )

    figure_file = Path(args.path, "images", f"circles_stats.{file_format}")
    fig.tight_layout()
    fig.savefig(
        fname=figure_file.as_posix(),
        format=file_format,
        bbox_inches="tight",
        pad_inches=0.0,
    )
    logger.info(f"saved to: {figure_file}")
    if not args.show:
        plt.close()


def plot_hills_wheels(args):
    plot_scale: float = 3.0
    axes = {
        hill_parts[0]: ((0, 0), (0, 1), (1, 0), (1, 1)),
        hill_parts[1]: ((0, 2), (0, 3), (1, 2), (1, 3)),
        hill_parts[2]: ((2, 0), (2, 1), (3, 0), (3, 1)),
        hill_parts[3]: ((2, 2), (2, 3), (3, 2), (3, 3)),
    }
    fig, ax = [], []
    for _ in range(len(hill_types)):
        f, a = plt.subplots(
            4, 4, figsize=[sz * plot_scale for sz in plt.rcParams["figure.figsize"]]
        )
        fig.append(f)
        ax.append(a)

    for tp, d_type in load_experiment(args.path + "/hill/", args.reload).items():
        if tp not in hill_types:
            continue
        for pt, d in d_type.items():
            cmd = {}
            velocity, current = {}, {}
            for n, pairs in get_data(
                d, topic_names["linear_cmd"], pt, icr_correction
            ).items():
                cmd[n] = extract_data(
                    pairs,
                    is_reference=True,
                    tail_offsets=hill_offsets[tp][pt.replace(tp, "")],
                )
            for i, wheel in enumerate(["fl", "fr", "rl", "rr"]):
                for n, pairs in get_data(
                    d, topic_names[f"wheel_{wheel}_velocity"], pt, icr_correction
                ).items():
                    velocity[n + wheel], _ = extract_data(
                        pairs,
                        is_reference=False,
                        x_reference=cmd[n][1][0],
                        x_range=cmd[n][1][1],
                    )
                    plot(
                        ax=ax[hill_types.index(tp)][axes[pt.replace(tp, "")][i]],
                        xy=velocity[n + wheel],
                        color=colors[n][0],
                        label=n + " " + wheel,
                        linewidth=linewidth,
                        x_relative=False,
                    )
                for n, pairs in get_data(
                    d, topic_names[f"wheel_{wheel}_current"], pt, icr_correction
                ).items():
                    current[n + wheel], _ = extract_data(
                        pairs,
                        is_reference=False,
                        x_reference=cmd[n][1][0],
                        x_range=cmd[n][1][1],
                    )
                    # plot(
                    #     ax=ax[hill_types.index(tp)][axes[pt.replace(tp, "")][i]],
                    #     xy=current[n],
                    #     color=colors[n][0],
                    #     label=n + " " + wheel,
                    #     linewidth=linewidth,
                    #     x_relative=False,
                    # )
            energy = {"kinematics": [], "agent_goal": []}
            for controller, e in energy.items():
                for wheel in ["fl", "fr", "rl", "rr"]:
                    e_wheel = []
                    for c, v in zip(
                        current[controller + wheel], velocity[controller + wheel]
                    ):
                        (xc, yc), (xv, yv) = c, v
                        power = (K_t_motor * yc * yv) + (1.5 * (yc**2) * R_motor)
                        e_wheel.append(np.trapezoid(power, x=xc))
                    e.append(np.mean(e_wheel))
            ratio: float = np.sum(energy["agent_goal"]) / np.sum(energy["kinematics"])

        fig[hill_types.index(tp)].suptitle(tp)

    for x in itertools.chain(*[x.flat for x in ax]):
        x.grid(True, which="both", axis="both")
        x.minorticks_on()
        x.legend()

    for x in ax:
        x[axes[hill_parts[0]][0]].set_title("Forward Up")
        x[axes[hill_parts[0]][0]].set_ylabel(r"$\omega$ [$\frac{rad}{s}$]")
        x[axes[hill_parts[0]][2]].set_ylabel(r"$\omega$ [$\frac{rad}{s}$]")
        x[axes[hill_parts[1]][0]].set_title("Backward Up")
        x[axes[hill_parts[2]][0]].set_title("Forward Down")
        x[axes[hill_parts[2]][2]].set_xlabel("Time [s]")
        x[axes[hill_parts[2]][3]].set_xlabel("Time [s]")
        x[axes[hill_parts[2]][0]].set_ylabel(r"$\omega$ [$\frac{rad}{s}$]")
        x[axes[hill_parts[2]][2]].set_ylabel(r"$\omega$ [$\frac{rad}{s}$]")
        x[axes[hill_parts[3]][0]].set_title("Backward Down")
        x[axes[hill_parts[3]][2]].set_xlabel("Time [s]")
        x[axes[hill_parts[3]][3]].set_xlabel("Time [s]")

    for i, f in enumerate(fig):
        figure_file = Path(
            args.path, "images", f"hills_{hill_types[i]}_wheels.{file_format}"
        )
        f.tight_layout()
        f.savefig(
            fname=figure_file.as_posix(),
            format=file_format,
            bbox_inches="tight",
            pad_inches=0.0,
        )
        logger.info(f"saved to: {figure_file}")
    if not args.show:
        plt.close()


def plot_rotations_wheels(args):
    plot_scale: float = 2.5
    axes = {
        rotation_parts[0]: ((0, 0), (0, 1), (1, 0), (1, 1)),
        rotation_parts[1]: ((2, 0), (2, 1), (3, 0), (3, 1)),
    }
    fig, ax = [], []
    for _ in range(len(rotation_types)):
        f, a = plt.subplots(
            4, 2, figsize=[sz * plot_scale for sz in plt.rcParams["figure.figsize"]]
        )
        fig.append(f)
        ax.append(a)

    for tp, d_type in load_experiment(args.path + "/rotation/", args.reload).items():
        if tp not in rotation_types:
            continue
        for pt, d in d_type.items():
            cmd = {}
            velocity, current = {}, {}
            for n, pairs in get_data(
                d, topic_names["angular_cmd"], pt, icr_correction
            ).items():
                cmd[n] = extract_data(
                    pairs,
                    is_reference=True,
                    tail_offsets=rotation_offsets[tp][pt.replace(tp, "")],
                )
            for i, wheel in enumerate(["fl", "fr", "rl", "rr"]):
                for n, pairs in get_data(
                    d, topic_names[f"wheel_{wheel}_velocity"], pt, icr_correction
                ).items():
                    velocity[n + wheel], _ = extract_data(
                        pairs,
                        is_reference=False,
                        x_reference=cmd[n][1][0],
                        x_range=cmd[n][1][1],
                    )
                    plot(
                        ax=ax[rotation_types.index(tp)][axes[pt.replace(tp, "")][i]],
                        xy=velocity[n + wheel],
                        color=colors[n][0],
                        label=n + " " + wheel,
                        linewidth=linewidth,
                        x_relative=False,
                    )
                for n, pairs in get_data(
                    d, topic_names[f"wheel_{wheel}_current"], pt, icr_correction
                ).items():
                    current[n + wheel], _ = extract_data(
                        pairs,
                        is_reference=False,
                        x_reference=cmd[n][1][0],
                        x_range=cmd[n][1][1],
                    )
                    # plot(
                    #     ax=ax[rotation_types.index(tp)][axes[pt.replace(tp, "")][i]],
                    #     xy=xy,
                    #     color=colors[n][0],
                    #     label=n + " " + wheel,
                    #     linewidth=linewidth,
                    #     x_relative=False,
                    # )
            energy = {"kinematics": [], "agent_goal": []}
            for controller, e in energy.items():
                for wheel in ["fl", "fr", "rl", "rr"]:
                    e_wheel = []
                    for c, v in zip(
                        current[controller + wheel], velocity[controller + wheel]
                    ):
                        (xc, yc), (xv, yv) = c, v
                        power = (K_t_motor * yc * yv) + (1.5 * (yc**2) * R_motor)
                        e_wheel.append(np.trapezoid(power, x=xc))
                    e.append(np.mean(e_wheel))
            ratio: float = np.sum(energy["agent_goal"]) / np.sum(energy["kinematics"])

        fig[rotation_types.index(tp)].suptitle(tp)

    for x in itertools.chain(*[x.flat for x in ax]):
        x.grid(True, which="both", axis="both")
        x.minorticks_on()
        x.legend()

    for x in ax:
        x[axes[rotation_parts[0]][0]].set_title("Clockwise")
        x[axes[rotation_parts[0]][0]].set_ylabel(r"$\omega$ [$\frac{rad}{s}$]")
        x[axes[rotation_parts[0]][2]].set_ylabel(r"$\omega$ [$\frac{rad}{s}$]")
        x[axes[rotation_parts[1]][0]].set_title("Counter-Clockwise")
        x[axes[rotation_parts[1]][2]].set_xlabel("Time [s]")
        x[axes[rotation_parts[1]][3]].set_xlabel("Time [s]")
        x[axes[rotation_parts[1]][0]].set_ylabel(r"$\omega$ [$\frac{rad}{s}$]")
        x[axes[rotation_parts[1]][2]].set_ylabel(r"$\omega$ [$\frac{rad}{s}$]")

    for i, f in enumerate(fig):
        figure_file = Path(
            args.path, "images", f"rotations_{rotation_types[i]}_wheels.{file_format}"
        )
        f.tight_layout()
        f.savefig(
            fname=figure_file.as_posix(),
            format=file_format,
            bbox_inches="tight",
            pad_inches=0.0,
        )
        logger.info(f"saved to: {figure_file}")
    if not args.show:
        plt.close()


def plot_circles_wheels(args):
    plot_scale: float = 3.0
    axes = {
        circle_parts[0]: ((0, 0), (0, 1), (1, 0), (1, 1)),
        circle_parts[1]: ((0, 2), (0, 3), (1, 2), (1, 3)),
        circle_parts[2]: ((2, 0), (2, 1), (3, 0), (3, 1)),
        circle_parts[3]: ((2, 2), (2, 3), (3, 2), (3, 3)),
    }
    fig, ax = [], []
    for _ in range(len(circle_types)):
        f, a = plt.subplots(
            4, 4, figsize=[sz * plot_scale for sz in plt.rcParams["figure.figsize"]]
        )
        fig.append(f)
        ax.append(a)

    for tp, d_type in load_experiment(args.path + "/circle/", args.reload).items():
        if tp not in circle_types:
            continue
        for pt, d in d_type.items():
            cmd = {}
            velocity, current = {}, {}
            for n, pairs in get_data(
                d, topic_names["angular_cmd"], pt, icr_correction
            ).items():
                cmd[n] = extract_data(
                    pairs,
                    is_reference=True,
                    tail_offsets=circle_offsets[tp][pt.replace(tp, "")],
                )
            for i, wheel in enumerate(["fl", "fr", "rl", "rr"]):
                for n, pairs in get_data(
                    d, topic_names[f"wheel_{wheel}_velocity"], pt, icr_correction
                ).items():
                    velocity[n + wheel], _ = extract_data(
                        pairs,
                        is_reference=False,
                        x_reference=cmd[n][1][0],
                        x_range=cmd[n][1][1],
                    )
                    plot(
                        ax=ax[circle_types.index(tp)][axes[pt.replace(tp, "")][i]],
                        xy=velocity[n + wheel],
                        color=colors[n][0],
                        label=n + " " + wheel,
                        linewidth=linewidth,
                        x_relative=False,
                    )
                for n, pairs in get_data(
                    d, topic_names[f"wheel_{wheel}_current"], pt, icr_correction
                ).items():
                    current[n + wheel], _ = extract_data(
                        pairs,
                        is_reference=False,
                        x_reference=cmd[n][1][0],
                        x_range=cmd[n][1][1],
                    )
                    # plot(
                    #     ax=ax[circle_types.index(tp)][axes[pt.replace(tp, "")][i]],
                    #     xy=xy,
                    #     color=colors[n][0],
                    #     label=n + " " + wheel,
                    #     linewidth=linewidth,
                    #     x_relative=False,
                    # )
            energy = {"kinematics": [], "agent_goal": []}
            for controller, e in energy.items():
                for wheel in ["fl", "fr", "rl", "rr"]:
                    e_wheel = []
                    for c, v in zip(
                        current[controller + wheel], velocity[controller + wheel]
                    ):
                        (xc, yc), (xv, yv) = c, v
                        power = (K_t_motor * yc * yv) + (1.5 * (yc**2) * R_motor)
                        e_wheel.append(np.trapezoid(power, x=xc))
                    e.append(np.mean(e_wheel))
            ratio: float = np.sum(energy["agent_goal"]) / np.sum(energy["kinematics"])

        fig[circle_types.index(tp)].suptitle(tp)

    for x in itertools.chain(*[x.flat for x in ax]):
        x.grid(True, which="both", axis="both")
        x.minorticks_on()
        x.legend()

    for x in ax:
        x[axes[circle_parts[0]][0]].set_title("Clockwise Forward")
        x[axes[circle_parts[0]][0]].set_ylabel(r"$\omega$ [$\frac{rad}{s}$]")
        x[axes[circle_parts[0]][2]].set_ylabel(r"$\omega$ [$\frac{rad}{s}$]")
        x[axes[circle_parts[1]][0]].set_title("Clockwise Backward")
        x[axes[circle_parts[1]][0]].set_ylabel(r"$\omega$ [$\frac{rad}{s}$]")
        x[axes[circle_parts[1]][2]].set_ylabel(r"$\omega$ [$\frac{rad}{s}$]")
        x[axes[circle_parts[2]][0]].set_title("Counter-Clockwise Forward")
        x[axes[circle_parts[2]][2]].set_xlabel("Time [s]")
        x[axes[circle_parts[2]][3]].set_xlabel("Time [s]")
        x[axes[circle_parts[3]][0]].set_title("Counter-Clockwise Backward")
        x[axes[circle_parts[3]][2]].set_xlabel("Time [s]")
        x[axes[circle_parts[3]][3]].set_xlabel("Time [s]")

    for j, f in enumerate(fig):
        figure_file = Path(
            args.path, "images", f"circles_{circle_types[j]}_wheels.{file_format}"
        )
        f.tight_layout()
        f.savefig(
            fname=figure_file.as_posix(),
            format=file_format,
            bbox_inches="tight",
            pad_inches=0.0,
        )
        logger.info(f"saved to: {figure_file}")
    if not args.show:
        plt.close()


def plot_hills_gps(args):
    plot_scale: float = 1.0
    axes = {
        hill_parts[0]: (0, 0),
        hill_parts[1]: (0, 1),
        hill_parts[2]: (1, 0),
        hill_parts[3]: (1, 1),
    }
    fig, ax = [], []
    for _ in range(len(hill_types)):
        f, a = plt.subplots(
            2,
            2,
            subplot_kw={"projection": "3d"},
            figsize=[sz * plot_scale for sz in plt.rcParams["figure.figsize"]],
        )
        fig.append(f)
        ax.append(a)

    for tp, d_type in load_experiment(args.path + "/hill/", args.reload).items():
        if tp not in hill_types:
            continue
        for pt, d in d_type.items():
            cmd = {}
            gps = {}
            for n, pairs in get_data(
                d, topic_names["linear_cmd"], pt, icr_correction
            ).items():
                cmd[n] = extract_data(
                    pairs,
                    is_reference=True,
                    tail_offsets=hill_offsets[tp][pt.replace(tp, "")],
                )
            for coor in ["x", "y", "z"]:
                for n, pairs in get_data(
                    d, topic_names[f"gps_odom_{coor}"], pt, icr_correction
                ).items():
                    gps[n + "_" + coor] = extract_data(
                        pairs,
                        is_reference=False,
                        x_reference=cmd[n][1][0],
                        x_range=cmd[n][1][1],
                    )
            for controller in controllers:
                for x, y, z in zip(
                    gps[f"{controller}_x"][0],
                    gps[f"{controller}_y"][0],
                    gps[f"{controller}_z"][0],
                ):
                    ax[hill_types.index(tp)][axes[pt.replace(tp, "")]].plot(
                        x[1], y[1], z[1], color=colors[controller][0]
                    )

        fig[hill_types.index(tp)].suptitle(tp)

    for x in itertools.chain(*[x.flat for x in ax]):
        x.grid(True, which="both", axis="both")
        x.minorticks_on()
        x.legend()

    for x in ax:
        x[axes[hill_parts[0]]].set_title("Forward Up")
        x[axes[hill_parts[0]]].set_xlabel("X (East) [m]")
        x[axes[hill_parts[0]]].set_ylabel("Y (North) [m]")
        x[axes[hill_parts[0]]].set_zlabel("Z (Up) [m]")
        x[axes[hill_parts[1]]].set_title("Backward Up")
        x[axes[hill_parts[1]]].set_xlabel("X (East) [m]")
        x[axes[hill_parts[1]]].set_ylabel("Y (North) [m]")
        x[axes[hill_parts[1]]].set_zlabel("Z (Up) [m]")
        x[axes[hill_parts[2]]].set_title("Forward Down")
        x[axes[hill_parts[2]]].set_xlabel("Time [s]")
        x[axes[hill_parts[2]]].set_xlabel("X (East) [m]")
        x[axes[hill_parts[2]]].set_ylabel("Y (North) [m]")
        x[axes[hill_parts[2]]].set_zlabel("Z (Up) [m]")
        x[axes[hill_parts[3]]].set_title("Backward Down")
        x[axes[hill_parts[3]]].set_xlabel("X (East) [m]")
        x[axes[hill_parts[3]]].set_ylabel("Y (North) [m]")
        x[axes[hill_parts[3]]].set_zlabel("Z (Up) [m]")

    if not args.show:
        plt.close()


def plot_rotations_gps(args):
    plot_scale: float = 1.0
    axes = {rotation_parts[0]: 0, rotation_parts[1]: 1}
    fig, ax = [], []
    for _ in range(len(rotation_types)):
        f, a = plt.subplots(
            2,
            1,
            subplot_kw={"projection": "3d"},
            figsize=[sz * plot_scale for sz in plt.rcParams["figure.figsize"]],
        )
        fig.append(f)
        ax.append(a)

    for tp, d_type in load_experiment(args.path + "/rotation/", args.reload).items():
        if tp not in rotation_types:
            continue
        for pt, d in d_type.items():
            cmd = {}
            gps = {}
            for n, pairs in get_data(
                d, topic_names["angular_cmd"], pt, icr_correction
            ).items():
                cmd[n] = extract_data(
                    pairs,
                    is_reference=True,
                    tail_offsets=rotation_offsets[tp][pt.replace(tp, "")],
                )
            for coor in ["x", "y", "z"]:
                for n, pairs in get_data(
                    d, topic_names[f"gps_odom_{coor}"], pt, icr_correction
                ).items():
                    gps[n + "_" + coor] = extract_data(
                        pairs,
                        is_reference=False,
                        x_reference=cmd[n][1][0],
                        x_range=cmd[n][1][1],
                    )
            for controller in controllers:
                for x, y, z in zip(
                    gps[f"{controller}_x"][0],
                    gps[f"{controller}_y"][0],
                    gps[f"{controller}_z"][0],
                ):
                    ax[rotation_types.index(tp)][axes[pt.replace(tp, "")]].plot(
                        x[1], y[1], z[1], color=colors[controller][0]
                    )

        fig[rotation_types.index(tp)].suptitle(tp)

    for x in itertools.chain(*[x.flat for x in ax]):
        x.grid(True, which="both", axis="both")
        x.minorticks_on()
        x.legend()

    for x in ax:
        x[axes[rotation_parts[0]]].set_title("Clockwise")
        x[axes[rotation_parts[0]]].set_xlabel("X (East) [m]")
        x[axes[rotation_parts[0]]].set_ylabel("Y (North) [m]")
        x[axes[rotation_parts[0]]].set_zlabel("Z (Up) [m]")
        x[axes[rotation_parts[1]]].set_title("Counter-Clockwise")
        x[axes[rotation_parts[1]]].set_xlabel("X (East) [m]")
        x[axes[rotation_parts[1]]].set_ylabel("Y (North) [m]")
        x[axes[rotation_parts[1]]].set_zlabel("Z (Up) [m]")

    if not args.show:
        plt.close()


def plot_circles_gps(args):
    plot_scale: float = 4.0
    axes = {
        circle_parts[0]: (0, 0),
        circle_parts[1]: (0, 1),
        circle_parts[2]: (1, 0),
        circle_parts[3]: (1, 1),
    }
    fig, ax = [], []
    for _ in range(len(circle_types)):
        f, a = plt.subplots(
            2,
            2,
            # subplot_kw={"projection": "3d"},
            figsize=[sz * plot_scale for sz in plt.rcParams["figure.figsize"]],
        )
        fig.append(f)
        ax.append(a)

    for tp, d_type in load_experiment(args.path + "/circle/", args.reload).items():
        if tp not in circle_types:
            continue
        for pt, d in d_type.items():
            cmd = {}
            gps = {}
            for n, pairs in get_data(
                d, topic_names["angular_cmd"], pt, icr_correction
            ).items():
                cmd[n] = extract_data(
                    pairs,
                    is_reference=True,
                    tail_offsets=circle_offsets[tp][pt.replace(tp, "")],
                )
            for coor in ["x", "y", "z"]:
                for n, pairs in get_data(
                    d, topic_names[f"gps_odom_{coor}"], pt, icr_correction
                ).items():
                    gps[n + "_" + coor] = extract_data(
                        pairs,
                        is_reference=False,
                        x_reference=cmd[n][1][0],
                        x_range=cmd[n][1][1],
                    )
            for controller in controllers:
                for x, y, z in zip(
                    gps[f"{controller}_x"][0],
                    gps[f"{controller}_y"][0],
                    gps[f"{controller}_z"][0],
                ):
                    # ax[circle_types.index(tp)][axes[pt.replace(tp, "")]].plot(
                    #     x[1], y[1], z[1], color=colors[controller][0]
                    # )
                    ax[circle_types.index(tp)][axes[pt.replace(tp, "")]].plot(
                        x[1], y[1], color=colors[controller][0]
                    )
            xlim = ax[circle_types.index(tp)][axes[pt.replace(tp, "")]].get_xlim()
            ylim = ax[circle_types.index(tp)][axes[pt.replace(tp, "")]].get_ylim()
            an = np.linspace(0, 2 * np.pi, 100)
            x, y = 0.5 * np.cos(an), 0.5 * np.sin(an)
            x += xlim[0] + 0.5 * (xlim[1] - xlim[0])
            y += ylim[0] + 0.5 * (ylim[1] - ylim[0])
            ax[circle_types.index(tp)][axes[pt.replace(tp, "")]].plot(x, y, color="k")

        fig[circle_types.index(tp)].suptitle(tp)

    for x in itertools.chain(*[x.flat for x in ax]):
        x.grid(True, which="both", axis="both")
        x.minorticks_on()
        x.legend()
        x.set_aspect("equal", "box")
        # x.axis("equal")

    for x in ax:
        x[axes[circle_parts[0]]].set_title("Clockwise Forward")
        x[axes[circle_parts[0]]].set_xlabel("X (East) [m]")
        x[axes[circle_parts[0]]].set_ylabel("Y (North) [m]")
        # x[axes[circle_parts[0]]].set_zlabel("Z (Up) [m]")
        x[axes[circle_parts[1]]].set_title("Clockwise Backward")
        x[axes[circle_parts[1]]].set_xlabel("X (East) [m]")
        x[axes[circle_parts[1]]].set_ylabel("Y (North) [m]")
        # x[axes[circle_parts[1]]].set_zlabel("Z (Up) [m]")
        x[axes[circle_parts[2]]].set_title("Counter-Clockwise Forward")
        x[axes[circle_parts[2]]].set_xlabel("X (East) [m]")
        x[axes[circle_parts[2]]].set_ylabel("Y (North) [m]")
        # x[axes[circle_parts[2]]].set_zlabel("Z (Up) [m]")
        x[axes[circle_parts[3]]].set_title("Counter-Clockwise Backward")
        x[axes[circle_parts[3]]].set_xlabel("X (East) [m]")
        x[axes[circle_parts[3]]].set_ylabel("Y (North) [m]")
        # x[axes[circle_parts[3]]].set_zlabel("Z (Up) [m]")

    if not args.show:
        plt.close()


def plot_hills1(args, part: str, full: bool = True):
    fontsize_scale: float = 1.3
    linewidth_scale: float = 1.3
    plot_scale: float = 2.0
    fig, ax = plt.subplots(
        3, 1, figsize=[sz * plot_scale for sz in plt.rcParams["figure.figsize"]]
    )
    for x in ax[1:]:
        x.set_axis_off()

    for tp, d_type in load_experiment(args.path + "/hill/", args.reload).items():
        if tp not in hill_types:
            continue
        for pt, d in d_type.items():
            if pt != part:
                continue
            cmd = {}
            x_reference = {}
            linear_ground, linear_down = {}, {}
            linear_odom = {}
            for n, pairs in get_data(
                d, topic_names["linear_cmd"], pt, icr_correction
            ).items():
                x_reference[n] = [x[0] for x, _ in pairs]
                cmd[n] = extract_data(
                    pairs,
                    is_reference=True,
                    tail_offsets=hill_offsets[tp][pt.replace(tp, "")],
                )
                xy = pairs if full else cmd[n][0]
                plot(
                    ax=ax[0],
                    xy=xy,
                    color=colors[n][1],
                    label=controller_labels[controllers.index(n)] + " Goal",
                    linewidth=linewidth * linewidth_scale,
                    x_relative=x_relative if full else False,
                    zorder=3,
                )
            for n, pairs in get_data(
                d, topic_names["linear_odom"], pt, icr_correction
            ).items():
                linear_odom[n] = (
                    pairs
                    if full
                    else extract_data(
                        pairs,
                        is_reference=False,
                        x_reference=cmd[n][1][0],
                        x_range=cmd[n][1][1],
                    )[0]
                )
                plot(
                    ax=ax[0],
                    xy=linear_odom[n],
                    color=colors[n][1],
                    label=controller_labels[controllers.index(n)] + " EKF",
                    linewidth=linewidth * linewidth_scale,
                    linestyle="--",
                    x_relative=x_relative if full else False,
                    x_reference=x_reference[n] if full else None,
                    zorder=1,
                )
            for n, pairs in get_data(
                d, topic_names["linear_ground"], pt, icr_correction
            ).items():
                linear_ground[n] = (
                    pairs
                    if full
                    else extract_data(
                        pairs,
                        is_reference=False,
                        x_reference=cmd[n][1][0],
                        x_range=cmd[n][1][1],
                    )[0]
                )
            for n, pairs in get_data(
                d, topic_names["linear_down"], pt, icr_correction
            ).items():
                linear_down[n] = (
                    pairs
                    if full
                    else extract_data(
                        pairs,
                        is_reference=False,
                        x_reference=cmd[n][1][0],
                        x_range=cmd[n][1][1],
                    )[0]
                )
            for n in reversed(controllers):
                # o[1] sign for goaldir to approximately recover the motion reversal
                linear_odom_slice = [
                    (
                        o[0][:: int(len(o[0]) / len(g[0]))][: len(g[0])],
                        o[1][:: int(len(o[1]) / len(g[1]))][: len(g[1])],
                    )
                    for g, o in zip(linear_ground[n], linear_odom[n])
                ]
                xy = [
                    (g[0], np.sqrt((g[1] ** 2) + (d[1] ** 2)) * np.sign(g[1]))
                    for g, d, o in zip(
                        linear_ground[n], linear_down[n], linear_odom_slice
                    )
                ]
                plot(
                    ax=ax[0],
                    xy=xy,
                    color=colors[n][0],
                    label=controller_labels[controllers.index(n)] + " GNSS",
                    linewidth=linewidth * linewidth_scale,
                    x_relative=x_relative if full else False,
                    x_reference=x_reference[n] if full else None,
                    zorder=2,
                )

    for x in ax.flat:
        x.grid(True, which="both", axis="both")
        x.minorticks_on()
        x.tick_params(axis="x", labelsize=fontsize * fontsize_scale)
        x.tick_params(axis="y", labelsize=fontsize * fontsize_scale)
    ax[0].set_ylabel(
        r"$v_{x}$ [$\frac{\mathrm{m}}{\mathrm{s}}$]", fontsize=fontsize * fontsize_scale
    )
    ax[0].set_xlabel("Time [s]", fontsize=fontsize * fontsize_scale)
    leg = ax[0].legend(
        # handlelength=0.5,
        borderpad=0.05,
        labelspacing=0.2,
        fontsize=fontsize * fontsize_scale * 0.75,
        columnspacing=0.2,
        handletextpad=0.2,
        # loc="upper center",
        ncol=2,
        # bbox_to_anchor=(0.5, 0.0),
        # bbox_transform=fig.transFigure,
    )
    for leg_line in leg.get_lines():
        leg_line.set_linewidth(linewidth * linewidth_scale * 1.25)
    ax[0].set_xlim([1.0, 36.0])

    figure_file = Path(args.path, "images", f"hills1_{part}.{file_format}")
    fig.tight_layout()
    fig.savefig(
        fname=figure_file.as_posix(),
        format=file_format,
        bbox_inches="tight",
        pad_inches=0.0,
    )
    logger.info(f"saved to: {figure_file}")
    if not args.show:
        plt.close()


def plot_rotations_wheels1(args, part: str, full: bool = True):
    fontsize_scale: float = 1.3
    linewidth_scale: float = 1.3
    plot_scale: float = 2.2
    wheels: List[str] = ["fl", "fr", "rl", "rr"]
    axes = {wheels[0]: (0, 0), wheels[1]: (0, 1), wheels[2]: (1, 0), wheels[3]: (1, 1)}
    fig, ax = plt.subplots(
        4, 2, figsize=[sz * plot_scale for sz in plt.rcParams["figure.figsize"]]
    )
    for x in itertools.chain(ax[2, :], ax[3, :]):
        x.set_axis_off()
    axt = np.empty_like(ax)
    for i, x in np.ndenumerate(ax):
        axt[i] = x.twinx()
    for x in itertools.chain(axt[2, :], axt[3, :]):
        x.set_axis_off()

    for tp, d_type in load_experiment(args.path + "/rotation/", args.reload).items():
        if tp not in rotation_types:
            continue
        for pt, d in d_type.items():
            if pt != part:
                continue
            cmd = {}
            x_reference = {}
            for n, pairs in get_data(
                d, topic_names["angular_cmd"], pt, icr_correction
            ).items():
                x_reference[n] = [x[0] for x, _ in pairs]
                cmd[n] = extract_data(
                    pairs,
                    is_reference=True,
                    tail_offsets=rotation_offsets[tp][pt.replace(tp, "")],
                )
                xy = pairs if full else cmd[n][0]
                for wheel in wheels:
                    plot(
                        ax=axt[axes[wheel]],
                        xy=xy,
                        color=colors[n][1],
                        label="Goal",
                        linewidth=linewidth * linewidth_scale,
                        x_relative=x_relative if full else False,
                        zorder=2,
                    )
            for wheel in wheels:
                for n, pairs in get_data(
                    d, topic_names[f"wheel_{wheel}_velocity"], pt, icr_correction
                ).items():
                    xy = (
                        pairs
                        if full
                        else extract_data(
                            pairs,
                            is_reference=False,
                            x_reference=cmd[n][1][0],
                            x_range=cmd[n][1][1],
                        )[0]
                    )
                    plot(
                        ax=ax[axes[wheel]],
                        xy=xy,
                        color=colors[n][0],
                        label=controller_labels[controllers.index(n)],
                        linewidth=linewidth * linewidth_scale,
                        x_relative=x_relative if full else False,
                        x_reference=x_reference[n] if full else None,
                        zorder=1,
                    )

    for x in ax.flat:
        x.grid(True, which="both", axis="both")
        x.minorticks_on()
        x.tick_params(axis="x", labelsize=fontsize * fontsize_scale)
        x.tick_params(axis="y", labelsize=fontsize * fontsize_scale)

    ax[axes[wheels[0]]].set_title(
        "Front Left Wheel", fontsize=fontsize * fontsize_scale
    )
    ax[axes[wheels[1]]].set_title(
        "Front Right Wheel", fontsize=fontsize * fontsize_scale
    )
    ax[axes[wheels[2]]].set_title("Rear Left Wheel", fontsize=fontsize * fontsize_scale)
    ax[axes[wheels[3]]].set_title(
        "Rear Right Wheel", fontsize=fontsize * fontsize_scale
    )
    ax[axes[wheels[0]]].set_ylabel(
        r"$\omega$ [$\frac{\mathrm{rad}}{\mathrm{s}}$]",
        fontsize=fontsize * fontsize_scale,
    )
    ax[axes[wheels[2]]].set_ylabel(
        r"$\omega$ [$\frac{\mathrm{rad}}{\mathrm{s}}$]",
        fontsize=fontsize * fontsize_scale,
    )
    ax[axes[wheels[2]]].set_xlabel("Time [s]", fontsize=fontsize * fontsize_scale)
    ax[axes[wheels[3]]].set_xlabel("Time [s]", fontsize=fontsize * fontsize_scale)

    for x in axt.flat:
        x.grid(False)
        x.tick_params(axis="x", labelsize=fontsize * fontsize_scale)
        x.tick_params(axis="y", labelsize=fontsize * fontsize_scale)
    axt[axes[wheels[0]]].invert_yaxis()
    axt[axes[wheels[2]]].invert_yaxis()
    axt[axes[wheels[1]]].set_ylabel(
        r"$\omega_{z}$ [$\frac{\mathrm{rad}}{\mathrm{s}}$]",
        fontsize=fontsize * fontsize_scale,
    )
    axt[axes[wheels[3]]].set_ylabel(
        r"$\omega_{z}$ [$\frac{\mathrm{rad}}{\mathrm{s}}$]",
        fontsize=fontsize * fontsize_scale,
    )

    leg = ax[axes[wheels[0]]].legend(
        axt[axes[wheels[0]]].get_legend_handles_labels()[0]
        + ax[axes[wheels[0]]].get_legend_handles_labels()[0],
        axt[axes[wheels[0]]].get_legend_handles_labels()[1]
        + ax[axes[wheels[0]]].get_legend_handles_labels()[1],
        handlelength=1.0,
        borderpad=0.05,
        labelspacing=0.2,
        fontsize=fontsize * fontsize_scale * 0.75,
        columnspacing=0.2,
        handletextpad=0.2,
        loc="lower center",
        ncol=2,
        bbox_to_anchor=(0.47, 0.0),
        # bbox_transform=fig.transFigure,
    )
    for leg_line in leg.get_lines():
        leg_line.set_linewidth(linewidth * linewidth_scale * 1.5)
    for wheel in wheels:
        ax[axes[wheel]].set_xlim([1.0, 23.0])

    figure_file = Path(args.path, "images", f"rotations_{part}_wheels1.{file_format}")
    fig.tight_layout()
    fig.savefig(
        fname=figure_file.as_posix(),
        format=file_format,
        bbox_inches="tight",
        pad_inches=0.0,
    )
    logger.info(f"saved to: {figure_file}")
    if not args.show:
        plt.close()


def plot_circles_stats_merged(args):
    fontsize_scale: float = 1.1
    linewidth_scale: float = 1.3
    plot_scale: float = 1.2
    fig, ax = plt.subplots(
        1,
        len(circle_types),
        figsize=[sz * plot_scale for sz in plt.rcParams["figure.figsize"]],
    )

    for tp, d_type in load_experiment(args.path + "/circle/", args.reload).items():
        if tp not in circle_types:
            continue
        diffs_linear, diffs_angular = {}, {}
        for pt, d in d_type.items():
            if pt.replace(tp, "") not in circle_parts:
                continue
            cmd_linear, actual_linear = {}, {}
            linear_ground, linear_down = {}, {}
            cmd_angular, actual_angular = {}, {}
            if int(os.getenv("DEBUG", "0")) == 2:
                plt.figure(f"debug_{pt}")
            for n, pairs in get_data(
                d, topic_names["linear_cmd"], pt, icr_correction
            ).items():
                cmd_linear[n] = extract_data(
                    pairs,
                    is_reference=True,
                    tail_offsets=circle_offsets[tp][pt.replace(tp, "")],
                )
            for n, pairs in get_data(
                d, topic_names["linear_ground"], pt, icr_correction
            ).items():
                linear_ground[n] = extract_data(
                    pairs,
                    is_reference=False,
                    x_reference=cmd_linear[n][1][0],
                    x_range=cmd_linear[n][1][1],
                )
            for n, pairs in get_data(
                d, topic_names["linear_down"], pt, icr_correction
            ).items():
                linear_down[n] = extract_data(
                    pairs,
                    is_reference=False,
                    x_reference=cmd_linear[n][1][0],
                    x_range=cmd_linear[n][1][1],
                )
            actual_linear = {
                algo: [
                    (g[0], np.sqrt((g[1] ** 2) + (d[1] ** 2)) * np.sign(g[1]))
                    for g, d in zip(linear_ground[algo][0], linear_down[algo][0])
                ]
                for algo in controllers
            }
            diff = {
                pt.replace(tp, ""): {
                    algo: np.mean(
                        process_data(
                            cmd_linear[algo][0],
                            actual_linear[algo],
                            interpolation,
                            pt.replace("_cw", ""),
                        ),
                        axis=-1,
                        keepdims=True,
                    )
                    for algo in controllers
                }
            }
            if tp in diffs_linear:
                diffs_linear[tp].update(diff)
            else:
                diffs_linear[tp] = diff
            for n, pairs in get_data(
                d, topic_names["angular_cmd"], pt, icr_correction
            ).items():
                cmd_angular[n] = extract_data(
                    pairs,
                    is_reference=True,
                    tail_offsets=circle_offsets[tp][pt.replace(tp, "")],
                )
            for n, pairs in get_data(
                d, topic_names["angular_imu"], pt, icr_correction
            ).items():
                actual_angular[n] = extract_data(
                    pairs,
                    is_reference=False,
                    x_reference=cmd_angular[n][1][0],
                    x_range=cmd_angular[n][1][1],
                )
            diff = {
                pt.replace(tp, ""): {
                    algo: np.mean(
                        process_data(
                            cmd_angular[algo][0],
                            actual_angular[algo][0],
                            interpolation,
                            pt.replace("_backward", ""),
                        ),
                        axis=-1,
                        keepdims=True,
                    )
                    for algo in controllers
                }
            }
            if tp in diffs_angular:
                diffs_angular[tp].update(diff)
            else:
                diffs_angular[tp] = diff

        for direction, xtick in zip(circle_parts, circle_part_positions):
            if (direction in diffs_linear[tp]) and (direction in diffs_angular[tp]):
                for controller in controllers:
                    y_lin = diffs_linear[tp][direction][controller]
                    y_ang = diffs_angular[tp][direction][controller]
                    # works out the same way also if we scale both by the max cmd
                    circle_radius: float = 0.5
                    y = np.sqrt((y_lin**2) + ((circle_radius * y_ang) ** 2))
                    x = xtick + algo_offsets[controller]
                    ax[circle_types.index(tp)].plot(
                        [x, x],
                        y,
                        marker="",
                        color=colors[controller][0],
                        linestyle=":",
                        linewidth=linewidth * linewidth_scale,
                    )
                    ax[circle_types.index(tp)].scatter(
                        x,
                        y[0],
                        marker=stats_marker[0],
                        color=colors[controller][0],
                        s=stats_markersize[0],
                        linewidths=stats_markerwidth[0],
                    )
                    ax[circle_types.index(tp)].scatter(
                        x,
                        y[1],
                        marker=stats_marker[1],
                        color=colors[controller][0],
                        s=stats_markersize[1],
                        linewidths=stats_markerwidth[1],
                    )
        ax[circle_types.index(tp)].set_title(
            circle_names[circle_types.index(tp)], fontsize=fontsize * fontsize_scale
        )

    fig.suptitle("Circles", fontsize=fontsize * fontsize_scale)
    for x in ax.flat:
        x.grid(True, which="both", axis="y")
        x.grid(True, which="major", axis="x")
        x.minorticks_on()
        x.tick_params(axis="x", labelsize=fontsize * fontsize_scale)
        x.tick_params(axis="y", labelsize=fontsize * fontsize_scale)
        x.set_xticks(circle_part_positions[: len(circle_labels)])
        x.set_xticklabels(circle_labels)
        x.set_ylim([0.1, 0.45])
    ax[0].set_ylabel(
        r"$\|(v_{x},\omega_{z})\|_2$ Absolute Error", fontsize=fontsize * fontsize_scale
    )
    legend = [
        Line2D(
            [0],
            [0],
            marker="o",
            color=colors[controller][0],
            linestyle="",
            label=controller_labels[controllers.index(controller)],
        )
        for controller in controllers
    ]
    legend += [
        Line2D(
            [0],
            [0],
            marker=marker,
            color="gray",
            linestyle="",
            markeredgewidth=stats_markerwidth[stats_marker.index(marker)],
            markersize=10,
            label=stats_marker_labels[stats_marker.index(marker)],
        )
        for marker in stats_marker
    ]
    ax[-1].legend(
        handles=legend,
        handlelength=0.5,
        borderpad=0.05,
        labelspacing=0.2,
        fontsize=fontsize * fontsize_scale * 0.75,
        columnspacing=0.2,
        handletextpad=0.2,
        # loc="upper center",
        # ncol=1,
        # bbox_to_anchor=(0.5, 0.0),
        # bbox_transform=fig.transFigure,
    )

    figure_file = Path(args.path, "images", f"circles_stats_merged.{file_format}")
    fig.tight_layout()
    fig.savefig(
        fname=figure_file.as_posix(),
        format=file_format,
        bbox_inches="tight",
        pad_inches=0.0,
    )
    logger.info(f"saved to: {figure_file}")
    if not args.show:
        plt.close()


def plot_circles_gps1(args, part: str, idx: int):
    fontsize_scale: float = 1.0
    linewidth_scale: float = 1.0
    plot_scale: float = 1.2
    fig = plt.figure(figsize=[sz * plot_scale for sz in plt.rcParams["figure.figsize"]])
    ax3 = fig.add_subplot(2, 2, 1, projection="3d")
    ax2 = fig.add_subplot(2, 2, 2)

    for tp, d_type in load_experiment(args.path + "/circle/", args.reload).items():
        if tp not in circle_types:
            continue
        for pt, d in d_type.items():
            if pt != part:
                continue
            cmd = {}
            gps = {}
            for n, pairs in get_data(
                d, topic_names["angular_cmd"], pt, icr_correction
            ).items():
                cmd[n] = extract_data(
                    pairs,
                    is_reference=True,
                    tail_offsets=circle_offsets[tp][pt.replace(tp, "")],
                )
            for coor in ["x", "y", "z"]:
                for n, pairs in get_data(
                    d, topic_names[f"gps_odom_{coor}"], pt, icr_correction
                ).items():
                    gps[n + "_" + coor] = extract_data(
                        pairs,
                        is_reference=False,
                        x_reference=cmd[n][1][0],
                        x_range=cmd[n][1][1],
                    )
            for controller in controllers:
                if len(gps[f"{controller}_x"][0]) != 0:
                    ax3.plot(
                        gps[f"{controller}_x"][0][idx][1],
                        gps[f"{controller}_y"][0][idx][1],
                        gps[f"{controller}_z"][0][idx][1],
                        color=colors[controller][0],
                        label=controller_labels[controllers.index(controller)]
                        + " GNSS",
                        linewidth=linewidth * linewidth_scale,
                    )
                    ax2.plot(
                        gps[f"{controller}_x"][0][idx][1],
                        gps[f"{controller}_y"][0][idx][1],
                        color=colors[controller][0],
                        label=controller_labels[controllers.index(controller)]
                        + " GNSS",
                        linewidth=linewidth * linewidth_scale,
                    )
            ang = np.linspace(0, 2 * np.pi, 100)
            xx, yy = 0.5 * np.cos(ang), 0.5 * np.sin(ang)
            xlim, ylim, zlim = ax3.get_xlim(), ax3.get_ylim(), ax3.get_zlim()
            xx += xlim[1] - 0.7
            yy += ylim[0] + 0.8
            zz = zlim[0]
            ax3.plot(
                xx,
                yy,
                zz,
                color="k",
                label="Reference",
                linewidth=linewidth * linewidth_scale,
            )
            ax2.plot(
                xx,
                yy,
                color="k",
                label="Reference",
                linewidth=linewidth * linewidth_scale,
            )

        fig.suptitle("Clockwise Forward", fontsize=fontsize * fontsize_scale)

    for x in [ax3, ax2]:
        x.grid(True, which="both", axis="both")
        x.minorticks_on()
        x.set_aspect("equal", "box")
        x.tick_params(axis="x", labelsize=fontsize * fontsize_scale)
        x.tick_params(axis="y", labelsize=fontsize * fontsize_scale)
    ax3.tick_params(axis="z", labelsize=fontsize * fontsize_scale)
    ax2.set_xlabel("X (East) [m]", fontsize=fontsize * fontsize_scale)
    ax2.set_ylabel("Y (North) [m]", fontsize=fontsize * fontsize_scale)
    ax3.set_zlabel("Z (Up) [m]", fontsize=fontsize * fontsize_scale)
    ax3.view_init(elev=10, azim=-50, roll=0)

    leg = ax3.legend(
        handlelength=1.0,
        borderpad=0.05,
        labelspacing=0.2,
        fontsize=fontsize * fontsize_scale * 0.75,
        columnspacing=0.2,
        handletextpad=0.2,
        # loc="upper center",
        # ncol=1,
        # bbox_to_anchor=(0.5, 0.0),
        # bbox_transform=fig.transFigure,
    )
    for leg_line in leg.get_lines():
        leg_line.set_linewidth(linewidth * linewidth_scale * 1.5)

    figure_file = Path(args.path, "images", f"circles_gps1.{file_format}")
    fig.tight_layout()
    fig.savefig(
        fname=figure_file.as_posix(),
        format=file_format,
        bbox_inches="tight",
        pad_inches=0.0,
    )
    logger.info(f"saved to: {figure_file}")
    if not args.show:
        plt.close()


def plot_autonomy_gps(args):
    plot_scale: float = 1.0
    fig, ax = plt.subplots(
        1,
        3,
        # subplot_kw={"projection": "3d"},
        figsize=[sz * plot_scale for sz in plt.rcParams["figure.figsize"]],
    )

    for tp, d_type in load_experiment(args.path + "/autonomy/", args.reload).items():
        if tp not in autonomy_types:
            continue
        for pt, d in d_type.items():
            x_reference = {}
            gps, goal = {}, {}
            for n, pairs in get_data(
                d, topic_names["linear_cmd"], pt, icr_correction
            ).items():
                x_reference[n] = [x[0] for x, _ in pairs]
            for coor in ["x", "y", "z"]:
                for n, pairs in get_data(
                    d, topic_names[f"gps_odom_{coor}"], pt, icr_correction
                ).items():
                    gps[n + "_" + coor] = pairs
            for coor in ["x", "y", "yaw"]:
                for n, pairs in get_data(
                    d, topic_names[f"goal_pose_{coor}"], pt, icr_correction
                ).items():
                    goal[n + "_" + coor] = pairs
            for i, (gpsx, gpsy, gpsz, goalx, goaly, goalyaw) in enumerate(
                zip(
                    gps[f"{controllers[0]}_x"],
                    gps[f"{controllers[0]}_y"],
                    gps[f"{controllers[0]}_z"],
                    goal[f"{controllers[0]}_x"],
                    goal[f"{controllers[0]}_y"],
                    goal[f"{controllers[0]}_yaw"],
                )
            ):
                idx = i
                # NOTE: Using both tries for the first repetition to maintain path consistency.
                if "_c" in pt:
                    idx = 0 if (i == 0 or i == 1) else i - 1
                # ax[idx].plot(gpsx[1], gpsy[1], gpsz[1], color=colors[controllers[0]][0])
                ax[idx].plot(gpsx[1], gpsy[1], color=colors[controllers[0]][0])
                ax[idx].plot(goalx[1], goaly[1], color="r", linestyle="", marker="x")

        fig.suptitle(tp)

    for x in ax:
        x.grid(True, which="both", axis="both")
        x.minorticks_on()
        x.legend()
        x.set_aspect("equal", "box")
        # ax.axis("equal")
        x.set_ylim([-34.0, 0.0])
        x.set_xlim([-21.0, 11.0])
        x.invert_yaxis()
        x.invert_xaxis()
        x.set_xlabel("X (East) [m]")
        # x.set_zlabel("Z (Up) [m]")
    ax[0].set_ylabel("Y (North) [m]")

    if not args.show:
        plt.close()


def plot_autonomy_gps1(args, is_3d: bool = False):
    fontsize_scale: float = 1.6 if is_3d else 1.3
    linewidth_scale: float = 1.3 if is_3d else 1.6
    markersize_scale: float = 1.0
    plot_scale: float = 2.6 if is_3d else 1.6
    fig, ax = plt.subplots(
        1,
        2,
        sharex=True,
        sharey=True,
        subplot_kw={"projection": "3d"} if is_3d else None,
        figsize=[sz * plot_scale for sz in plt.rcParams["figure.figsize"]],
    )

    for tp, d_type in load_experiment(args.path + "/autonomy/", args.reload).items():
        if tp not in autonomy_types:
            continue
        for pt, d in d_type.items():
            x_reference = {}
            gps, goal = {}, {}
            for n, pairs in get_data(
                d, topic_names["linear_cmd"], pt, icr_correction
            ).items():
                x_reference[n] = [x[0] for x, _ in pairs]
            for coor in ["x", "y", "z"]:
                for n, pairs in get_data(
                    d, topic_names[f"gps_odom_{coor}"], pt, icr_correction
                ).items():
                    gps[n + "_" + coor] = pairs
            for coor in ["x", "y", "yaw"]:
                for n, pairs in get_data(
                    d, topic_names[f"goal_pose_{coor}"], pt, icr_correction
                ).items():
                    goal[n + "_" + coor] = pairs
            for i, (gpsx, gpsy, gpsz, goalx, goaly, goalyaw) in enumerate(
                zip(
                    gps[f"{controllers[0]}_x"][-2:],
                    gps[f"{controllers[0]}_y"][-2:],
                    gps[f"{controllers[0]}_z"][-2:],
                    goal[f"{controllers[0]}_x"][-2:],
                    goal[f"{controllers[0]}_y"][-2:],
                    goal[f"{controllers[0]}_yaw"][-2:],
                )
            ):
                ax[i].plot(
                    gpsx[1],
                    gpsy[1],
                    gpsz[1],
                    color=colors[controllers[0]][0],
                    label="GNSS Pose" if "_c" in pt else "",
                    linewidth=linewidth * linewidth_scale,
                ) if is_3d else ax[i].plot(
                    gpsx[1],
                    gpsy[1],
                    color=colors[controllers[0]][0],
                    label="GNSS Pose" if "_c" in pt else "",
                    linewidth=linewidth * linewidth_scale,
                )
                if not is_3d:
                    ax[i].plot(
                        goalx[1],
                        goaly[1],
                        color="r",
                        linestyle="",
                        marker="x",
                        label="Goal Pose" if "_c" in pt else "",
                        markersize=markersize * markersize_scale,
                        markeredgewidth=linewidth * linewidth_scale,
                    )
            # NOTE: The first repetition is too crowded for publication, but we can still use the final hill section
            # as the repeated attempt for repetition two.
            if "_c" in pt:
                ax[0].plot(
                    gps[f"{controllers[0]}_x"][1][1],
                    gps[f"{controllers[0]}_y"][1][1],
                    gps[f"{controllers[0]}_z"][1][1],
                    color=colors[controllers[0]][0],
                    linewidth=linewidth * linewidth_scale,
                ) if is_3d else ax[0].plot(
                    gps[f"{controllers[0]}_x"][1][1],
                    gps[f"{controllers[0]}_y"][1][1],
                    color=colors[controllers[0]][0],
                    linewidth=linewidth * linewidth_scale,
                )
                if not is_3d:
                    ax[0].plot(
                        goal[f"{controllers[0]}_x"][1][1],
                        goal[f"{controllers[0]}_y"][1][1],
                        color="r",
                        linestyle="",
                        marker="x",
                        markersize=markersize * markersize_scale,
                        markeredgewidth=linewidth * linewidth_scale,
                    )

    img = plt.imread(args.path + "/autonomy/autonomy_polygon.jpg")
    for x in ax:
        x.grid(True, which="both", axis="both")
        # x.minorticks_on()
        x.tick_params(axis="x", labelsize=fontsize * fontsize_scale)
        x.tick_params(axis="y", labelsize=fontsize * fontsize_scale)
        x.set_aspect("equal", "box")
        # x.set_ylim([-36.0, 0.0])
        # x.set_xlim([-21.0, 11.0]
        if not is_3d:
            x.set_xlabel("X (East) [m]", fontsize=fontsize * fontsize_scale)
            x.imshow(img, extent=x.get_xlim() + x.get_ylim(), alpha=0.9)
        if is_3d:
            x.tick_params(axis="z", labelsize=fontsize * fontsize_scale)
            x.view_init(elev=5, azim=130, roll=0)
            x.zaxis.set_major_locator(MaxNLocator(nbins=2))
            x.set_zlim([0.0, 6.0])
    if not is_3d:
        ax[0].set_ylabel("Y (North) [m]", fontsize=fontsize * fontsize_scale)
    if is_3d:
        ax[-1].tick_params(labelleft=True)
        ax[-1].set_zlabel("Z (Up) [m]", fontsize=fontsize * fontsize_scale)

    leg = ax[-1].legend(
        handlelength=1.0,
        borderpad=0.05,
        labelspacing=0.2,
        fontsize=fontsize * fontsize_scale * 0.75,
        columnspacing=0.2,
        handletextpad=0.2,
        loc="upper left",
        # ncol=1,
        bbox_to_anchor=(0.0, 0.65) if is_3d else None,
        # bbox_transform=fig.transFigure,
    )
    for leg_line in leg.get_lines():
        leg_line.set_linewidth(linewidth * linewidth_scale * 1.25)

    figure_file = Path(
        args.path, "images", f"autonomy_gps1{'_3d' if is_3d else ''}.{file_format}"
    )
    if not is_3d:
        fig.tight_layout()
    fig.savefig(
        fname=figure_file.as_posix(),
        format=file_format,
        bbox_inches="tight",
        pad_inches=0.5 if is_3d else 0.0,
    )
    logger.info(f"saved to: {figure_file}")
    if not args.show:
        plt.close()


def plot_hills_wheels_scatter(args):
    fontsize_scale: float = 1.5
    scattersize_scale: float = 1.0
    plot_scale: float = 2.0
    ax_up, ax_dn = 0, 1
    fig, ax = [], []
    for i in range(2):
        f, a = plt.subplots(
            4,
            len(hill_types),
            figsize=[sz * plot_scale for sz in plt.rcParams["figure.figsize"]],
        )
        fig.append(f)
        ax.append(a)

    for tp, d_type in load_experiment(args.path + "/hill/", args.reload).items():
        if tp not in hill_types:
            continue
        for pt, d in d_type.items():
            cmd = {}
            velocity = {}
            for n, pairs in get_data(
                d, topic_names["linear_cmd"], pt, icr_correction
            ).items():
                cmd[n] = extract_data(
                    pairs,
                    is_reference=True,
                    tail_offsets=hill_offsets[tp][pt.replace(tp, "")],
                )
            for i, wheel in enumerate(["fl", "fr", "rl", "rr"]):
                for n, pairs in get_data(
                    d, topic_names[f"wheel_{wheel}_velocity"], pt, icr_correction
                ).items():
                    velocity[n + wheel], _ = extract_data(
                        pairs,
                        is_reference=False,
                        x_reference=cmd[n][1][0],
                        x_range=cmd[n][1][1],
                    )
            for controller in controllers:
                if len(velocity[controller + "fr"]) != 0:
                    ax[ax_dn if "_down" in pt else ax_up][
                        2 if "_backward" in pt else 0, hill_types.index(tp)
                    ].scatter(
                        np.concatenate([v[1] for v in velocity[controller + "fr"]]),
                        np.concatenate([v[1] for v in velocity[controller + "fl"]]),
                        s=scattersize * scattersize_scale,
                        color=colors[controller][0],
                        label=controller_labels[controllers.index(controller)],
                    )
                    ax[ax_dn if "_down" in pt else ax_up][
                        3 if "_backward" in pt else 1, hill_types.index(tp)
                    ].scatter(
                        np.concatenate([v[1] for v in velocity[controller + "rr"]]),
                        np.concatenate([v[1] for v in velocity[controller + "rl"]]),
                        s=scattersize * scattersize_scale,
                        color=colors[controller][0],
                        label=controller_labels[controllers.index(controller)],
                    )

        for x in ax:
            x[0, hill_types.index(tp)].set_title(
                hill_names[hill_types.index(tp)], fontsize=fontsize * fontsize_scale
            )

    fig[ax_up].suptitle("Hill Climbing", fontsize=fontsize * fontsize_scale)
    fig[ax_dn].suptitle("Hill Descending", fontsize=fontsize * fontsize_scale)
    for x in itertools.chain(*[x.flat for x in ax]):
        x.grid(True, which="both", axis="both")
        x.minorticks_on()
        x.set_aspect("equal", "box")
        x.tick_params(axis="x", labelsize=fontsize * fontsize_scale)
        x.tick_params(axis="y", labelsize=fontsize * fontsize_scale)
        # 15.0 with goal_dir
        x.set_xlim([-14.0, 14.0])
        x.set_ylim([-14.0, 14.0])

    for x in itertools.chain(*[x[:, 0].flat for x in ax]):
        x.set_ylabel(
            r"$\omega_{\text{left}}$ [$\frac{\mathrm{rad}}{\mathrm{s}}$]",
            fontsize=fontsize * fontsize_scale,
        )
    for x in itertools.chain(*[x[3, :].flat for x in ax]):
        x.set_xlabel(
            r"$\omega_{\text{right}}$ [$\frac{\mathrm{rad}}{\mathrm{s}}$]",
            fontsize=fontsize * fontsize_scale,
        )

    for x in ax:
        leg = x[0, 0].legend(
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
        for leg_handle in leg.legend_handles:
            leg_handle.set_sizes([scattersize * scattersize_scale * 20])

    dirs: List[str] = ["up", "down"]
    for i, f in enumerate(fig):
        figure_file = Path(
            args.path, "images", f"hills_{dirs[i]}_wheels_scatter.{file_format}"
        )
        f.tight_layout()
        f.savefig(
            fname=figure_file.as_posix(),
            format=file_format,
            bbox_inches="tight",
            pad_inches=0.0,
        )
        logger.info(f"saved to: {figure_file}")
    if not args.show:
        plt.close()


def plot_rotations_wheels_scatter(args):
    fontsize_scale: float = 1.5
    scattersize_scale: float = 1.0
    plot_scale: float = 2.0
    fig, ax = plt.subplots(
        4,
        len(rotation_types[:-1]),
        figsize=[sz * plot_scale for sz in plt.rcParams["figure.figsize"]],
    )

    for tp, d_type in load_experiment(args.path + "/rotation/", args.reload).items():
        if tp not in rotation_types:
            continue
        if "gradual" in tp:
            continue
        for pt, d in d_type.items():
            cmd = {}
            velocity = {}
            for n, pairs in get_data(
                d, topic_names["angular_cmd"], pt, icr_correction
            ).items():
                cmd[n] = extract_data(
                    pairs,
                    is_reference=True,
                    tail_offsets=rotation_offsets[tp][pt.replace(tp, "")],
                )
            for i, wheel in enumerate(["fl", "fr", "rl", "rr"]):
                for n, pairs in get_data(
                    d, topic_names[f"wheel_{wheel}_velocity"], pt, icr_correction
                ).items():
                    velocity[n + wheel], _ = extract_data(
                        pairs,
                        is_reference=False,
                        x_reference=cmd[n][1][0],
                        x_range=cmd[n][1][1],
                    )
            for controller in controllers:
                if len(velocity[controller + "fr"]) != 0:
                    ax[2 if "_ccw" in pt else 0, rotation_types.index(tp)].scatter(
                        np.concatenate([v[1] for v in velocity[controller + "fr"]]),
                        np.concatenate([v[1] for v in velocity[controller + "fl"]]),
                        s=scattersize * scattersize_scale,
                        color=colors[controller][0],
                        label=controller_labels[controllers.index(controller)],
                    )
                    ax[3 if "_ccw" in pt else 1, rotation_types.index(tp)].scatter(
                        np.concatenate([v[1] for v in velocity[controller + "rr"]]),
                        np.concatenate([v[1] for v in velocity[controller + "rl"]]),
                        s=scattersize * scattersize_scale,
                        color=colors[controller][0],
                        label=controller_labels[controllers.index(controller)],
                    )

        ax[0, rotation_types.index(tp)].set_title(
            rotation_names[rotation_types.index(tp)], fontsize=fontsize * fontsize_scale
        )

    fig.suptitle("In-place Rotations", fontsize=fontsize * fontsize_scale)
    for x in itertools.chain(*[x.flat for x in ax]):
        x.grid(True, which="both", axis="both")
        x.minorticks_on()
        x.set_aspect("equal", "box")
        x.tick_params(axis="x", labelsize=fontsize * fontsize_scale)
        x.tick_params(axis="y", labelsize=fontsize * fontsize_scale)
        # 18.5 with goal_dir
        x.set_xlim([-12.5, 12.5])
        x.set_ylim([-12.5, 12.5])

    for x in ax[:, 0].flat:
        x.set_ylabel(
            r"$\omega_{\text{left}}$ [$\frac{\mathrm{rad}}{\mathrm{s}}$]",
            fontsize=fontsize * fontsize_scale,
        )
    for x in ax[3, :].flat:
        x.set_xlabel(
            r"$\omega_{\text{right}}$ [$\frac{\mathrm{rad}}{\mathrm{s}}$]",
            fontsize=fontsize * fontsize_scale,
        )

    leg = ax[0, 0].legend(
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
    for leg_handle in leg.legend_handles:
        leg_handle.set_sizes([scattersize * scattersize_scale * 20])

    figure_file = Path(args.path, "images", f"rotations_wheels_scatter.{file_format}")
    fig.tight_layout()
    fig.savefig(
        fname=figure_file.as_posix(),
        format=file_format,
        bbox_inches="tight",
        pad_inches=0.0,
    )
    logger.info(f"saved to: {figure_file}")
    if not args.show:
        plt.close()


def plot_circles_wheels_scatter(args):
    plot_scale: float = 1.0
    axes = {
        circle_parts[0]: ((0, 0), (1, 0)),
        circle_parts[1]: ((0, 1), (1, 1)),
        circle_parts[2]: ((2, 0), (3, 0)),
        circle_parts[3]: ((2, 1), (3, 1)),
    }
    fig, ax = [], []
    for _ in range(len(circle_types)):
        f, a = plt.subplots(
            4, 2, figsize=[sz * plot_scale for sz in plt.rcParams["figure.figsize"]]
        )
        fig.append(f)
        ax.append(a)

    for tp, d_type in load_experiment(args.path + "/circle/", args.reload).items():
        if tp not in circle_types:
            continue
        for pt, d in d_type.items():
            cmd = {}
            velocity = {}
            for n, pairs in get_data(
                d, topic_names["angular_cmd"], pt, icr_correction
            ).items():
                cmd[n] = extract_data(
                    pairs,
                    is_reference=True,
                    tail_offsets=circle_offsets[tp][pt.replace(tp, "")],
                )
            for i, wheel in enumerate(["fl", "fr", "rl", "rr"]):
                for n, pairs in get_data(
                    d, topic_names[f"wheel_{wheel}_velocity"], pt, icr_correction
                ).items():
                    velocity[n + wheel], _ = extract_data(
                        pairs,
                        is_reference=False,
                        x_reference=cmd[n][1][0],
                        x_range=cmd[n][1][1],
                    )
            for controller in controllers:
                if len(velocity[controller + "fr"]) != 0:
                    ax[circle_types.index(tp)][axes[pt.replace(tp, "")][0]].scatter(
                        np.concatenate([v[1] for v in velocity[controller + "fr"]]),
                        np.concatenate([v[1] for v in velocity[controller + "fl"]]),
                        s=1,
                        color=colors[controller][0],
                    )
                    ax[circle_types.index(tp)][axes[pt.replace(tp, "")][1]].scatter(
                        np.concatenate([v[1] for v in velocity[controller + "rr"]]),
                        np.concatenate([v[1] for v in velocity[controller + "rl"]]),
                        s=1,
                        color=colors[controller][0],
                    )

        fig[circle_types.index(tp)].suptitle(tp)

    for x in itertools.chain(*[x.flat for x in ax]):
        x.grid(True, which="both", axis="both")
        x.minorticks_on()
        x.set_aspect("equal", "box")
        x.set_xlim([-17.5, 17.5])
        x.set_ylim([-17.5, 17.5])
        x.legend()

    for x in ax:
        x[axes[circle_parts[0]][0]].set_title("Clockwise Forward")
        x[axes[circle_parts[0]][0]].set_ylabel(r"$\omega_{left}$ [$\frac{rad}{s}$]")
        x[axes[circle_parts[0]][1]].set_ylabel(r"$\omega_{left}$ [$\frac{rad}{s}$]")
        x[axes[circle_parts[1]][0]].set_title("Clockwise Backward")
        x[axes[circle_parts[2]][0]].set_title("Counter-Clockwise Forward")
        x[axes[circle_parts[2]][0]].set_ylabel(r"$\omega_{left}$ [$\frac{rad}{s}$]")
        x[axes[circle_parts[2]][1]].set_ylabel(r"$\omega_{left}$ [$\frac{rad}{s}$]")
        x[axes[circle_parts[2]][1]].set_xlabel("Time [s]")
        x[axes[circle_parts[3]][0]].set_title("Counter-Clockwise Backward")
        x[axes[circle_parts[3]][1]].set_xlabel("Time [s]")

    for i, f in enumerate(fig):
        figure_file = Path(
            args.path,
            "images",
            f"circles_{circle_types[i]}_wheels_scatter.{file_format}",
        )
        f.tight_layout()
        f.savefig(
            fname=figure_file.as_posix(),
            format=file_format,
            bbox_inches="tight",
            pad_inches=0.0,
        )
        logger.info(f"saved to: {figure_file}")
    if not args.show:
        plt.close()


def plot_simulation_wheels_scatter(args):
    fontsize_scale: float = 1.4
    scattersize_scale: float = 1.0
    plot_scale: float = 2.6
    axes = {
        simulation_controllers[0]: ((0, 0), (1, 0)),
        simulation_controllers[1]: ((0, 1), (1, 1)),
        simulation_controllers[2]: ((0, 2), (1, 2)),
        simulation_controllers[3]: ((2, 0), (3, 0)),
        simulation_controllers[4]: ((2, 1), (3, 1)),
        simulation_controllers[5]: ((2, 2), (3, 2)),
        simulation_controllers[6]: ((2, 3), (3, 3)),
    }
    fig, ax = plt.subplots(
        4,
        len(simulation_controllers[3:]),
        figsize=[sz * plot_scale for sz in plt.rcParams["figure.figsize"]],
    )
    for x in itertools.chain(*[ax[0, 3:].flat, ax[1, 3:].flat]):
        x.set_axis_off()

    for tp, d_type in load_experiment(
        args.path + "/simulation/", args.reload, simulation=True
    ).items():
        if tp not in simulation_types:
            continue
        for pt, d in d_type.items():
            cmd = {}
            speed = {}
            if int(os.getenv("DEBUG", "0")) == 2:
                plt.figure(f"debug_{pt}")
            for n, pairs in get_data(
                d,
                simulation_topic_names[
                    "angular_cmd" if "_cw" in pt or "_ccw" in pt else "linear_cmd"
                ],
                pt,
                icr_correction,
            ).items():
                cmd[n] = extract_data(
                    pairs,
                    is_reference=True,
                    tail_offsets=simulation_offsets[tp][pt.replace(tp, "")],
                )
            for wheel in ["fl", "fr", "rl", "rr"]:
                for n, pairs in get_data(
                    d,
                    simulation_topic_names[f"wheel_{wheel}_speed"],
                    pt,
                    icr_correction,
                ).items():
                    speed[n + wheel], _ = extract_data(
                        pairs,
                        is_reference=False,
                        x_reference=cmd[n][1][0],
                        x_range=cmd[n][1][1],
                    )
            for controller in simulation_controllers:
                if len(speed[controller + "fr"]) != 0:
                    min_size = np.min(
                        [
                            len(speed[controller + "fr"][0][1]),
                            len(speed[controller + "fl"][0][1]),
                        ]
                    )
                    ax[axes[controller][0]].scatter(
                        np.concatenate(
                            [v[1] * 2.0 * np.pi for v in speed[controller + "fr"]]
                        )[:min_size],
                        np.concatenate(
                            [v[1] * 2.0 * np.pi for v in speed[controller + "fl"]]
                        )[:min_size],
                        s=scattersize * scattersize_scale,
                        color=simulation_colors[pt.replace(tp, "")][0],
                        label=simulation_labels[
                            simulation_parts.index(pt.replace(tp, ""))
                        ],
                    )
                    min_size = np.min(
                        [
                            len(speed[controller + "rr"][0][1]),
                            len(speed[controller + "rl"][0][1]),
                        ]
                    )
                    ax[axes[controller][1]].scatter(
                        np.concatenate(
                            [v[1] * 2.0 * np.pi for v in speed[controller + "rr"]]
                        )[:min_size],
                        np.concatenate(
                            [v[1] * 2.0 * np.pi for v in speed[controller + "rl"]]
                        )[:min_size],
                        s=scattersize * scattersize_scale,
                        color=simulation_colors[pt.replace(tp, "")][0],
                        label=simulation_labels[
                            simulation_parts.index(pt.replace(tp, ""))
                        ],
                    )
                    ax[axes[controller][0]].set_title(
                        simulation_controller_names[
                            simulation_controllers.index(controller)
                        ]
                        + "\nFront Axle",
                        fontsize=fontsize * fontsize_scale,
                    )
                    ax[axes[controller][1]].set_title(
                        "Rear Axle", fontsize=fontsize * fontsize_scale
                    )

    for x in itertools.chain(*[x.flat for x in ax]):
        x.grid(True, which="both", axis="both")
        x.minorticks_on()
        x.set_aspect("equal", "box")
        x.tick_params(axis="x", labelsize=fontsize * fontsize_scale)
        x.tick_params(axis="y", labelsize=fontsize * fontsize_scale)

    for x in ax[:, 0].flat:
        x.set_ylabel(
            r"$\omega_{\text{left}}$ [$\frac{\mathrm{rad}}{\mathrm{s}}$]",
            fontsize=fontsize * fontsize_scale,
        )
    for x in ax[-1, :].flat:
        x.set_xlabel(
            r"$\omega_{\text{right}}$ [$\frac{\mathrm{rad}}{\mathrm{s}}$]",
            fontsize=fontsize * fontsize_scale,
        )
    leg = ax[0, -1].legend(
        ax[0, 0].get_legend_handles_labels()[0],
        ax[0, 0].get_legend_handles_labels()[1],
        handlelength=0.5,
        borderpad=0.05,
        labelspacing=0.2,
        fontsize=fontsize * fontsize_scale * 0.85,
        columnspacing=0.2,
        handletextpad=0.2,
        # loc="upper left",
        # ncol=1,
        # bbox_to_anchor=(0.0, 0.5),
        # bbox_transform=fig.transFigure,
    )
    for leg_handle in leg.legend_handles:
        leg_handle.set_sizes([scattersize * scattersize_scale * 100])

    figure_file = Path(
        args.path,
        "images",
        f"simulation_wheels_scatter.{file_format}",
    )
    fig.tight_layout(w_pad=-25)
    fig.savefig(
        fname=figure_file.as_posix(),
        format=file_format,
        bbox_inches="tight",
        pad_inches=0.0,
    )
    logger.info(f"saved to: {figure_file}")
    if not args.show:
        plt.close()


def plot_rotations_wheels_scatter1(args, type: str):
    fontsize_scale: float = 1.0
    scattersize_scale: float = 1.0
    plot_scale: float = 1.0
    fig, ax = plt.subplots(
        2,
        2,
        figsize=[sz * plot_scale for sz in plt.rcParams["figure.figsize"]],
    )

    for tp, d_type in load_experiment(args.path + "/rotation/", args.reload).items():
        if tp != type:
            continue
        for pt, d in d_type.items():
            cmd = {}
            velocity = {}
            for n, pairs in get_data(
                d, topic_names["angular_cmd"], pt, icr_correction
            ).items():
                cmd[n] = extract_data(
                    pairs,
                    is_reference=True,
                    tail_offsets=rotation_offsets[tp][pt.replace(tp, "")],
                )
            for i, wheel in enumerate(["fl", "fr", "rl", "rr"]):
                for n, pairs in get_data(
                    d, topic_names[f"wheel_{wheel}_velocity"], pt, icr_correction
                ).items():
                    velocity[n + wheel], _ = extract_data(
                        pairs,
                        is_reference=False,
                        x_reference=cmd[n][1][0],
                        x_range=cmd[n][1][1],
                    )
            for controller in controllers:
                if len(velocity[controller + "fr"]) != 0:
                    ax[0, rotation_parts.index(pt.replace(tp, ""))].scatter(
                        np.concatenate([v[1] for v in velocity[controller + "fr"]]),
                        np.concatenate([v[1] for v in velocity[controller + "fl"]]),
                        s=scattersize * scattersize_scale,
                        color=colors[controller][0],
                        label=controller_labels[controllers.index(controller)],
                    )
                    ax[1, rotation_parts.index(pt.replace(tp, ""))].scatter(
                        np.concatenate([v[1] for v in velocity[controller + "rr"]]),
                        np.concatenate([v[1] for v in velocity[controller + "rl"]]),
                        s=scattersize * scattersize_scale,
                        color=colors[controller][0],
                        label=controller_labels[controllers.index(controller)],
                    )
            ax[0, rotation_parts.index(pt.replace(tp, ""))].set_title(
                rotation_part_names[rotation_parts.index(pt.replace(tp, ""))]
                + "\nFront Axle",
                fontsize=fontsize * fontsize_scale,
            )
            ax[1, rotation_parts.index(pt.replace(tp, ""))].set_title(
                "Rear Axle", fontsize=fontsize * fontsize_scale
            )

    for x in itertools.chain(*[x.flat for x in ax]):
        x.grid(True, which="both", axis="both")
        x.minorticks_on()
        x.set_aspect("equal", "box")
        x.tick_params(axis="x", labelsize=fontsize * fontsize_scale)
        x.tick_params(axis="y", labelsize=fontsize * fontsize_scale)
        axmax = np.max(np.abs(x.get_xlim() + x.get_ylim()))
        print(f"{axmax=}")
        x.set_xlim([-axmax, axmax])
        x.set_ylim([-axmax, axmax])

    for x in ax[:, 0].flat:
        x.set_ylabel(
            r"$\omega_{\text{left}}$ [$\frac{\mathrm{rad}}{\mathrm{s}}$]",
            fontsize=fontsize * fontsize_scale,
        )
    for x in ax[-1, :].flat:
        x.set_xlabel(
            r"$\omega_{\text{right}}$ [$\frac{\mathrm{rad}}{\mathrm{s}}$]",
            fontsize=fontsize * fontsize_scale,
        )

    leg = ax[1, 1].legend(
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
    for leg_handle in leg.legend_handles:
        leg_handle.set_sizes([scattersize * scattersize_scale * 20])

    figure_file = Path(
        args.path, "images", f"rotations_{type}_wheels_scatter1.{file_format}"
    )
    fig.tight_layout()
    fig.savefig(
        fname=figure_file.as_posix(),
        format=file_format,
        bbox_inches="tight",
        pad_inches=0.0,
    )
    logger.info(f"saved to: {figure_file}")
    if not args.show:
        plt.close()


def plot_rotations1(args, part: str, full: bool = True):
    fontsize_scale: float = 1.3
    linewidth_scale: float = 1.3
    plot_scale: float = 2.0
    fig, ax = plt.subplots(
        3, 1, figsize=[sz * plot_scale for sz in plt.rcParams["figure.figsize"]]
    )
    for x in ax[1:]:
        x.set_axis_off()

    for tp, d_type in load_experiment(args.path + "/rotation/", args.reload).items():
        if tp not in rotation_types:
            continue
        for pt, d in d_type.items():
            if pt != part:
                continue
            cmd = {}
            x_reference = {}
            angular_imu = {}
            angular_odom = {}
            for n, pairs in get_data(
                d, topic_names["angular_cmd"], pt, icr_correction
            ).items():
                x_reference[n] = [x[0] for x, _ in pairs]
                cmd[n] = extract_data(
                    pairs,
                    is_reference=True,
                    tail_offsets=rotation_offsets[tp][pt.replace(tp, "")],
                )
                xy = pairs if full else cmd[n][0]
                plot(
                    ax=ax[0],
                    xy=xy,
                    color=colors[n][1],
                    label=controller_labels[controllers.index(n)] + " Goal",
                    linewidth=linewidth * linewidth_scale,
                    x_relative=x_relative if full else False,
                    zorder=3,
                )
            for n, pairs in get_data(
                d, topic_names["angular_odom"], pt, icr_correction
            ).items():
                angular_odom[n] = (
                    pairs
                    if full
                    else extract_data(
                        pairs,
                        is_reference=False,
                        x_reference=cmd[n][1][0],
                        x_range=cmd[n][1][1],
                    )[0]
                )
                plot(
                    ax=ax[0],
                    xy=angular_odom[n],
                    color=colors[n][1],
                    label=controller_labels[controllers.index(n)] + " EKF",
                    linewidth=linewidth * linewidth_scale,
                    linestyle="--",
                    x_relative=x_relative if full else False,
                    x_reference=x_reference[n] if full else None,
                    zorder=1,
                )
            for n, pairs in get_data(
                d, topic_names["angular_imu"], pt, icr_correction
            ).items():
                angular_imu[n] = (
                    pairs
                    if full
                    else extract_data(
                        pairs,
                        is_reference=False,
                        x_reference=cmd[n][1][0],
                        x_range=cmd[n][1][1],
                    )[0]
                )
                plot(
                    ax=ax[0],
                    xy=angular_imu[n],
                    color=colors[n][0],
                    label=controller_labels[controllers.index(n)] + " GNSS",
                    linewidth=linewidth * linewidth_scale,
                    x_relative=x_relative if full else False,
                    x_reference=x_reference[n] if full else None,
                    zorder=2,
                )

    for x in ax.flat:
        x.grid(True, which="both", axis="both")
        x.minorticks_on()
        x.tick_params(axis="x", labelsize=fontsize * fontsize_scale)
        x.tick_params(axis="y", labelsize=fontsize * fontsize_scale)
    ax[0].set_ylabel(
        r"$\omega_{z}$ [$\frac{\mathrm{rad}}{\mathrm{s}}$]",
        fontsize=fontsize * fontsize_scale,
    )
    ax[0].set_xlabel("Time [s]", fontsize=fontsize * fontsize_scale)
    leg = ax[0].legend(
        # handlelength=0.5,
        borderpad=0.05,
        labelspacing=0.2,
        fontsize=fontsize * fontsize_scale * 0.75,
        columnspacing=0.2,
        handletextpad=0.2,
        # loc="upper right",
        ncol=3,
        # bbox_to_anchor=(0.5, 0.0),
        # bbox_transform=fig.transFigure,
    )
    for leg_line in leg.get_lines():
        leg_line.set_linewidth(linewidth * linewidth_scale * 1.25)
    ax[0].set_xlim([1.0, 67.0])

    figure_file = Path(args.path, "images", f"rotations1_{part}.{file_format}")
    fig.tight_layout()
    fig.savefig(
        fname=figure_file.as_posix(),
        format=file_format,
        bbox_inches="tight",
        pad_inches=0.0,
    )
    logger.info(f"saved to: {figure_file}")
    if not args.show:
        plt.close()


def plot_videos1(args, part: str, full: bool = True):
    fontsize_scale: float = 1.3
    linewidth_scale: float = 1.3
    plot_scale: float = 2.0
    xlim_edge_offset: np.ndarray = np.array([-1.0, 1.0])
    ax_linear, ax_angular = 0, 1
    fig, ax = plt.subplots(
        3,
        1,
        sharex=True,
        gridspec_kw={"hspace": 0.05},
        figsize=figsize_video[part],
    )
    for x in ax[2:]:
        x.set_axis_off()

    for tp, d_type in load_experiment(args.path + "/video/", args.reload).items():
        if tp not in video_types:
            continue
        for pt, d in d_type.items():
            if pt != part:
                continue
            cmd_linear, cmd_angular = {}, {}
            x_reference_linear, x_reference_angular = {}, {}
            linear_ground, linear_down, angular_imu = {}, {}, {}
            linear_odom, angular_odom = {}, {}
            for n, pairs in get_data(
                d, topic_names["linear_cmd"], pt, icr_correction
            ).items():
                x_reference_linear[n] = [x[0] for x, _ in pairs]
                cmd_linear[n] = extract_data(pairs, is_reference=True)
                xy = pairs if full else cmd_linear[n][0]
                plot(
                    ax=ax[ax_linear],
                    xy=xy,
                    color=colors[n][1],
                    label="Goal",
                    linewidth=linewidth * linewidth_scale,
                    x_relative=x_relative if full else False,
                    zorder=3,
                )
            for n, pairs in get_data(
                d, topic_names["linear_odom"], pt, icr_correction
            ).items():
                linear_odom[n] = (
                    pairs
                    if full
                    else extract_data(
                        pairs,
                        is_reference=False,
                        x_reference=cmd_linear[n][1][0],
                        x_range=cmd_linear[n][1][1],
                    )[0]
                )
                plot(
                    ax=ax[ax_linear],
                    xy=linear_odom[n],
                    color=colors[n][1],
                    label="EKF",
                    linewidth=linewidth * linewidth_scale,
                    linestyle="--",
                    x_relative=x_relative if full else False,
                    x_reference=x_reference_linear[n] if full else None,
                    zorder=1,
                )
            for n, pairs in get_data(
                d, topic_names["linear_ground"], pt, icr_correction
            ).items():
                linear_ground[n] = (
                    pairs
                    if full
                    else extract_data(
                        pairs,
                        is_reference=False,
                        x_reference=cmd_linear[n][1][0],
                        x_range=cmd_linear[n][1][1],
                    )[0]
                )
            for n, pairs in get_data(
                d, topic_names["linear_down"], pt, icr_correction
            ).items():
                linear_down[n] = (
                    pairs
                    if full
                    else extract_data(
                        pairs,
                        is_reference=False,
                        x_reference=cmd_linear[n][1][0],
                        x_range=cmd_linear[n][1][1],
                    )[0]
                )
            for n in reversed(controllers):
                # o[1] sign for goaldir to approximately recover the motion reversal
                linear_odom_slice = [
                    (
                        o[0][:: int(len(o[0]) / len(g[0]))][: len(g[0])],
                        o[1][:: int(len(o[1]) / len(g[1]))][: len(g[1])],
                    )
                    for g, o in zip(linear_ground[n], linear_odom[n])
                ]
                xy = [
                    (g[0], np.sqrt((g[1] ** 2) + (d[1] ** 2)) * np.sign(o[1]))
                    for g, d, o in zip(
                        linear_ground[n], linear_down[n], linear_odom_slice
                    )
                ]
                plot(
                    ax=ax[ax_linear],
                    xy=xy,
                    color=colors[n][0],
                    label="GNSS",
                    linewidth=linewidth * linewidth_scale,
                    x_relative=x_relative if full else False,
                    x_reference=x_reference_linear[n] if full else None,
                    zorder=2,
                )
            for n, pairs in get_data(
                d, topic_names["angular_cmd"], pt, icr_correction
            ).items():
                x_reference_angular[n] = [x[0] for x, _ in pairs]
                cmd_angular[n] = extract_data(pairs, is_reference=True)
                xy = pairs if full else cmd_angular[n][0]
                plot(
                    ax=ax[ax_angular],
                    xy=xy,
                    color=colors[n][1],
                    label="Goal",
                    linewidth=linewidth * linewidth_scale,
                    x_relative=x_relative if full else False,
                    zorder=3,
                )
            for n, pairs in get_data(
                d, topic_names["angular_odom"], pt, icr_correction
            ).items():
                angular_odom[n] = (
                    pairs
                    if full
                    else extract_data(
                        pairs,
                        is_reference=False,
                        x_reference=cmd_angular[n][1][0],
                        x_range=cmd_angular[n][1][1],
                    )[0]
                )
                plot(
                    ax=ax[ax_angular],
                    xy=angular_odom[n],
                    color=colors[n][1],
                    label="EKF",
                    linewidth=linewidth * linewidth_scale,
                    linestyle="--",
                    x_relative=x_relative if full else False,
                    x_reference=x_reference_angular[n] if full else None,
                    zorder=1,
                )
            for n, pairs in get_data(
                d, topic_names["angular_imu"], pt, icr_correction
            ).items():
                angular_imu[n] = (
                    pairs
                    if full
                    else extract_data(
                        pairs,
                        is_reference=False,
                        x_reference=cmd_angular[n][1][0],
                        x_range=cmd_angular[n][1][1],
                    )[0]
                )
                plot(
                    ax=ax[ax_angular],
                    xy=angular_imu[n],
                    color=colors[n][0],
                    label="IMU",
                    linewidth=linewidth * linewidth_scale,
                    x_relative=x_relative if full else False,
                    x_reference=x_reference_angular[n] if full else None,
                    zorder=2,
                )

    for x in ax[:2].flat:
        x.grid(True, which="both", axis="both")
        x.minorticks_on()
        x.tick_params(axis="x", labelsize=fontsize * fontsize_scale)
        x.tick_params(axis="y", labelsize=fontsize * fontsize_scale)
        leg = x.legend(
            # handlelength=0.5,
            borderpad=0.05,
            labelspacing=0.2,
            fontsize=fontsize * fontsize_scale * 0.75,
            columnspacing=0.2,
            handletextpad=0.2,
            loc=f"{'upper' if abs(x.get_ylim()[1]) > abs(x.get_ylim()[0]) else 'lower'} left",
            # ncol=2,
            # bbox_to_anchor=(0.5, 0.0),
            # bbox_transform=fig.transFigure,
        )
        for leg_line in leg.get_lines():
            leg_line.set_linewidth(linewidth * linewidth_scale * 1.25)
    ax[ax_linear].set_ylabel(
        r"$v_{x}$ [$\frac{\mathrm{m}}{\mathrm{s}}$]",
        fontsize=fontsize * fontsize_scale,
    )
    ax[ax_angular].set_ylabel(
        r"$\omega_{z}$ [$\frac{\mathrm{rad}}{\mathrm{s}}$]",
        fontsize=fontsize * fontsize_scale,
    )
    ax[1].tick_params(labelbottom=True)
    ax[1].set_xlabel("Time [s]", fontsize=fontsize * fontsize_scale)
    ax[0].set_xlim(xlim_video[part] + xlim_edge_offset)

    figure_file = Path(args.path, "images", f"videos1_{part}.{file_format}")
    fig.tight_layout()
    fig.savefig(
        fname=figure_file.as_posix(),
        format=file_format,
        bbox_inches="tight",
        pad_inches=0.0,
    )
    logger.info(f"saved to: {figure_file}")
    if not args.show:
        plt.close()


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--path", type=str, required=True)
    parser.add_argument("--reload", action="store_true", default=False)
    parser.add_argument("--show", action="store_true", default=False)
    parser.add_argument("--split", action="store_true", default=False)
    parser.add_argument("--hills", action="store_true", default=False)
    parser.add_argument("--hills1", action="store_true", default=False)
    parser.add_argument("--rotations", action="store_true", default=False)
    parser.add_argument("--rotations1", action="store_true", default=False)
    parser.add_argument("--circles", action="store_true", default=False)
    parser.add_argument("--hills-stats", action="store_true", default=False)
    parser.add_argument("--rotations-stats", action="store_true", default=False)
    parser.add_argument("--circles-stats", action="store_true", default=False)
    parser.add_argument("--circles-stats-merged", action="store_true", default=False)
    parser.add_argument("--hills-wheels", action="store_true", default=False)
    parser.add_argument("--hills-wheels-scatter", action="store_true", default=False)
    parser.add_argument("--rotations-wheels", action="store_true", default=False)
    parser.add_argument("--rotations-wheels1", action="store_true", default=False)
    parser.add_argument(
        "--rotations-wheels-scatter", action="store_true", default=False
    )
    parser.add_argument(
        "--rotations-wheels-scatter1", action="store_true", default=False
    )
    parser.add_argument("--circles-wheels", action="store_true", default=False)
    parser.add_argument("--circles-wheels-scatter", action="store_true", default=False)
    parser.add_argument("--hills-gps", action="store_true", default=False)
    parser.add_argument("--rotations-gps", action="store_true", default=False)
    parser.add_argument("--circles-gps", action="store_true", default=False)
    parser.add_argument("--circles-gps1", action="store_true", default=False)
    parser.add_argument("--autonomy-gps", action="store_true", default=False)
    parser.add_argument("--autonomy-gps1", action="store_true", default=False)
    parser.add_argument("--autonomy-gps1-3d", action="store_true", default=False)
    parser.add_argument("--simulation", action="store_true", default=False)
    parser.add_argument("--videos", action="store_true", default=False)
    parser.add_argument("--all", action="store_true", default=False)
    args = parser.parse_args()

    hill_types: List[str] = [
        "difficult_hill",
        "hill_sequence",
        "long_hill",
        "hill_sideways",
    ]
    rotation_types: List[str] = [
        "floor",
        "concrete",
        "gravel",
        "small_grass",
        "small_grass_gradual",
        # "medium_grass",
    ]
    circle_types: List[str] = ["circle_inclined", "circle_small_grass"]
    autonomy_types: List[str] = ["autonomy"]
    simulation_types: List[str] = ["simulation"]
    video_types: List[str] = [
        "difficult_hill_video",
        "hill_sideways_video",
        "gravel_video",
        "small_grass_video",
        "circle_inclined_video",
    ]
    hill_parts: List[str] = [
        "_forward",
        "_backward",
        "_forward_down",
        "_backward_down",
    ]
    rotation_parts: List[str] = ["_cw", "_ccw"]
    circle_parts: List[str] = ["_cw", "_backward_cw", "_ccw", "_backward_ccw"]
    autonomy_parts: List[str] = ["_a", "_b", "_c"]
    simulation_parts: List[str] = ["_forward", "_backward", "_cw", "_ccw"]
    video_parts: List[str] = [
        "_forward",
        "_backward",
        "_forward_down",
        "_cw",
        "_ccw",
        "_backward_cw",
    ]
    controllers: List[str] = ["agent_goal", "agent_goal_dir", "kinematics"]
    simulation_controllers: List[str] = [
        "consistac",
        "dipo",
        "ddiffpg",
        "tdipoa",
        "tdipox",
        "dtdiffpga",
        "dtdiffpgx",
    ]

    icr_correction: bool = True
    icr_coefficient: float = 1 / 0.655
    x_relative: bool = True
    interpolation: str = "linear"

    # Torque Constant (Kt) - torque per Ampere of current [Nm/A]
    # Back-EMF constant (Ke) - in SI units [V/(rad/s)]
    #  - numerically equal: Kt = Ke
    #  - Kt should use peak phase current
    #  - Ke should use RMS phase current
    K_e_motor: float = 1.0  # [V/1000 RPM]
    K_t_motor: float = np.sqrt(3) * ((K_e_motor / 1000) * 60) / (2 * np.pi)
    # Internal Phase Resistance
    R_s_motor, R_r_motor = 1.0, 1.0
    # 3 * (I_q/(np.sqrt(2)))**2 * R_phase -> 1.5 * I_q**2 * R_phase
    # R_l2l or R_2ph = 2 * R_phase -> 3 * (I_q/(np.sqrt(2)))**2 * (R_2ph / 2) -> 0.75 * I_q**2 * R_2ph
    R_motor: float = R_s_motor + R_r_motor

    c = plt.rcParams["axes.prop_cycle"].by_key()["color"]  # theme default
    c1 = sns.color_palette("deep")
    c2 = sns.color_palette("pastel")
    colors = {
        controllers[0]: (c1[0], c2[0]),
        controllers[1]: (c1[1], c2[1]),
        controllers[2]: (c1[2], c2[2]),
    }
    simulation_colors = {
        simulation_parts[0]: (c1[0], c2[0]),
        simulation_parts[1]: (c1[1], c2[1]),
        simulation_parts[2]: (c1[2], c2[2]),
        simulation_parts[3]: (c1[3], c2[3]),
    }

    file_format: str = "png"
    linewidth: float = 2.0
    alpha: float = 0.2
    fontsize: float = 15.0
    markersize: float = 10
    scattersize: float = 1.0
    stats_marker: List[str] = ["_", "X"]
    stats_markersize: List[int] = [150, 100]
    stats_markerwidth: List[float] = [3.5, 0.0]
    algo_offsets: Dict[str, float] = {
        controllers[0]: -0.15,
        controllers[1]: 0.0,
        controllers[2]: 0.15,
    }
    hill_part_positions: List[float] = [0.0, 1.0, 0.0, 1.0]
    rotation_part_positions: List[float] = [0.0, 1.0]
    circle_part_positions: List[float] = [0.0, 1.0, 2.0, 3.0]
    stats_marker_labels: List[str] = ["MAE", "Absolute Offset"]
    controller_labels: List[str] = ["DiTLoCo", "DiTLoCo+EKF", "Kinematics"]
    hill_labels: List[str] = ["+", "-"]
    rotation_labels: List[str] = ["-", "+"]
    circle_labels: List[str] = ["+\n-", "-\n-", "+\n+", "-\n+"]
    simulation_labels: List[str] = [
        "Forward",
        "Backward",
        "Clockwise",
        "Counter-Clockwise",
    ]
    hill_names: List[str] = ["Short", "Sequence", "Long", "Diagonal"]
    rotation_names: List[str] = [
        "Floor",
        "Concrete",
        "Gravel",
        "Grass/Soil",
        "Grass/Soil*",
    ]
    rotation_part_names: List[str] = ["Clockwise", "Counter-Clockwise"]
    circle_names: List[str] = ["Inclined on Hill", "Level on Grass/Soil"]
    simulation_controller_names: List[str] = [
        "Consistency-AC",
        "DIPO",
        "DDiffPG",
        "TDIPO (adaLN)*",
        "TDIPO (X-ATTN)*",
        "DTDiffPG (adaLN)*",
        "DTDiffPG (X-ATTN)*",
    ]

    # (12.8, 9.6)
    figsize_video = {
        video_types[0] + video_parts[0]: (10.8, 6.0),
        video_types[1] + video_parts[1]: (10.8, 6.0),
        video_types[1] + video_parts[2]: (10.8, 6.0),
        video_types[2] + video_parts[3]: (19.2, 6.0),
        video_types[3] + video_parts[4]: (19.2, 6.0),
        video_types[4] + video_parts[3]: (19.2, 6.0),
        video_types[4] + video_parts[5]: (19.2, 6.0),
    }
    xlim_video = {
        video_types[0] + video_parts[0]: [1.57, 10.57],  # video -> 4-13s
        video_types[1] + video_parts[1]: [4.15, 22.15],  # video -> 2-20s
        video_types[1] + video_parts[2]: [5.43, 22.43],  # video -> 3-20s
        video_types[2] + video_parts[3]: [35.35, 75.35],  # video -> 13-53s
        video_types[3] + video_parts[4]: [18.54, 55.54],  # video -> 5-42s
        video_types[4] + video_parts[3]: [11.42, 39.42],  # video -> 10-38s
        video_types[4] + video_parts[5]: [7.12, 29.12],  # video -> 15-37s
    }

    # (2.0, 0.7)
    hill_offsets = {
        hill_types[0]: {
            hill_parts[0]: (1.8, 0.1),
            hill_parts[1]: (1.8, 0.1),
            hill_parts[2]: (1.0, 0.3),
            hill_parts[3]: (1.5, 0.2),
        },
        hill_types[1]: {
            # start -> 2.5 for goal_dir
            hill_parts[0]: (2.1, 0.1),
            # start -> 2.1 for goal_dir
            hill_parts[1]: (1.9, 0.5),
            # start -> 2.5 for goal_dir
            hill_parts[2]: (1.9, 0.1),
            hill_parts[3]: (2.0, 0.2),
        },
        hill_types[2]: {
            hill_parts[0]: (2.1, 0.8),
            hill_parts[1]: (2.3, 0.2),
            hill_parts[2]: (2.1, 0.5),
            hill_parts[3]: (2.5, 0.2),
        },
        hill_types[3]: {
            hill_parts[0]: (2.4, 0.1),
            hill_parts[1]: (2.5, 0.1),
            hill_parts[2]: (2.0, 0.1),
            hill_parts[3]: (1.4, 0.1),
        },
    }
    # (5.4, 0.2)
    rotation_offsets = {
        rotation_types[0]: {
            rotation_parts[0]: (2.6, 0.2),
            rotation_parts[1]: (4.2, 0.1),
        },
        # cw start -> 2.4 for goal_dir
        rotation_types[1]: {
            rotation_parts[0]: (2.0, 0.1),
            rotation_parts[1]: (3.0, 0.1),
        },
        rotation_types[2]: {
            rotation_parts[0]: (2.5, 0.1),
            rotation_parts[1]: (2.9, 0.2),
        },
        rotation_types[3]: {
            rotation_parts[0]: (2.7, 0.1),
            rotation_parts[1]: (5.4, 0.2),
        },
        rotation_types[4]: {
            rotation_parts[0]: (0.5, 0.1),
            rotation_parts[1]: (1.0, 0.1),
        },
    }
    # (1.9, 0.1)
    circle_offsets = {
        circle_types[0]: {
            circle_parts[0]: (2.2, 0.1),
            circle_parts[1]: (1.6, 0.1),
            circle_parts[2]: (2.5, 0.1),
            circle_parts[3]: (2.5, 0.1),
        },
        circle_types[1]: {
            circle_parts[0]: (1.6, 0.1),
            circle_parts[1]: (1.9, 0.1),
            circle_parts[2]: (1.8, 0.1),
            circle_parts[3]: (7.1, 0.1),
        },
    }
    simulation_offsets = {
        simulation_types[0]: {
            simulation_parts[0]: (0.001, 0.001),
            simulation_parts[1]: (0.001, 0.0),
            simulation_parts[2]: (0.001, 0.001),
            simulation_parts[3]: (0.001, 0.001),
        }
    }

    robot_prefix: str = "/orpheusxr_1"
    chassis_prefix: str = "/chassis"
    sensors_prefix: str = "/sensors"
    localization_prefix: str = "/localization"
    gps_prefix: str = "/gps_tools"
    simulation_robot_prefix: str = "/orpheusxr_2"
    simulation_prefix: str = "/mujoco"
    topic_names = {
        "linear_ground": robot_prefix + chassis_prefix + "/gnss_velocity/ground",
        "linear_down": robot_prefix + chassis_prefix + "/gnss_velocity/down",
        "linear_cmd": robot_prefix + chassis_prefix + "/cmd_vel/linear/x",
        "linear_odom": robot_prefix
        + localization_prefix
        + "/ekf/odometry/local/twist/twist/linear/x",
        "angular_imu": robot_prefix
        + sensors_prefix
        + "/xsens_integrated/imu/angular_velocity/z",
        "angular_cmd": robot_prefix + chassis_prefix + "/cmd_vel/angular/z",
        "angular_odom": robot_prefix
        + localization_prefix
        + "/ekf/odometry/local/twist/twist/angular/z",
        "wheel_fl_velocity": robot_prefix
        + chassis_prefix
        + "/joint_states"
        + robot_prefix
        + "_front_left_wheel_joint/velocity",
        "wheel_fl_current": robot_prefix
        + chassis_prefix
        + "/joint_states"
        + robot_prefix
        + "_front_left_wheel_joint/effort",
        "wheel_fr_velocity": robot_prefix
        + chassis_prefix
        + "/joint_states"
        + robot_prefix
        + "_front_right_wheel_joint/velocity",
        "wheel_fr_current": robot_prefix
        + chassis_prefix
        + "/joint_states"
        + robot_prefix
        + "_front_right_wheel_joint/effort",
        "wheel_rl_velocity": robot_prefix
        + chassis_prefix
        + "/joint_states"
        + robot_prefix
        + "_back_left_wheel_joint/velocity",
        "wheel_rl_current": robot_prefix
        + chassis_prefix
        + "/joint_states"
        + robot_prefix
        + "_back_left_wheel_joint/effort",
        "wheel_rr_velocity": robot_prefix
        + chassis_prefix
        + "/joint_states"
        + robot_prefix
        + "_back_right_wheel_joint/velocity",
        "wheel_rr_current": robot_prefix
        + chassis_prefix
        + "/joint_states"
        + robot_prefix
        + "_back_right_wheel_joint/effort",
        "gps_odom_x": robot_prefix + gps_prefix + "/odometry/gps/pose/pose/position/x",
        "gps_odom_y": robot_prefix + gps_prefix + "/odometry/gps/pose/pose/position/y",
        "gps_odom_z": robot_prefix + gps_prefix + "/odometry/gps/pose/pose/position/z",
        "goal_pose_x": robot_prefix + "/goal_pose/pose/position/x",
        "goal_pose_y": robot_prefix + "/goal_pose/pose/position/y",
        "goal_pose_yaw": robot_prefix + "/goal_pose/pose/orientation/yaw",
        "roll": robot_prefix
        + sensors_prefix
        + "/xsens_integrated/imu/orientation/roll",
        "pitch": robot_prefix
        + sensors_prefix
        + "/xsens_integrated/imu/orientation/pitch",
        "yaw": robot_prefix + sensors_prefix + "/xsens_integrated/imu/orientation/yaw",
    }
    simulation_topic_names = {
        "linear_cmd": simulation_robot_prefix + chassis_prefix + "/cmd_vel/linear/x",
        "angular_cmd": simulation_robot_prefix + chassis_prefix + "/cmd_vel/angular/z",
        "wheel_fl_speed": simulation_robot_prefix
        + simulation_prefix
        + "/left_side/front_wheel_speed/data",
        "wheel_fl_torque": simulation_robot_prefix
        + simulation_prefix
        + "/left_side/front_wheel_torque/data",
        "wheel_fr_speed": simulation_robot_prefix
        + simulation_prefix
        + "/right_side/front_wheel_speed/data",
        "wheel_fr_torque": simulation_robot_prefix
        + simulation_prefix
        + "/right_side/front_wheel_torque/data",
        "wheel_rl_speed": simulation_robot_prefix
        + simulation_prefix
        + "/left_side/rear_wheel_speed/data",
        "wheel_rl_torque": simulation_robot_prefix
        + simulation_prefix
        + "/left_side/rear_wheel_torque/data",
        "wheel_rr_speed": simulation_robot_prefix
        + simulation_prefix
        + "/right_side/rear_wheel_speed/data",
        "wheel_rr_torque": simulation_robot_prefix
        + simulation_prefix
        + "/right_side/rear_wheel_torque/data",
    }

    args_stats = deepcopy(args)
    args_stats.reload = False
    if args.all:
        plot_hills(args)
        plot_hills1(args_stats, hill_types[1] + hill_parts[0], full=True)
        plot_hills_stats(args_stats)
        plot_hills_wheels(args_stats)
        plot_hills_wheels_scatter(args_stats)
        plot_hills_gps(args_stats)
        plot_rotations(args)
        plot_rotations1(args_stats, rotation_types[4] + rotation_parts[0], full=True)
        plot_rotations_stats(args_stats)
        plot_rotations_wheels(args_stats)
        plot_rotations_wheels1(args, rotation_types[3] + rotation_parts[0], full=True)
        plot_rotations_wheels_scatter(args_stats)
        plot_rotations_wheels_scatter1(args_stats, rotation_types[1])
        plot_rotations_gps(args_stats)
        plot_circles(args)
        plot_circles_stats(args_stats)
        plot_circles_stats_merged(args_stats)
        plot_circles_wheels(args_stats)
        plot_circles_wheels_scatter(args_stats)
        plot_circles_gps(args_stats)
        plot_circles_gps1(args_stats, circle_types[0] + circle_parts[0], 0)
        plot_autonomy_gps(args)
        plot_autonomy_gps1(args_stats, is_3d=False)
        plot_autonomy_gps1(args_stats, is_3d=True)
        plot_simulation_wheels_scatter(args_stats)
        plot_videos1(args, video_types[0] + video_parts[0], full=True)
        plot_videos1(args_stats, video_types[1] + video_parts[1], full=True)
        plot_videos1(args_stats, video_types[1] + video_parts[2], full=True)
        plot_videos1(args_stats, video_types[2] + video_parts[3], full=True)
        plot_videos1(args_stats, video_types[3] + video_parts[4], full=True)
        plot_videos1(args_stats, video_types[4] + video_parts[3], full=True)
        plot_videos1(args_stats, video_types[4] + video_parts[5], full=True)
    else:
        if args.hills:
            plot_hills(args)
        if args.hills1:
            plot_hills1(args_stats, hill_types[1] + hill_parts[0], full=True)
        if args.hills_stats:
            plot_hills_stats(args_stats)
        if args.hills_wheels:
            plot_hills_wheels(args_stats)
        if args.hills_wheels_scatter:
            plot_hills_wheels_scatter(args_stats)
        if args.hills_gps:
            plot_hills_gps(args_stats)
        if args.rotations:
            plot_rotations(args)
        if args.rotations1:
            plot_rotations1(
                args_stats, rotation_types[4] + rotation_parts[0], full=True
            )
        if args.rotations_stats:
            plot_rotations_stats(args_stats)
        if args.rotations_wheels:
            plot_rotations_wheels(args_stats)
        if args.rotations_wheels_scatter:
            plot_rotations_wheels_scatter(args_stats)
        if args.rotations_wheels_scatter1:
            plot_rotations_wheels_scatter1(args_stats, rotation_types[1])
        if args.rotations_wheels1:
            plot_rotations_wheels1(
                args_stats, rotation_types[3] + rotation_parts[0], full=True
            )
        if args.rotations_gps:
            plot_rotations_gps(args_stats)
        if args.circles:
            plot_circles(args)
        if args.circles_stats:
            plot_circles_stats(args_stats)
        if args.circles_stats_merged:
            plot_circles_stats_merged(args_stats)
        if args.circles_wheels:
            plot_circles_wheels(args_stats)
        if args.circles_wheels_scatter:
            plot_circles_wheels_scatter(args_stats)
        if args.circles_gps:
            plot_circles_gps(args_stats)
        if args.circles_gps1:
            plot_circles_gps1(args_stats, circle_types[0] + circle_parts[0], 0)
        if args.autonomy_gps:
            plot_autonomy_gps(args)
        if args.autonomy_gps1:
            plot_autonomy_gps1(args_stats, is_3d=False)
        if args.autonomy_gps1_3d:
            plot_autonomy_gps1(args_stats, is_3d=True)
        if args.simulation:
            plot_simulation_wheels_scatter(args)
        if args.videos:
            plot_videos1(args, video_types[0] + video_parts[0], full=True)
            plot_videos1(args_stats, video_types[1] + video_parts[1], full=True)
            plot_videos1(args_stats, video_types[1] + video_parts[2], full=True)
            plot_videos1(args_stats, video_types[2] + video_parts[3], full=True)
            plot_videos1(args_stats, video_types[3] + video_parts[4], full=True)
            plot_videos1(args_stats, video_types[4] + video_parts[3], full=True)
            plot_videos1(args_stats, video_types[4] + video_parts[5], full=True)

    if args.show:
        plt.show()
