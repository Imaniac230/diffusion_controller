import json
import matplotlib.pyplot as plt
from loguru import logger


def visualize(log_file):
    with open(log_file, "r") as f:
        data = f.readlines()
    data = [json.loads(line) for line in data]
    # print(f"{data}")

    # extract (step, val) items from data
    returns_xy = {"eval": [], "train": []}
    losses_xy = {"actor": [], "critic": [], "dynamic": []}
    lengths_xy = {"eval": [], "train": []}
    goals_xy = {"eval": [], "train": []}
    for d in data:
        if "eval/return" in d:
            returns_xy["eval"].append((d["global_steps"], d["eval/return"]))
        if "eval/episode_length" in d:
            lengths_xy["eval"].append((d["global_steps"], d["eval/episode_length"]))
        if "eval/successful_goals" in d:
            goals_xy["eval"].append((d["global_steps"], d["eval/successful_goals"]))

        if "train/return" in d:
            returns_xy["train"].append((d["global_steps"], d["train/return"]))
        if "train/actor_loss" in d:
            losses_xy["actor"].append((d["global_steps"], d["train/actor_loss"]))
        if "train/critic_loss" in d:
            losses_xy["critic"].append((d["global_steps"], d["train/critic_loss"]))
        if "train/dynamic_loss" in d:
            losses_xy["dynamic"].append((d["global_steps"], d["train/dynamic_loss"]))
        if "train/episode_length" in d:
            lengths_xy["train"].append((d["global_steps"], d["train/episode_length"]))
        if "train/successful_goals" in d:
            goals_xy["train"].append((d["global_steps"], d["train/successful_goals"]))

    # unpack the list of tuples to tuple of lists
    for k, v in returns_xy.items():
        returns_xy[k] = list(zip(*v))
    for k, v in losses_xy.items():
        losses_xy[k] = list(zip(*v))
    for k, v in lengths_xy.items():
        lengths_xy[k] = list(zip(*v))
    for k, v in goals_xy.items():
        goals_xy[k] = list(zip(*v))

    fig = plt.figure(figsize=(22, 10))

    # Panel 1: returns: both train and val
    ax = plt.subplot(411)
    if len(returns_xy["train"]) != 0:
        xs, ys = returns_xy["train"]
        plt.plot(xs, ys, label="train")
        logger.info(f"Max Average Train Return: {max(ys)}")
    if len(returns_xy["eval"]) != 0:
        xs, ys = returns_xy["eval"]
        plt.plot(xs, ys, label="eval")
        logger.info(f"Max Average Evaluation Return: {max(ys)}")
    plt.ylabel("return")
    plt.legend()
    plt.title("Average Return From Env Batch")
    plt.grid(True, which="both", axis="both")
    plt.minorticks_on()
    ax.set_xticklabels([])

    # Panel 2: losses: actor, critic, and dynamic
    ax = plt.subplot(412)
    if len(losses_xy["actor"]) != 0:
        xs, ys = losses_xy["actor"]
        plt.plot(xs, ys, label="actor")
        logger.info(f"Min Average Actor Loss: {min(ys)}")
    if len(losses_xy["critic"]) != 0:
        xs, ys = losses_xy["critic"]
        plt.plot(xs, ys, label="critic")
        logger.info(f"Min Average Critic Loss: {min(ys)}")
    if len(losses_xy["dynamic"]) != 0:
        xs, ys = losses_xy["dynamic"]
        plt.plot(xs, ys, label="dynamic")
        logger.info(f"Min Average Dynamic Loss: {min(ys)}")
    plt.ylabel("loss")
    plt.legend()
    plt.title("Average Loss From Env Batch")
    plt.grid(True, which="both", axis="both")
    plt.minorticks_on()
    ax.set_xticklabels([])

    # Panel 3: episode lengths: both train and val
    ax = plt.subplot(413)
    if len(lengths_xy["train"]) != 0:
        xs, ys = lengths_xy["train"]
        plt.plot(xs, ys, label="train")
        logger.info(f"Min Average Train Episode Length: {min(ys)}")
    if len(lengths_xy["eval"]) != 0:
        xs, ys = lengths_xy["eval"]
        plt.plot(xs, ys, label="eval")
        logger.info(f"Min Average Evaluation Episode Length: {min(ys)}")
    plt.ylabel("episode length")
    plt.legend()
    plt.title("Average Episode Length From Env Batch")
    plt.grid(True, which="both", axis="both")
    plt.minorticks_on()
    ax.set_xticklabels([])

    # Panel 4: successfully completed goals: both train and val
    plt.subplot(414)
    if len(goals_xy["train"]) != 0:
        xs, ys = goals_xy["train"]
        plt.plot(xs, ys, label="train")
        logger.info(f"Total Average Train Successful Goals: {max(ys)}")
    if len(goals_xy["eval"]) != 0:
        xs, ys = goals_xy["eval"]
        plt.plot(xs, ys, label="eval")
        logger.info(f"Total Average Evaluation Successful Goals: {max(ys)}")
    plt.xlabel("steps")
    plt.ylabel("successful goals")
    plt.legend()
    plt.title("Average Successful Goals From Env Batch")
    plt.grid(True, which="both", axis="both")
    plt.minorticks_on()

    # save the figure to file
    figure_file = log_file.replace(".jsonl", ".png")
    fig.savefig(figure_file, format="png")
    logger.info(f"saved to: {figure_file}")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--log-file", type=str, required=True)
    args = parser.parse_args()

    visualize(args.log_file)
    plt.show()
