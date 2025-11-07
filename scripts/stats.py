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
    for d in data:
        if "eval/return" in d:
            returns_xy["eval"].append((d["global_steps"], d["eval/return"]))
            lengths_xy["eval"].append((d["global_steps"], d["eval/episode_length"]))
        if "train/return" in d:
            returns_xy["train"].append((d["global_steps"], d["train/return"]))
            losses_xy["actor"].append((d["global_steps"], d["train/actor_loss"]))
            losses_xy["critic"].append((d["global_steps"], d["train/critic_loss"]))
            losses_xy["dynamic"].append((d["global_steps"], d["train/dynamic_loss"]))
            lengths_xy["train"].append((d["global_steps"], d["train/episode_length"]))

    # unpack the list of tuples to tuple of lists
    for k, v in returns_xy.items():
        returns_xy[k] = zip(*v)
    for k, v in losses_xy.items():
        losses_xy[k] = zip(*v)
    for k, v in lengths_xy.items():
        lengths_xy[k] = zip(*v)

    fig = plt.figure(figsize=(16, 6))

    # Panel 1: returns: both train and val
    plt.subplot(311)
    xs, ys = returns_xy["train"]
    plt.plot(xs, ys, label="train")
    logger.info(f"Max Average Train Return: {max(ys)}")
    xs, ys = returns_xy["eval"]
    plt.plot(xs, ys, label="eval")
    logger.info(f"Max Average Evaluation Return: {max(ys)}")
    plt.ylabel("return")
    plt.legend()
    plt.title("Average Return From Env Batch")
    plt.grid(True, which="both", axis="both")
    plt.minorticks_on()

    # Panel 2: losses: actor, critic, and dynamic
    plt.subplot(312)
    xs, ys = losses_xy["actor"]
    plt.plot(xs, ys, label="actor")
    logger.info(f"Min Average Actor Loss: {min(ys)}")
    xs, ys = losses_xy["critic"]
    plt.plot(xs, ys, label="critic")
    logger.info(f"Min Average Critic Loss: {min(ys)}")
    xs, ys = losses_xy["dynamic"]
    plt.plot(xs, ys, label="dynamic")
    logger.info(f"Min Average Dynamic Loss: {min(ys)}")
    plt.xlabel("steps")
    plt.ylabel("loss")
    plt.legend()
    plt.title("Average Loss From Env Batch")
    plt.grid(True, which="both", axis="both")
    plt.minorticks_on()

    # Panel 3: episode lengths: both train and val
    plt.subplot(313)
    xs, ys = lengths_xy["train"]
    plt.plot(xs, ys, label="train")
    logger.info(f"Min Train Episode Length: {min(ys)}")
    xs, ys = lengths_xy["eval"]
    plt.plot(xs, ys, label="eval")
    logger.info(f"Min Evaluation Episode Length: {min(ys)}")
    plt.xlabel("steps")
    plt.ylabel("episode length")
    plt.legend()
    plt.title("Episode Length From Env")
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
