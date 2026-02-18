import torch
import hydra
import time
import gymnasium as gym
import numpy as np
from collections import deque
from omegaconf import OmegaConf
from loguru import logger

from ddiffpg.algo import alg_name_to_path
from ddiffpg.utils.common import set_random_seed, load_class_from_path
from ddiffpg.utils.torch_util import add_embedding

import diffusion_controller
from diffusion_controller.wrappers.env_wrapper import EnvWrapper
from diffusion_controller.utils.model_util import load_model


def play(args):
    rendering_limit = 4

    cfg = OmegaConf.load(f"{args.path}/.hydra/config.yaml")
    cfg.artifact = f"{args.path}/models/model.pth"

    # rng = np.random.default_rng()

    def goal(np_random=None):
        return (np.array([1.0, 0.5]), [True, False, False, False, False, True])

    # cfg = preprocess_cfg(cfg)
    set_random_seed(cfg.seed)
    if args.num_envs is not None:
        cfg.num_envs = args.num_envs

    logger.info(f"Creating {cfg.num_envs} '{cfg.env.name}' environments.")
    single_env = gym.make(cfg.env.name)
    # NOTE: Vector env will automatically call reset() on terminated or truncated to each single underlying env.
    env = EnvWrapper(
        gym.make_vec(
            cfg.env.name,
            num_envs=cfg.num_envs,
            goal_sampler=goal,
            render_mode="rgb_array" if cfg.num_envs > rendering_limit else "human",
        ),
        observation_history_len=cfg.observation_history_len,
        use_observation_history=cfg.use_obs_history,
        eval_mode=True,
        device=cfg.device,
    )
    display_env = EnvWrapper(
        gym.make_vec(
            cfg.env.name,
            num_envs=cfg.eval_num_envs,
            goal_sampler=goal,
            render_mode="rgb_array" if cfg.eval_num_envs > rendering_limit else "human",
        ),
        observation_history_len=cfg.observation_history_len,
        use_observation_history=cfg.use_obs_history,
        eval_mode=True,
        device=cfg.device,
    )

    algo_name = cfg.algo.name
    if "Agent" not in algo_name:
        algo_name = "Agent" + algo_name
    logger.info(f"Creating '{algo_name}' agent.")
    agent_class = load_class_from_path(algo_name, alg_name_to_path[algo_name])
    agent = agent_class(env=env, cfg=cfg)
    load_model(agent.actor, "actor", cfg)
    # load_model(agent.critic, "critic", cfg)
    if cfg.algo.obs_norm:
        load_model(agent.obs_rms, "obs_rms", cfg)

    # agent.eval()
    # logger.info(sum([p.numel() for p in agent.parameters()]) / 1e3, 'K parameters')

    actor = agent.actor
    normalizer = agent.obs_rms
    obs, obs_hist = env.reset()
    display_env.reset()
    is_multimodal_policy = cfg.algo.name in ["DDiffPG", "DTDiffPG"]
    is_transformer_policy = cfg.algo.name in ["DTDiffPG", "TDIPO"]

    if is_transformer_policy:
        # sequence of batched actions of shape (B, action_dim)
        actions = deque([], maxlen=cfg.algo.target_horizon_len)

    all_done = torch.zeros(cfg.num_envs, device=obs.device)
    i = 0

    while True:
        if cfg.algo.obs_norm:
            obs = normalizer.normalize(obs)
            action = actor(obs, obs_hist)
        else:
            if is_multimodal_policy:
                obs = add_embedding(
                    obs, torch.zeros(cfg.algo.embedding_dim, device=obs.device)
                )
            action = actor(obs, obs_hist).detach()
        if is_transformer_policy:
            if len(actions) == 0:
                # TODO(multi-env-horizon): this will have to be changed to keep track of actions for each env independently,
                # to account for independent env resets, otherwise we could be incorrectly executing horizon actions after reset
                if cfg.algo.predict_only_future_actions:
                    # (B, T, action_dim) -> (T, B, action_dim)
                    actions.extend(action.transpose(0, 1))
                else:
                    start = cfg.observation_history_len - 1
                    end = start + cfg.algo.target_horizon_len
                    # (B, T, action_dim) -> (T, B, action_dim)
                    actions.extend(action[:, start:end].transpose(0, 1))
            action = actions.popleft()
        obs, _, dones, obs_hist, _ = env.step(action)
        # display_env.step(torch.tensor(env.env.action_space.sample()))
        # display_env.step(
        #     action[
        #         rng.integers(
        #             low=0, high=cfg.num_envs - 1, size=display_envs, dtype=np.uint8
        #         ).tolist(),
        #         :,
        #     ]
        # )
        all_done = torch.logical_or(dones, all_done)
        # print(f"{obs.shape=}")
        # print(f"{action.shape=}")
        i += 1
        time.sleep(single_env.unwrapped.dt)

        if torch.all(all_done) or (i >= env.max_episode_length):
            if i >= env.max_episode_length:
                logger.error(
                    "max episode length reached before all environments finished"
                )
            all_done = torch.zeros_like(all_done)
            i = 0
            input("Continue ...")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--path", type=str, required=True)
    parser.add_argument("--num-envs", type=int, default=None)
    args = parser.parse_args()

    play(args)
