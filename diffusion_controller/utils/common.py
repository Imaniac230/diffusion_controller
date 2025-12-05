import random
import torch
import numpy as np
from loguru import logger
from collections import deque
from typing import Tuple


def set_random_seed(cfg, checkpoint=None):
    if cfg.seed is None:
        max_seed_value = np.iinfo(np.uint32).max
        min_seed_value = np.iinfo(np.uint32).min
        cfg.seed = random.randint(min_seed_value, max_seed_value)

    if checkpoint is None:
        logger.info(f"Setting random seed to: {cfg.seed}.")
        random.seed(cfg.seed)
        np.random.seed(cfg.seed)
        torch.manual_seed(cfg.seed)
        torch.cuda.manual_seed_all(cfg.seed)
    elif cfg.finetune:
        cfg.seed += 1
        logger.info(f"Setting random seed to: {cfg.seed}.")
        random.seed(cfg.seed)
        np.random.seed(cfg.seed)
        torch.manual_seed(cfg.seed)
        torch.cuda.manual_seed_all(cfg.seed)
    else:
        logger.info("Initializing RNG states from checkpoint.")
        random.setstate(checkpoint["rng_state"]["python"])
        np.random.set_state(checkpoint["rng_state"]["numpy"])
        torch.set_rng_state(checkpoint["rng_state"]["torch"])
        torch.cuda.set_rng_state_all(checkpoint["rng_state"]["cuda"])

    return cfg.seed


class ObservationTracker:
    def __init__(
        self, observation_space, history_length: int = 1, eval_mode: bool = False
    ) -> None:
        assert history_length > 0, "History must have at least one observation."
        self.history_length = history_length
        self.observation_space = observation_space
        self.eval_mode = eval_mode

        self._num_envs: int = (
            self.observation_space.shape[0]
            if len(self.observation_space.shape) > 1
            else 1
        )
        self._observation_history = [
            deque([], maxlen=self.history_length) for _ in range(self._num_envs)
        ]

    @property
    def shape(self) -> Tuple[int, int, int]:
        return (
            self._num_envs,
            self.history_length,
            self.observation_space.shape[
                1 if len(self.observation_space.shape) > 1 else 0
            ],
        )

    def reset(self, obs) -> np.ndarray:
        for o in self._observation_history:
            o.clear()

        if self.eval_mode:
            return self.update(obs)

        for _ in range(self.history_length):
            self.update(obs)
        return self.get()

    def update(self, obs) -> np.ndarray:
        assert self.observation_space.shape == obs.shape, (
            "Observation shape does not match configured space."
        )

        if self._num_envs == 1:
            # NOTE: Make sure obs have the right shape in case they come from a single vectorized env.
            self._observation_history[0].append(obs.squeeze())
            return self.get()

        for i in range(self._num_envs):
            self._observation_history[i].append(obs[i, :])
        return self.get()

    def get(self) -> np.ndarray:
        return np.array(self._observation_history)  # shape (num_envs, length, obs_size)
