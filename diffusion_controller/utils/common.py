import random
import torch
import numpy as np
from loguru import logger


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
