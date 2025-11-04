import torch
from loguru import logger
from pathlib import Path

import diffusion_controller


def load_model(model, model_type, cfg):
    logger.info(f"Loading model: '{model_type}'.")
    weights = torch.load(
        Path(diffusion_controller.LIB_PATH.parent.joinpath(cfg.artifact).as_posix()),
        map_location=torch.device(cfg.device),
    )

    if model_type in ["actor", "critic", "obs_rms"]:
        if model_type == "obs_rms" and weights[model_type] is None:
            logger.warning(
                "Observation normalization is enabled, but loaded weight contains no normalization info."
            )
            return
        model.load_state_dict(weights[model_type])
    else:
        logger.warning(f"Invalid model type: '{model_type}'.")


def save_model(path, actor, critic, rms, ret_max, embedding, coverage, goal_mask):
    logger.info(f"Saving checkpoint: '{path}', max return: {ret_max}.")
    checkpoint = {
        "obs_rms": rms,
        "critic": critic,
        "actor": actor,
        "embedding": embedding,
        "coverage": coverage,
        "goal_mask": goal_mask,
        "ret_max": ret_max,
    }
    torch.save(checkpoint, path)
