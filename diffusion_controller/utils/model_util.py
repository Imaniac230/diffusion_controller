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

    if model_type in ["actor", "critic", "obs_rms", "embedder"]:
        if model_type == "obs_rms" and weights[model_type] is None:
            logger.warning(
                "Observation normalization is enabled, but loaded weight contains no normalization info."
            )
            return
        if model_type == "embedder" and weights[model_type] is None:
            logger.warning(
                "Mode embedding prediction is enabled, but loaded weight contains no embedding net."
            )
            return
        model.load_state_dict(weights[model_type])
    else:
        logger.warning(f"Invalid model type: '{model_type}'.")


def save_model(path, actor, critic, rms, embedder, ret_max, embedding, coverage):
    logger.info(f"Saving checkpoint: '{path}', max return: {ret_max}.")
    checkpoint = {
        "actor": actor,
        "critic": critic,
        "obs_rms": rms,
        "embedder": embedder,
        "ret_max": ret_max,
        "embedding": embedding,
        "coverage": coverage,
    }
    torch.save(checkpoint, path)
