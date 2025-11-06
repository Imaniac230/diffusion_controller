from pathlib import Path
from gymnasium.envs.registration import register

LIB_PATH = Path(__file__).resolve().parent
ENV_IDS = []

register(
    id="Orpheus-v0",
    entry_point="diffusion_controller.env.locomotion.orpheusxr:OrpheusEnv",
    kwargs={"random_init": False},
    max_episode_steps=100,
)
ENV_IDS.append("Orpheus-v0")

for task in ["Locomotion"]:
    for reward_type in ["sparse", "dense"]:
        reward_suffix = "Sparse" if reward_type == "sparse" else ""
        env_id = f"Orpheus{task}{reward_suffix}-v0"

        register(
            id=env_id,
            entry_point=f"diffusion_controller.env.locomotion.orpheusxr:Orpheus{task}Env",
            kwargs={
                "sparse_reward": reward_type == "sparse",
                "velocity_limit": True,
                "random_init": False,
                "goal_add_random_noise": False,
            },
            max_episode_steps=100,
        )

        ENV_IDS.append(env_id)
