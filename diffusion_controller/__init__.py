from pathlib import Path
from gymnasium.envs.registration import register as gymnasium_register

LIB_PATH = Path(__file__).resolve().parent
ENV_IDS = []

for task in ["Locomotion"]:
    for reward_type in ["sparse", "dense"]:
        reward_suffix = "Dense" if reward_type == "dense" else ""
        env_id = f"Orpheus{task}Joints{reward_suffix}-v0"

        gymnasium_register(
            id=env_id,
            entry_point=f"diffusion_controller.env.locomotion.orpheusxr:Orpheus{task}Env",
            kwargs={"reward_type": reward_type, "random_init": False},
            max_episode_steps=100,
        )

        ENV_IDS.append(env_id)
