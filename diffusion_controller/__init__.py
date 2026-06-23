# NOTE: Force using the pip matplotlib version to avoid the stupid conflicts.
# We cannot simply remove the apt version, since some ROS packages depend on it
# and we don't want to setup virtualenv just for this crap.
def force_pip_installed_matplotlib():
    import sys

    for mod in list(sys.modules):
        if mod.startswith("mpl_toolkits"):
            del sys.modules[mod]
    for idx, path in enumerate(sys.path):
        if path == "/usr/lib/python3/dist-packages":
            del sys.path[idx]


force_pip_installed_matplotlib()

from pathlib import Path
from gymnasium.envs.registration import register

LIB_PATH = Path(__file__).resolve().parent
ENV_IDS = []

register(
    id="Orpheus-v0",
    entry_point="diffusion_controller.env.locomotion.orpheusxr:OrpheusEnv",
    kwargs={"max_episode_steps": 100},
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
                "random_init": False,
                "random_terrain_reset": False,
                "random_model_init": False,
                "goal_add_random_noise": False,
                "obs_add_random_noise": False,
                "max_episode_steps": 100,
            },
            max_episode_steps=100,
        )
        ENV_IDS.append(env_id)
