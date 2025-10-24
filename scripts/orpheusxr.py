import xacro
import os
import xml.etree.ElementTree as ET
from xml.etree.ElementTree import canonicalize
import xml.dom.minidom as md
from xacrodoc import XacroDoc
from pathlib import Path


def main():
    target_path: str = "diffusion_controller/env/locomotion/assets"
    models_dir: str = "/mnt/host/asgard/workspace/src/asgard/models"
    robot_model: str = "orpheusxr"
    sensor_config: str = "nothing"
    robot_accessories: str = "nothing"
    xacro_file = os.path.join(
        models_dir,
        "ugvs",
        robot_model,
        robot_model + ".xacro",
    )

    Path(target_path, robot_model).mkdir(parents=True, exist_ok=True)

    model = xacro.process_file(
        xacro_file,
        mappings={
            "namespace": robot_model,
            "is_sim": "False",
            "accessories": robot_accessories,
            "sensor_config_path": os.path.join(
                models_dir,
                "ugvs",
                robot_model,
                "config",
                sensor_config + ".yaml",
            ),
        },
    ).toxml()
    model_pretty = md.parseString(canonicalize(model)).toprettyxml()
    print(f"{model_pretty=}")
    model_xml = ET.ElementTree(ET.fromstring(model_pretty))
    model_xml.write(f"{target_path}/{robot_model}/{robot_model}_raw.xml")

    doc = XacroDoc.from_file(
        xacro_file,
        subargs={
            "namespace": robot_model,
            "is_sim": "False",
            "accessories": robot_accessories,
            "sensor_config_path": os.path.join(
                models_dir,
                "ugvs",
                robot_model,
                "config",
                sensor_config + ".yaml",
            ),
        },
    )
    doc.localize_assets(f"{target_path}/{robot_model}/assets")
    model_mjcf = doc.to_mjcf_string()
    print(f"{model_mjcf=}")
    doc.to_mjcf_file(
        f"{target_path}/{robot_model}/{robot_model}_mjcf.xml",
        strippath="true",
        meshdir=f"{target_path}/{robot_model}/assets",
    )


if __name__ == "__main__":
    main()
