# Diffusion Transformer Locomotion Controller (DiTLoCo)

## Locomotion Environment Package

This repository contains the locomotion training environment and PyTorch training script for [DiTLoCo](https://Imaniac230.github.io/ditloco/).

---

- [Requirements](#requirements)
- [Installation](#installation)
    - [Install the locomotion environment](#install_diffusion_controller)
- [Usage](#usage)
    - [Train with DTDiffPG](#usage_dtdiffpg)
    - [Train with DDiffPG baseline](#usage_baselines)


## Requirements <a name="requirements"></a>

Developed on `Ubuntu 22.04`.


## Installation <a name="installation"></a>

### Install the locomotion environment <a name="install_diffusion_controller"></a>

1. Clone the package:

    ```bash
    git clone https://github.com/Imaniac230/diffusion_controller.git -b master
    cd diffusion_controller
    ```

2. Create Conda environment and install dependencies (if not done already):

    ```bash
    conda env create -f environment.yml
    conda activate ditloco
    ```

3. Install the core [DDiffPG](https://github.com/Imaniac230/ddiffpg/tree/diffusion_transformer).

4. Install the locomotion environment.

     ```bash
    pip install -e .
    ```


## Usage <a name="usage"></a>

Plotting scripts for reproducing the corresponding plots from the DiTLoCo paper are provided in the `publication` branch.

### Train with DTDiffPG <a name="usage_dtdiffpg"></a>

```bash
python scripts/train.py algo=dtdiffpg_algo
```

### Train with DDiffPG baseline <a name="usage_baselines"></a>

```bash
python scripts/train.py algo=ddiffpg_algo
```
