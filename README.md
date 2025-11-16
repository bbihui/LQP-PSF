# Verifiable Model-Free Safety Filters via Reinforcement Learning

Code for the paper: [Verifiable Model-Free Safety Filters via Reinforcement Learning]

## Installation

```
git clone --recursive git@github.com:bbihui/LQP-PSF.git
pip install -r requirements.txt
```

Note: the `--recursive` option is necessary to make the code work correctly.

## Usage

```
python train_or_test env_name [--options]
```

## Code structure

- `rl_games`: A customized version of the [rl_games](https://github.com/Denys88/rl_games) library for RL training
- `src/envs`: GPU parallelized simulation environments, with interface similar to [Isaac Gym](https://github.com/NVIDIA-Omniverse/IsaacGymEnvs)
- `src/modules`: PyTorch modules, including the proposed QP-based safety filter policy and the underlying differentiable QP solver
- `src/networks`: Wrapper around the QP-based policy for interfacing with `rl_games`
- `src/utils`: Utility functions
- `experiments`: Sample scripts for running experiments


