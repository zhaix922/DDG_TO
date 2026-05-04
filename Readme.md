D²G-TO: Task-aware and OOD-guided Discrete Graph Diffusion for Robust CNS Drug Discovery
================================================================

This repository contains the implementation of D²G-TO. The model architecture is defined under `ddg_to/`, and its overall structure is illustrated as follows:

<div style="text-align: center;">
  <img src="asset/architecture.png" style="width: 80%;" alt="Description of the first image">
</div>


## Requirements
This code was available with Python 3.9.16, PyTorch 2.1.2, PyG 2.6.1, Pytorch-lightning 2.0.1 and rdkit 2023.9.4. All dependencies are specified in the `requirements.txt` file.

## Running D²G-TO (3-stage pipeline)

D²G-TO follows a three-stage workflow:

- **Stage 1**: Task-aware Pre-training
- **Stage 2**: Candidate Structural Generation and Guidance
- **Stage 3**: Dual-Constrained Joint Generation

All commands in the following subsections should be run with the working directory set to `ddg_to/` (from the repository root: `cd ddg_to`).

### BBBP dataset
**Stage 1**
```bash
python main.py --config-name=stage1_config.yaml dataset.task_name='bbbp_b' dataset.guidance_target='p_np'
```
**Stage 2**
```bash
python generate_template.py --config-name=stage2_config.yaml dataset.task_name='bbbp_b' dataset.guidance_target='p_np'
```
**Stage 3**
```bash
python main.py --config-name=stage3_config_0.5.yaml dataset.task_name='bbbp_b' dataset.guidance_target='p_np'
```
### BACE dataset
**Stage 1**
```bash
python main.py --config-name=stage1_config.yaml dataset.task_name='bace_b' dataset.guidance_target='Class'
```
**Stage 2**
```bash
python generate_template.py --config-name=stage2_config.yaml dataset.task_name='bace_b' dataset.guidance_target='Class'
```
**Stage 3**
```bash
python main.py --config-name=stage3_config_0.5.yaml dataset.task_name='bace_b' dataset.guidance_target='Class'
```
### QM9 dataset
**Stage 1**
```bash
python main.py --config-name=stage1_config.yaml dataset.task_name='qm9' dataset.guidance_target='homo'
```
**Stage 2**
```bash
python generate_template.py --config-name=stage2_config.yaml dataset.task_name='qm9' dataset.guidance_target='homo'
```
**Stage 3**
```bash
python main.py --config-name=stage3_config_0.5.yaml dataset.task_name='qm9' dataset.guidance_target='homo'
```