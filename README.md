<p align="left">
 <img src="https://github.com/user-attachments/assets/faaee057-131d-47da-b841-8832d536e5c5" width="70%" /> 
</p>

This repo implements the code for legged robot MPC and Trajectory Optimization all in JAX. 

<p align="center">
  <img src="https://github.com/user-attachments/assets/de8b9650-684e-4f31-82e4-9a0035f50f8e" width="48%" />
  
  <img src="https://github.com/user-attachments/assets/22d8fcd2-32f4-41c5-acb6-7eedf1bc66ee" width="48%" />
</p>
<div align="center">
  <a href="#Installation"><b>Installation</b></a> |
  <a href="https://arxiv.org/abs/2506.07823"><b>PrePrint</b></a> |
  <a href="https://youtu.be/zquKLxbAU_Y"><b>Video</b></a> |
  
</div>


## Features
**MPX** is a [JAX](https://github.com/google/jax) library that provides:

✅ **True GPU Parallelism**
Exploits both temporal and state-space parallel scans directly on the GPU, without approximations or offline precomputations. Lower the complexity to $\mathcal{O}(\log^2{n}\log{N} + \log^2{m})$  from the classical $\mathcal{O}(N(n + m)^3)$ where n = state dim, m = control dim, N = horizon length

✅ **JAX Autodiff & Vectorization**
Fully differentiable solver easily integrates into learning pipelines and supports batched RL-style environments.

✅ **A multiple-shooting SQP** formulation solves the KKT system in parallel, maintaining exactness and fast convergence.

✅ **MJX MODELS** Support [MJX](https://mujoco.readthedocs.io/en/stable/mjx.html) whole body dynamics (included examples with [**Talos**](https://github.com/iit-DLSLab/mpx/blob/main/examples/mjx_talos.py), [**H1**](https://github.com/iit-DLSLab/mpx/blob/main/examples/mjx_h1.py), [**Aliengo**](https://github.com/iit-DLSLab/mpx/blob/main/examples/mjx_quad.py) and **Go2**)

The solver is wrapped by the `MPCControllerWrapper` class, and all the settings (such as the dynamics model and cost function to be used) can be changed in the config files. Examples for various legged robots are provided in the `examples` folder.
> **Note:**  
> If you want to solve multiple MPC in parallel, use `BatchedMPCControllerWrapper` look at the examples/multi_env.py
> `MPCControllerWrapper` and `BatchedMPCControllerWrapper` are designed to use the whole body model, if you want to use the srbd model, use `mpc_wrapper_srbd.py`; look at examples/srbd_quad.py

### Go2 gait overrides

`MPCControllerWrapper` accepts instance-owned Go2 gait settings without
modifying `config_go2` globals:

```python
controller = MPCControllerWrapper(
    config_go2,
    gait="bound_hind_first",
    duty_factor=0.5,
    step_frequency_hz=2.0,
    step_height_m=0.065,
    enable_planned_contact_diagnostics=True,
)
```

Named presets are `trot`, `bound_hind_first`, and `bound_front_first`. Their
phase vectors use contact order `[FL, FR, RL, RR]`. Omitting every override
retains the existing config-defined trot behavior. `reset()` restores the
selected initial phase and leaves the other selected gait values unchanged.

After `run()`, `controller.planned_contact_schedule` contains a copy of the
exact horizon schedule supplied to that solve. Access requires the diagnostic
flag above and does not change `run()`'s return signature. The batched wrapper
currently rejects gait overrides and planned-contact diagnostics explicitly;
it does not silently reinterpret them.

## Installation

### Clone the repo
```
git clone git@github.com:iit-DLSLab/mpx.git
cd mpx && git submodule update --init --recursive
```

### Set Up Conda Environment
Create and activate the conda environment:
```
conda create -n mpx_env python=3.13 -y
conda activate mpx_env
```

### Install with pip 
from the repo main folder
```
pip install -e .
```


## RUN example
```
conda activate mpx_env
python mpx/examples/mjx_quad.py
## Use the keyboard's arrows to control the robot ##
```

### Go2 barrel-roll smoke solve

The barrel-roll example solves one finite offline Go2 plan and exits. It does
not apply the Go2 sysID patch, because the MPC-injection task uses nominal
dynamics.

```bash
python mpx/examples/barrel_roll.py
```

Pass `--render` to visualize the resulting state sequence after the solve.

To inspect the paired-contact bound with the repository's Go2 rollout model:

```bash
python mpx/examples/mjx_quad.py \
  --gait=bound_front_first \
  --duty-factor=0.5 \
  --step-frequency-hz=3.0 \
  --step-height-m=0.03 \
  --initial-vx=0.1 \
  --min-vx=0.0 \
  --max-vx=0.1 \
  --max-yaw-rate=0.0
```

This is the current narrow commissioning candidate: one 10-second matched-sysID
diagnostic at 0.1 m/s completed without a fall or non-foot contact, and rendered
inspection showed the beginning of paired front/rear bounding. A 60-second
rendered run accumulated three safety resets, however. It is not durable,
validated above 0.1 m/s, or free of torque saturation and tracking oscillation,
and it has not passed the MPC-RL transition-parity gate. Do not widen the
command bound or treat this visualization as accepted training data without
rerunning the documented gates.

The viewer hides collision primitives, uses a contrasting ground plane, and
follows the robot. Up/Down changes forward velocity, Ctrl zeros the command,
Space pauses, and Escape (or closing the window) exits. Yaw is disabled by
default to match the forward-only first milestone; set a positive
`--max-yaw-rate` to enable Left/Right control. Commands are clamped to the
printed bounds; the default 0--0.5 m/s range matches the current training
range. The console prints the command, achieved forward velocity, exact first
planned contact, measured contact, and solve time in contact order
`[FL, FR, RL, RR]`. The final summary separately reports actuator-limit
saturation count, fraction, and maximum requested-torque overshoot; this is
distinct from clipping of the RL residual-action interface.

This example applies MPX feedforward plus joint feedback as torque directly.
It is a controller visualization/diagnostic, not evidence that the current RL
position-residual action interface can reproduce the trajectory.

> **Note:**  
The first time running the script it can take more than a minute to JIT the solver

## Citing this work

```bibtex
@misc{2025primaldualilqrgpuacceleratedlearning,
      title={Primal-Dual iLQR for GPU-Accelerated Learning and Control in Legged Robots}, 
      author={Lorenzo Amatucci and João Sousa-Pinto and Giulio Turrisi and Dominique Orban and Victor Barasuol and Claudio Semini},
      year={2025},
      eprint={2506.07823},
      archivePrefix={arXiv},
      primaryClass={cs.RO},
      url={https://arxiv.org/abs/2506.07823}, 
}
```

### MPC-Injection task selection

Use `config_go2` for trotting and `config_barrel_roll` for barrel roll.
Use `config_bound` with `gait="bound_front_first"` or `gait="bound_hind_first"`
for the preserved bounding implementation. The named bound gaits select its
contact dynamics, swing reference and solver acceptance/reset behavior.
The separate bounding config retains its original roll cost; no branch switch
is required. Default/trot and barrel-roll paths retain their Go2 baseline.
