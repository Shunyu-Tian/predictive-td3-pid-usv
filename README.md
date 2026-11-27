# Predictive TD3–PID Control for Unmanned Surface Vehicles

Code accompanying **Physics-Informed Predictive Reinforcement Learning for Robust Trajectory Tracking of Underactuated USVs**.

The project contains a causal Transformer motion predictor, motion-consistency loss, TD3 gain adaptation, replay buffer, predictor training, VRX training/collection/evaluation entry points, ROS2/PX4 integration, and wind/wave configuration utilities.

## Layout

- `transformer.py`: encoder–decoder prediction and physics consistency.
- `train_predictor.py`: supervised prediction training and chronological validation split.
- `TD3_network.py`, `replay_buffer.py`: TD3 and replay memory.
- `vrx_env.py`, `train_td3.py`: ROS1/Gazebo Classic training pipeline.
- `TD3_PID_test_px4.py`, `usv_pid_test_env_px4.py`: ROS2/PX4 adapter.
- `test.world`, `vrx_demo.launch`: VRX Classic world and launch configuration.
- `configure_world.py`, `check_data.py`: environmental configuration and CSV checking.
- `data/trajectories/`: location for local `time,x,y` trajectory recordings, excluded from Git.

## Install

Use a Python environment compatible with the ROS distribution in use:

```bash
python3 -m pip install -r requirements.txt
```

For simulation, install **VRX Classic with ROS1/Gazebo Classic** and source its workspace. For the hardware adapter, use ROS2, matching `px4_msgs`, PX4 and its communication agent. These are different runtimes; do not source both ROS versions in one shell.

Official environmental configuration reference:
https://github.com/osrf/vrx/wiki/env_params_tutorial

The supplied `.launch` and `.world` use the Classic plugin/API format. Current VRX documentation also covers newer Gazebo versions, whose packages and plugin names differ.

## VRX wind and waves

```bash
python3 configure_world.py test.world /tmp/usv.world \
  --wind-speed 3 --wind-direction 270 --wave-gain 0.2 --wave-period 5
roslaunch vrx_demo.launch world:=/tmp/usv.world
```

Install the matching upstream VRX models/plugins. Any custom models referenced by `model://` in the supplied scene must be on `GAZEBO_MODEL_PATH`; model libraries are external dependencies rather than copied third-party mesh collections. PMS `gain` is a plugin parameter, not a wave-height measurement. Set conditions explicitly for each experiment.

## Collect states and train the predictor

```bash
python3 train_td3.py --mode collect --episodes 1 --steps 1000 --output recordings
python3 train_predictor.py recordings/episode_0000.npz --epochs 100
```

Predictor data must contain synchronized `states[N,6]` and `controls[N,2]`. The compact adapter state is `[u,v,psi,du/dt,dv/dt,r]`; controls are normalized common/differential thrust. Predictor training also accepts the full nine-state layout `[x,y,psi,u,v,r,du/dt,dv/dt,dr/dt]`. Keep model dimensions consistent across training and deployment. The compact controller uses 130 observations: 2 tracking errors, 20×6 forecasts, 6 preceding gain increments and 2 preceding controls.

The CSV files contain only `time,x,y`, so they cannot supply missing velocity, heading or actuator channels for predictor training. Record the synchronized NPZ channels using the collection command. Windows must not cross episode boundaries.

## Train and evaluate TD3–PID

```bash
python3 train_td3.py --mode train \
  --predictor checkpoints/predictor/best_model.pth --episodes 1000
python3 train_td3.py --mode evaluate \
  --predictor checkpoints/predictor/best_model.pth --actor checkpoints/td3 --episodes 1
```

The default VRX topics are `/gazebo/model_states`, `/wamv/thrusters/left_thrust_cmd`, and `/wamv/thrusters/right_thrust_cmd`. Override them with the command-line flags when the installed model differs. The reference is recentered at each software episode; the vessel is not teleported. The collected checkpoints belong to this implementation's architecture. Train them before invoking inference; no unrelated Husky checkpoint is substituted for a USV policy.

## PX4 interface

```bash
python3 TD3_PID_test_px4.py \
  --model_path checkpoints/td3 \
  --transformer_path checkpoints/predictor/best_model.pth --dry_run true
```

The PX4 adapter defaults to dry run and retains the supplied straight-thrust commissioning mode. VRX uses differential surge/yaw control. Thruster channel mapping, state estimation and control scaling must match the actual platform before enabling hardware output.

## Development

```bash
python3 -m unittest test_core -v
python3 check_data.py
```

No training weights or raw experimental recordings are bundled; inference requires compatible trained checkpoints. Upstream VRX/Gazebo/PX4 assets retain their respective licenses. No additional redistribution license is granted for this repository unless the authors add one.
