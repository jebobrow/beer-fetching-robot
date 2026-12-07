# Simulator — nominal 2 lb payload experiments

This folder has three simulation scripts. Run them from this folder. Every controller gain and every optimized torque trajectory is computed once for the same **nominal 2 lb spherical payload**. In the MuJoCo viewer, the payload can then be changed from 1 through 10 lb without recomputing gains or trajectories.

The payload geometry is fixed at:

- diameter: 4 in
- center in `CS_ARM`: `[2.0, 0.0, -15.5]` in
- color: red

Edit these values in `config/payload.json`. This file uses only pounds and inches; conversion to SI is automatic.

## Viewer keyboard controls

All three scripts use the same controls:

- **Page Up**, **Up Arrow**, **U**, or **+** — add 1 lb and restart
- **Page Down**, **Down Arrow**, **D**, or **-** — subtract 1 lb and restart
- **N** — restore the nominal 2 lb payload and restart
- **R** — replay the currently selected payload case

The arrow/U/D/+/- aliases are included because some Windows laptop keyboards
report Fn+Page Up/Page Down as arrow keys. The scripts also restore the initial
viewer rendering flags after each command so MuJoCo's built-in shortcuts cannot
leave the robot in a diagnostic color mode.

The selectable range is 1–10 lb in 1 lb steps. The console prints the active plant mass and final state after each run.

## Timing

The controllers run every 5 ms (200 Hz, `CONTROL_DT` in `config/sim_params.py`), as on the Pico, and MuJoCo steps every 5 ms too (`DT`, and `physics_dt` in the two motion configs), so each command is held for one step. The command computed from one set of measurements is applied over the next 5 ms, and the LQI gains are designed for that one-sample delay (`solve_lqi_discrete` in `model/dynamics.py`: five gains on the state and a sixth on the torque being applied). The iLQR plans use the same 5 ms intervals. A smaller physics step (for example 1 ms) also works: each command is then held for several steps and the iLQR Jacobians are chained over them. The paper explains why it uses 5 ms.

With the arm raised to 90°, the arm-down gains hold payloads only up to about 5 lb. `SCHEDULE_GAINS_ON_ARM_ANGLE` in `config/control_params.py` (off by default) switches to gains tabulated against arm angle (`model/gain_schedule.py`).

## 1. Balance with disturbances

```powershell
python -m scripts.balance
```

`balance()` computes the LQI gains and estimator model from the nominal 2 lb robot. It then runs the disturbance schedule in `config/sim_params.py`. Changing payload mass in the viewer changes only the MuJoCo plant; the nominal gains, estimator matrices, and arm gravity compensation remain unchanged.

Useful options:

```powershell
python -m scripts.balance --estimator kalman
python -m scripts.balance --estimator kalman --sensor-noise
python -m scripts.balance --speed 0.5
```

## 2. Move forward 2 m and stop

```powershell
python -m scripts.move_forward
```

`move_forward()` solves the nominal 2 lb equilibrium, generates the feedback seed, and runs iLQR for the 2 m stopped-to-stopped motion. In the viewer, the optimized actuator torques are used as feedforward, the optimized states are the moving references, and one constant nominal LQI gain vector plus fixed arm/yaw gains supplies feedback.

Saved files:

```text
viz/move_forward_nominal_2lb.npz
viz/move_forward_nominal_2lb.png
```

Replay the saved nominal trajectory without optimizing again:

```powershell
python -m scripts.move_forward --replay-only
```

Batch optimization without opening the viewer:

```powershell
python -m scripts.move_forward --no-view
```

Optimization settings are in `config/move_forward.json`.

## 3. Lift the arm while turning

```powershell
python -m scripts.lift_with_turn
```

`lift_with_turn()` solves the nominal 2 lb equilibrium path, builds the feedback seed, optimizes the arm-and-yaw motion, and saves the complete nominal motion. The viewer uses the saved torques as feedforward and tracks the saved states with the same constant nominal LQI/PD gains used for every payload case.

Saved files:

```text
viz/lift_with_turn_nominal_2lb.npz
viz/lift_with_turn_nominal_2lb.png
```

Replay without optimizing again:

```powershell
python -m scripts.lift_with_turn --replay-only
```

Batch optimization without the viewer:

```powershell
python -m scripts.lift_with_turn --no-view
```

Motion and optimization settings are in `config/lift_with_turn.json`.

## What remains nominal when the payload changes

The viewer changes only the payload body's `body_mass` and matching solid-sphere inertia. The trajectory scripts use this runtime controller at every timestep:

```text
u = saved nominal feedforward torque
    + fixed nominal LQI balance correction
    + fixed nominal yaw correction
    + fixed nominal arm correction
```

The iLQR time-varying gains are used only internally while optimizing; they are not used by the simulated runtime controller. The viewer does **not** change:

- the single nominal LQI gain vector (or, if switched on, the nominal gain table on arm angle)
- arm or yaw PD gains
- desired state trajectory
- feedforward torque trajectory
- estimator `A` and `B` matrices in `balance()`
- nominal arm gravity model in `balance()`
- initial nominal trajectory state

This is an intentional model-mismatch robustness test.

## Arm actuator model

The arm is currently represented as a torque-limited joint actuator with a 200 N·m limit in `config/robot.py`. This approximates the high-force velocity-controlled stepper/ballscrew mechanism while retaining the existing angle PD controller.

## Configuration files

```text
config/payload.json             nominal 2 lb payload and 1–10 lb sweep
config/sim_params.py            balance duration, initial pitch, disturbances
config/move_forward.json        2 m reposition optimization
config/lift_with_turn.json      arm-and-yaw optimization
config/control_params.py        LQI, arm, and yaw gains/weights
config/estimator_params.json    perfect/Kalman estimator settings
config/rigid_bodies.json        CAD-derived robot data
cad/CAD_SETTINGS.json           joint hard points and contact dimensions
```

## Updating SolidWorks CAD

Export the changed SolidWorks parts into `CAD_UPDATE` (the six files and export settings are listed in `CAD_UPDATE/README.txt`; the repository does not include them), then run:

```powershell
.\UPDATE_CAD.bat
```

or:

```powershell
python -m scripts.update_cad
```

The updater parses the SolidWorks mass reports, converts mixed units, copies/splits meshes, updates `config/rigid_bodies.json`, backs up the previous CAD data, and runs checks. See `HOW_TO_UPDATE_CAD.txt`.

After a physical CAD change, regenerate both nominal trajectories:

```powershell
python -m scripts.move_forward --no-view
python -m scripts.lift_with_turn --no-view
```

## Validation

```powershell
python -m scripts.audit_cad_model
python -m scripts.builder_only
python -m pytest -q
```
