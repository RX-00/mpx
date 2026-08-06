"""Physically execute the Go2 barrel-roll controller in the exact MPX model."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

import mpx.config.config_barrel_roll as config
import mpx.utils.mpc_wrapper as mpc_wrapper
from mpc_rl.envs.barrel_roll_common import (
    CONTROL_DT,
    CONTROL_STEPS,
    ROLL_DIRECTION_SIGN,
    SUCCESS_CONFIG,
    RollProgressTracker,
    desired_roll_at_time,
)
from mpc_rl.envs.go2_sysid import apply_go2_sysid_joint_dynamics


SIM_DT = 0.005
TRACKING_KP = np.asarray(config.BARREL_TRACKING_KP, dtype=np.float64)
TRACKING_KD = np.asarray(config.BARREL_TRACKING_KD, dtype=np.float64)
MATERIAL_BASE_POSITION_ERROR = 0.05
MATERIAL_JOINT_POSITION_ERROR = 0.25


def _build_exact_plant() -> mujoco.MjModel:
    """Compile the configured MPX robot with only the required flat floor."""
    spec = mujoco.MjSpec.from_file(config.model_path)
    floor = spec.worldbody.add_geom(
        name="floor",
        type=mujoco.mjtGeom.mjGEOM_PLANE,
        size=[0.0, 0.0, 0.05],
    )
    floor.friction = [0.7, 0.005, 0.0]
    model = spec.compile()
    model.opt.timestep = SIM_DT
    apply_go2_sysid_joint_dynamics(model)
    for foot_name in config.contact_frame:
        geom_id = mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_GEOM, foot_name
        )
        model.geom_friction[geom_id] = [0.7, 0.005, 0.0]
    return model


def _contact_state(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    foot_geom_ids: tuple[int, ...],
) -> tuple[np.ndarray, str | None]:
    contacts = np.zeros(len(foot_geom_ids), dtype=bool)
    foot_index = {geom_id: index for index, geom_id in enumerate(foot_geom_ids)}
    first_nonfoot = None
    for index in range(data.ncon):
        contact = data.contact[index]
        geom1, geom2 = int(contact.geom1), int(contact.geom2)
        body1 = int(model.geom_bodyid[geom1])
        body2 = int(model.geom_bodyid[geom2])
        if (body1 == 0) == (body2 == 0):
            continue
        robot_geom = geom2 if body1 == 0 else geom1
        if robot_geom in foot_index:
            contacts[foot_index[robot_geom]] = True
        elif first_nonfoot is None:
            first_nonfoot = mujoco.mj_id2name(
                model, mujoco.mjtObj.mjOBJ_GEOM, robot_geom
            ) or f"geom_{robot_geom}"
    return contacts, first_nonfoot


def _upright_errors(quaternion_wxyz: np.ndarray) -> tuple[float, float]:
    roll, pitch, _ = Rotation.from_quat(
        np.roll(quaternion_wxyz, -1)
    ).as_euler("xyz")
    return float(roll), float(pitch)


def _classifier_result(
    data: mujoco.MjData,
    roll_progress: float,
    stable_contact_streak: int,
    first_nonfoot: str | None,
) -> bool:
    roll, pitch = _upright_errors(data.qpos[3:7])
    return bool(
        ROLL_DIRECTION_SIGN * roll_progress
        >= 2.0 * np.pi - SUCCESS_CONFIG.progress_tolerance
        and abs(roll) <= SUCCESS_CONFIG.upright_tolerance
        and abs(pitch) <= SUCCESS_CONFIG.upright_tolerance
        and data.qpos[2] >= SUCCESS_CONFIG.min_base_height
        and stable_contact_streak >= SUCCESS_CONFIG.stable_control_steps
        and first_nonfoot is None
    )


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Execute 50 Hz MPX replanning through torque in the exact Go2 "
            "MuJoCo model; planned state is never assigned after reset."
        )
    )
    parser.add_argument(
        "--trace-path",
        type=Path,
        default=Path("/tmp/go2_barrel_roll_exact_trace.npz"),
    )
    parser.add_argument("--render", action="store_true")
    parser.add_argument("--verbose", type=int, default=1)
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    config.validate_go2_model()
    model = _build_exact_plant()
    data = mujoco.MjData(model)
    data.qpos[:] = np.concatenate(
        (np.asarray(config.p0), np.asarray(config.quat0), np.asarray(config.q0))
    )
    data.qvel[:] = 0.0
    data.ctrl[:] = 0.0
    mujoco.mj_forward(model, data)

    controller = mpc_wrapper.MPCControllerWrapper(config, use_go2_sysid=True)
    controller.reset(data.qpos.copy(), data.qvel.copy())
    roll_tracker = RollProgressTracker.from_reset_quaternion(data.qpos[3:7])
    foot_geom_ids = tuple(
        mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, name)
        for name in config.contact_frame
    )
    actuator_limits = model.actuator_ctrlrange.copy()

    state_time = [0.0]
    measured_roll = [0.0]
    base_position = [data.qpos[:3].copy()]
    base_quaternion = [data.qpos[3:7].copy()]
    joint_position = [data.qpos[7:].copy()]
    joint_velocity = [data.qvel[6:].copy()]
    desired_joint_position = []
    desired_joint_velocity = []
    joint_position_error = []
    joint_velocity_error = []
    tau_mpx = []
    tau_raw = []
    tau_applied = []
    mpx_saturation = []
    applied_saturation = []
    foot_contacts = []
    nonfoot_contacts = []
    phase_indices = []
    horizon_positions = []
    solve_objective = []
    solve_constraint = []
    solve_finite = []
    solve_replanned = []
    warm_start_shift = []
    stable_streak_trace = []
    classifier_trace = []

    first_nonfoot = None
    first_nonfoot_time = None
    first_material_departure = None
    replanning_active = True
    replan_stop_time = None
    previous_contacts = np.zeros(4, dtype=bool)
    stable_streak = 0
    min_base_height = float(data.qpos[2])
    completed_control_steps = 0
    viewer_closed = False
    viewer = None
    if args.render:
        from mujoco import viewer as mujoco_viewer

        viewer = mujoco_viewer.launch_passive(model, data)

    try:
        for control_step in range(CONTROL_STEPS):
            elapsed_time = control_step * CONTROL_DT
            current_contacts, _ = _contact_state(
                model, data, foot_geom_ids
            )
            stop_replanning_after_update = bool(
                replanning_active
                and elapsed_time >= config.BARREL_REPLAN_EARLIEST_STOP_TIME
                and np.all(current_contacts)
                and stable_streak >= config.BARREL_REPLAN_STABLE_STEPS
            )
            plan = controller.run_barrel_roll(
                data.qpos.copy(),
                data.qvel.copy(),
                elapsed_time=elapsed_time,
                iterations=(
                    config.BARREL_INITIAL_SOLVE_ITERATIONS
                    if control_step == 0
                    else 1
                ),
                replan=replanning_active,
            )
            if stop_replanning_after_update:
                replanning_active = False
                replan_stop_time = elapsed_time
            diagnostics = plan["diagnostics"]
            solve_objective.append(diagnostics["final_objective_norm_sq"])
            solve_constraint.append(diagnostics["final_constraint_norm_sq"])
            solve_finite.append(diagnostics["finite"])
            solve_replanned.append(diagnostics["replanned"])
            warm_start_shift.append(diagnostics["warm_start_shift"])
            if not diagnostics["finite"]:
                break

            for substep in range(4):
                node = substep // 2
                q = data.qpos[7:].copy()
                dq = data.qvel[6:].copy()
                desired_q = plan["q"][node]
                desired_dq = plan["dq"][node]
                feedforward = plan["tau"][node]
                raw_torque = (
                    feedforward
                    + TRACKING_KP * (desired_q - q)
                    - TRACKING_KD * dq
                )
                applied_torque = np.clip(
                    raw_torque, actuator_limits[:, 0], actuator_limits[:, 1]
                )

                desired_joint_position.append(desired_q.copy())
                desired_joint_velocity.append(desired_dq.copy())
                joint_position_error.append(desired_q - q)
                joint_velocity_error.append(desired_dq - dq)
                tau_mpx.append(feedforward.copy())
                tau_raw.append(raw_torque.copy())
                tau_applied.append(applied_torque.copy())
                mpx_saturation.append(
                    (feedforward < actuator_limits[:, 0])
                    | (feedforward > actuator_limits[:, 1])
                )
                applied_saturation.append(~np.isclose(raw_torque, applied_torque))
                phase_indices.append(diagnostics["phase_index"])
                horizon_positions.append(diagnostics["phase_index"] / config.N)

                data.ctrl[:] = applied_torque
                mujoco.mj_step(model, data)
                progress = roll_tracker.update(data.qpos[3:7])
                contacts, nonfoot = _contact_state(model, data, foot_geom_ids)
                if nonfoot is not None and first_nonfoot is None:
                    first_nonfoot = nonfoot
                    first_nonfoot_time = float(data.time)
                foot_contacts.append(contacts)
                nonfoot_contacts.append(nonfoot or "")
                state_time.append(float(data.time))
                measured_roll.append(progress)
                base_position.append(data.qpos[:3].copy())
                base_quaternion.append(data.qpos[3:7].copy())
                joint_position.append(data.qpos[7:].copy())
                joint_velocity.append(data.qvel[6:].copy())
                min_base_height = min(min_base_height, float(data.qpos[2]))

                if substep % 2 == 1 and first_material_departure is None:
                    planned = plan["X"][node + 1]
                    base_error = float(np.linalg.norm(data.qpos[:3] - planned[:3]))
                    joint_error = float(
                        np.max(np.abs(data.qpos[7:] - planned[7:19]))
                    )
                    if (
                        base_error > MATERIAL_BASE_POSITION_ERROR
                        or joint_error > MATERIAL_JOINT_POSITION_ERROR
                    ):
                        first_material_departure = {
                            "time": float(data.time),
                            "control_step": control_step,
                            "mpx_node": node,
                            "base_position_error": base_error,
                            "max_joint_position_error": joint_error,
                        }

                if viewer is not None:
                    viewer.sync()
                    time.sleep(SIM_DT)
                    if not viewer.is_running():
                        viewer_closed = True
                        break
                if first_nonfoot is not None:
                    break

            contacts, _ = _contact_state(model, data, foot_geom_ids)
            filtered_contacts = np.logical_or(contacts, previous_contacts)
            stable_streak = stable_streak + 1 if np.all(filtered_contacts) else 0
            previous_contacts = contacts
            classifier = _classifier_result(
                data, roll_tracker.progress, stable_streak, first_nonfoot
            )
            stable_streak_trace.append(stable_streak)
            classifier_trace.append(classifier)
            completed_control_steps += 1

            if args.verbose > 1:
                print(
                    json.dumps(
                        {
                            "step": control_step,
                            "time": float(data.time),
                            "desired_roll": desired_roll_at_time(data.time),
                            "measured_roll": roll_tracker.progress,
                            "base_height": float(data.qpos[2]),
                            "contacts": contacts.tolist(),
                            "stable_contact_streak": stable_streak,
                            "classifier_result": classifier,
                            **diagnostics,
                        },
                        sort_keys=True,
                        allow_nan=False,
                    )
                )
            if first_nonfoot is not None or viewer_closed:
                break
    finally:
        if viewer is not None:
            viewer.close()

    final_roll, final_pitch = _upright_errors(data.qpos[3:7])
    success = bool(
        completed_control_steps == CONTROL_STEPS
        and not viewer_closed
        and solve_finite
        and all(solve_finite)
        and _classifier_result(
            data, roll_tracker.progress, stable_streak, first_nonfoot
        )
    )
    trace = {
        "time": np.asarray(state_time),
        "desired_unwrapped_roll": np.asarray(
            [desired_roll_at_time(time_s) for time_s in state_time]
        ),
        "measured_unwrapped_roll": np.asarray(measured_roll),
        "base_position": np.asarray(base_position),
        "base_quaternion_wxyz": np.asarray(base_quaternion),
        "base_euler_xyz": Rotation.from_quat(
            np.roll(np.asarray(base_quaternion), -1, axis=1)
        ).as_euler("xyz"),
        "joint_position": np.asarray(joint_position),
        "joint_velocity": np.asarray(joint_velocity),
        "joint_position_desired": np.asarray(desired_joint_position),
        "joint_velocity_desired": np.asarray(desired_joint_velocity),
        "joint_position_error": np.asarray(joint_position_error),
        "joint_velocity_error": np.asarray(joint_velocity_error),
        "tau_mpx": np.asarray(tau_mpx),
        "tau_raw": np.asarray(tau_raw),
        "tau_applied": np.asarray(tau_applied),
        "actuator_ctrlrange": actuator_limits,
        "mpx_saturation_by_actuator": np.asarray(mpx_saturation),
        "applied_saturation_by_actuator": np.asarray(applied_saturation),
        "foot_contacts": np.asarray(foot_contacts),
        "nonfoot_contact": np.asarray(nonfoot_contacts, dtype="<U96"),
        "phase_index": np.asarray(phase_indices, dtype=np.int64),
        "horizon_position": np.asarray(horizon_positions),
        "solve_objective_norm_sq": np.asarray(solve_objective),
        "solve_constraint_norm_sq": np.asarray(solve_constraint),
        "solve_finite": np.asarray(solve_finite, dtype=bool),
        "solve_replanned": np.asarray(solve_replanned, dtype=bool),
        "warm_start_shift": np.asarray(warm_start_shift, dtype=np.int64),
        "stable_contact_streak": np.asarray(stable_streak_trace, dtype=np.int64),
        "classifier_result": np.asarray(classifier_trace, dtype=bool),
        "first_material_departure": np.asarray(
            json.dumps(first_material_departure, sort_keys=True)
        ),
        "rollout_success": np.asarray(success),
        "tracking_kp": TRACKING_KP,
        "tracking_kd": TRACKING_KD,
        "controller_mode": np.asarray("phase_limited_replanning"),
        "replan_earliest_stop_time": np.asarray(
            config.BARREL_REPLAN_EARLIEST_STOP_TIME
        ),
        "replan_stop_time": np.asarray(
            -1.0 if replan_stop_time is None else replan_stop_time
        ),
        "replan_stable_steps": np.asarray(config.BARREL_REPLAN_STABLE_STEPS),
        "maneuver_horizon": np.asarray(config.HORIZON_DURATION),
        "go2_sysid_enabled": np.asarray(True),
    }
    args.trace_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.trace_path.with_suffix(".tmp.npz")
    np.savez_compressed(temporary, **trace)
    temporary.replace(args.trace_path)

    physics_samples = max(len(tau_applied) * config.n_joints, 1)
    result = {
        "success": success,
        "controller_mode": "phase_limited_replanning",
        "horizon": config.HORIZON_DURATION,
        "replan_earliest_stop_time": config.BARREL_REPLAN_EARLIEST_STOP_TIME,
        "replan_stop_time": replan_stop_time,
        "replan_stable_steps": config.BARREL_REPLAN_STABLE_STEPS,
        "completed_control_steps": completed_control_steps,
        "roll_progress": float(roll_tracker.progress),
        "final_roll": final_roll,
        "final_pitch": final_pitch,
        "final_base_height": float(data.qpos[2]),
        "min_base_height": min_base_height,
        "stable_contact_streak": stable_streak,
        "first_nonfoot_contact": first_nonfoot,
        "first_nonfoot_time": first_nonfoot_time,
        "first_material_departure": first_material_departure,
        "max_joint_position_error": float(
            np.max(np.abs(joint_position_error))
        ) if joint_position_error else 0.0,
        "max_joint_velocity_error": float(
            np.max(np.abs(joint_velocity_error))
        ) if joint_velocity_error else 0.0,
        "mpx_torque_saturation_fraction": float(
            np.count_nonzero(mpx_saturation) / physics_samples
        ),
        "applied_torque_saturation_fraction": float(
            np.count_nonzero(applied_saturation) / physics_samples
        ),
        "final_objective_norm_sq": (
            float(solve_objective[-1]) if solve_objective else None
        ),
        "final_constraint_norm_sq": (
            float(solve_constraint[-1]) if solve_constraint else None
        ),
        "solver_finite": bool(solve_finite and all(solve_finite)),
        "trace_path": str(args.trace_path),
    }
    print(json.dumps(result, sort_keys=True, allow_nan=False))
    if not success:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
