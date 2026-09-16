"""Interactive Go2 MPX demo with selectable gait and bounded velocity input.

This is a direct-torque controller diagnostic. It does not produce RL training
transitions and does not imply that the MPX-to-RL action mapping passed parity.
"""

import argparse
import time
from timeit import default_timer as timer

import jax


# JAX configuration must be set before importing JAX NumPy or MPX modules.
jax.config.update("jax_compilation_cache_dir", "./jax_cache")
jax.config.update("jax_persistent_cache_min_entry_size_bytes", -1)
jax.config.update("jax_persistent_cache_min_compile_time_secs", 0)

import mujoco
import numpy as np
from gym_quadruped.quadruped_env import QuadrupedEnv

import mpx.config.config_go2 as config
from mpx.config.gait_presets import GO2_GAIT_PHASE_PRESETS
from mpx.utils.mpc_wrapper import MPCControllerWrapper


CONTACT_ORDER = ("FL", "FR", "RL", "RR")
FOOT_GEOM_NAMES = {"FR": "FR", "FL": "FL", "RR": "RR", "RL": "RL"}
SIM_FREQUENCY_HZ = 200.0
COMMAND_STAND_THRESHOLD = 0.05


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Run the Go2 MPX controller in the flat MuJoCo simulator with "
            "keyboard velocity control"
        )
    )
    parser.add_argument(
        "--gait",
        choices=tuple(GO2_GAIT_PHASE_PRESETS),
        default="trot",
        help="Instance-owned MPX gait preset (default: trot)",
    )
    parser.add_argument(
        "--duty-factor",
        type=float,
        default=0.5,
        help="Moving gait duty factor (default: 0.5)",
    )
    parser.add_argument(
        "--step-frequency-hz",
        type=float,
        default=float(config.step_freq),
        help=f"Gait frequency in Hz (default: {float(config.step_freq):g})",
    )
    parser.add_argument(
        "--step-height-m",
        type=float,
        default=float(config.step_height),
        help=f"Swing-foot height in meters (default: {float(config.step_height):g})",
    )
    parser.add_argument(
        "--initial-vx",
        type=float,
        default=0.0,
        help="Initial forward command in m/s (default: 0)",
    )
    parser.add_argument(
        "--min-vx",
        type=float,
        default=0.0,
        help="Minimum keyboard forward command in m/s (default: 0)",
    )
    parser.add_argument(
        "--max-vx",
        type=float,
        default=0.5,
        help="Maximum keyboard forward command in m/s (default: 0.5)",
    )
    parser.add_argument(
        "--max-yaw-rate",
        type=float,
        default=0.0,
        help="Absolute keyboard yaw-rate limit in rad/s (default: 0, disabled)",
    )
    parser.add_argument(
        "--feedback-kp",
        type=float,
        default=10.0,
        help="Joint-position feedback gain added to MPX torque (default: 10)",
    )
    parser.add_argument(
        "--feedback-kd",
        type=float,
        default=2.0,
        help="Joint-velocity feedback gain added to MPX torque (default: 2)",
    )
    parser.add_argument(
        "--duration-seconds",
        type=float,
        default=None,
        help="Optional simulation-duration limit; otherwise run until closed",
    )
    parser.add_argument(
        "--headless",
        action="store_true",
        help="Run without a viewer; requires --duration-seconds",
    )
    parser.add_argument(
        "--no-go2-sysid",
        dest="use_go2_sysid",
        action="store_false",
        default=True,
        help="Disable the repository Go2 sysID joint-dynamics patch",
    )
    return parser


def _validate_args(args: argparse.Namespace) -> None:
    if not np.isfinite(args.duty_factor) or not 0.0 < args.duty_factor <= 1.0:
        raise ValueError("--duty-factor must be finite and satisfy 0 < value <= 1")
    if not np.isfinite(args.step_frequency_hz) or args.step_frequency_hz <= 0.0:
        raise ValueError("--step-frequency-hz must be finite and positive")
    if not np.isfinite(args.step_height_m) or args.step_height_m < 0.0:
        raise ValueError("--step-height-m must be finite and non-negative")
    if not np.isfinite(args.min_vx) or not np.isfinite(args.max_vx):
        raise ValueError("velocity bounds must be finite")
    if args.min_vx > args.max_vx:
        raise ValueError("--min-vx must not exceed --max-vx")
    if not args.min_vx <= args.initial_vx <= args.max_vx:
        raise ValueError("--initial-vx must lie within [--min-vx, --max-vx]")
    if not np.isfinite(args.max_yaw_rate) or args.max_yaw_rate < 0.0:
        raise ValueError("--max-yaw-rate must be finite and non-negative")
    if not np.isfinite(args.feedback_kp) or args.feedback_kp < 0.0:
        raise ValueError("--feedback-kp must be finite and non-negative")
    if not np.isfinite(args.feedback_kd) or args.feedback_kd < 0.0:
        raise ValueError("--feedback-kd must be finite and non-negative")
    if args.duration_seconds is not None and (
        not np.isfinite(args.duration_seconds) or args.duration_seconds <= 0.0
    ):
        raise ValueError("--duration-seconds must be finite and positive")
    if args.headless and args.duration_seconds is None:
        raise ValueError("--headless requires --duration-seconds")


def _set_command(env: QuadrupedEnv, vx: float, max_yaw_rate: float) -> None:
    env._ref_base_lin_vel_H[:] = [vx, 0.0, 0.0]
    env._ref_base_ang_yaw_dot = float(
        np.clip(env._ref_base_ang_yaw_dot, -max_yaw_rate, max_yaw_rate)
    )


def _clamp_keyboard_command(
    env: QuadrupedEnv,
    *,
    min_vx: float,
    max_vx: float,
    max_yaw_rate: float,
) -> tuple[float, float]:
    vx = float(np.clip(env._ref_base_lin_vel_H[0], min_vx, max_vx))
    yaw_rate = float(
        np.clip(env._ref_base_ang_yaw_dot, -max_yaw_rate, max_yaw_rate)
    )
    env._ref_base_lin_vel_H[:] = [vx, 0.0, 0.0]
    env._ref_base_ang_yaw_dot = yaw_rate
    return vx, yaw_rate


def _improve_viewer_contrast(env: QuadrupedEnv) -> None:
    """Show visual meshes and make the nearly white floor unmistakable."""
    floor_id = mujoco.mj_name2id(
        env.mjModel, mujoco.mjtObj.mjOBJ_GEOM, "floor"
    )
    if floor_id >= 0:
        env.mjModel.geom_matid[floor_id] = -1
        env.mjModel.geom_rgba[floor_id] = [0.32, 0.35, 0.38, 1.0]

    env.render(tint_robot=False)
    env.viewer.opt.geomgroup[2] = 1  # detailed visual meshes
    env.viewer.opt.geomgroup[3] = 0  # hide teal collision primitives
    env.viewer.cam.distance = 2.0
    env.viewer.cam.azimuth = 135.0
    env.viewer.cam.elevation = -22.0


def _apply_rollout_sysid_if_available(
    env: QuadrupedEnv, requested: bool
) -> bool:
    """Keep MPX prediction and rollout joint dynamics on the same setting."""
    if not requested:
        return False
    try:
        from mpc_rl.envs.go2_sysid import (
            apply_go2_sysid_joint_dynamics,
            looks_like_go2_model,
        )
    except ImportError:
        print("Go2 sysID helper unavailable; using nominal dynamics in both models")
        return False
    if not looks_like_go2_model(env.mjModel):
        raise ValueError("The rollout model does not expose the expected Go2 joints")
    apply_go2_sysid_joint_dynamics(env.mjModel)
    return True


def _print_controls(args: argparse.Namespace, *, sysid_enabled: bool) -> None:
    print("\nGo2 MPX direct-torque diagnostic")
    print(f"  gait: {args.gait}")
    print(
        "  moving gait: "
        f"duty={args.duty_factor:g}, frequency={args.step_frequency_hz:g} Hz, "
        f"height={args.step_height_m:g} m"
    )
    print(f"  bounded vx range: [{args.min_vx:g}, {args.max_vx:g}] m/s")
    print(f"  matched Go2 sysID dynamics: {sysid_enabled}")
    print("  Up / Down: increase / decrease forward target")
    if args.max_yaw_rate > 0.0:
        print(
            "  Left / Right: increase / decrease yaw-rate target "
            f"within +/-{args.max_yaw_rate:g} rad/s"
        )
    else:
        print("  Left / Right: yaw command disabled (use --max-yaw-rate to enable)")
    print("  Ctrl: zero velocity and yaw commands")
    print("  Space: pause/resume; Escape or close window: exit")
    print(f"  contact order: {list(CONTACT_ORDER)}")
    print(
        "  NOTE: this bypasses the RL residual-action interface and is not "
        "accepted transition data.\n"
    )


def main(argv: list[str] | None = None) -> int:
    from mpx.config import config_bound

    args = _parser().parse_args(argv)
    _validate_args(args)
    config = config_bound if args.gait.startswith("bound_") else globals()["config"]

    env = QuadrupedEnv(
        robot="go2",
        scene="flat",
        sim_dt=1.0 / SIM_FREQUENCY_HZ,
        ref_base_lin_vel=0.0,
        ground_friction_coeff=0.7,
        base_vel_command_type="human",
        state_obs_names=tuple(QuadrupedEnv.ALL_OBS),
    )
    sysid_enabled = _apply_rollout_sysid_if_available(
        env, args.use_go2_sysid
    )
    controller = MPCControllerWrapper(
        config,
        gait=args.gait,
        duty_factor=args.duty_factor,
        step_frequency_hz=args.step_frequency_hz,
        step_height_m=args.step_height_m,
        enable_planned_contact_diagnostics=True,
        use_go2_sysid=sysid_enabled,
    )
    controller.robot_height = config.robot_height
    moving_duty_factor = controller.duty_factor

    mpc_stride = int(round(SIM_FREQUENCY_HZ / config.mpc_frequency))
    if not np.isclose(mpc_stride * config.mpc_frequency, SIM_FREQUENCY_HZ):
        raise ValueError("MPC and simulation frequencies must have an integer ratio")

    initial_qpos = np.concatenate([config.p0, config.quat0, config.q0])
    initial_qvel = np.zeros(6 + config.n_joints, dtype=np.float64)
    torque_low = np.asarray(env.mjModel.actuator_ctrlrange[:, 0])
    torque_high = np.asarray(env.mjModel.actuator_ctrlrange[:, 1])
    tau_ff = np.zeros(config.n_joints, dtype=np.float64)
    q_des = np.asarray(config.q0, dtype=np.float64).copy()
    step_count = 0
    total_step_count = 0
    solve_count = 0
    resets = 0
    saturated_torque_elements = 0
    total_torque_elements = 0
    max_torque_overshoot = 0.0
    last_log_time = -np.inf

    try:
        env.reset(qpos=initial_qpos, qvel=initial_qvel, random=False)
        _set_command(env, args.initial_vx, args.max_yaw_rate)
        controller.reset(env.mjData.qpos.copy(), env.mjData.qvel.copy())

        print("Compiling MPX kernels before opening the viewer...")
        compile_input = np.array(
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, config.robot_height]
        )
        compile_start = timer()
        controller.run(
            env.mjData.qpos.copy(),
            env.mjData.qvel.copy(),
            compile_input,
            np.ones(config.n_contact, dtype=np.int8),
        )
        print(f"Compilation complete in {timer() - compile_start:.1f}s")
        controller.reset(env.mjData.qpos.copy(), env.mjData.qvel.copy())

        if not args.headless:
            _improve_viewer_contrast(env)
        _print_controls(args, sysid_enabled=sysid_enabled)

        while args.headless or env.viewer.is_running():
            step_start = time.perf_counter()
            vx, yaw_rate = _clamp_keyboard_command(
                env,
                min_vx=args.min_vx,
                max_vx=args.max_vx,
                max_yaw_rate=args.max_yaw_rate,
            )

            if step_count % mpc_stride == 0:
                qpos = env.mjData.qpos.copy()
                qvel = env.mjData.qvel.copy()
                contact_map, _ = env.feet_contact_state()
                measured_contact = np.asarray(
                    [contact_map[FOOT_GEOM_NAMES[leg]] for leg in CONTACT_ORDER],
                    dtype=np.int8,
                )
                command = np.array(
                    [
                        vx,
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                        yaw_rate,
                        config.robot_height,
                    ]
                )
                total_command = abs(vx) + abs(yaw_rate)
                controller.duty_factor = (
                    1.0
                    if total_command < COMMAND_STAND_THRESHOLD
                    else moving_duty_factor
                )

                solve_start = timer()
                tau_ff, q_des, dq_des = controller.run(
                    qpos, qvel, command, measured_contact
                )
                solve_ms = (timer() - solve_start) * 1000.0
                solve_count += 1
                if not (
                    np.all(np.isfinite(tau_ff))
                    and np.all(np.isfinite(q_des))
                    and np.all(np.isfinite(dq_des))
                ):
                    raise RuntimeError("MPX returned non-finite controller output")

                if env.mjData.time - last_log_time >= 0.5:
                    planned_contact = np.asarray(
                        controller.planned_contact_schedule[0], dtype=np.int8
                    )
                    actual_vx = float(env.base_lin_vel(frame="base")[0])
                    print(
                        f"t={env.mjData.time:6.2f}s "
                        f"cmd_vx={vx:+.2f} actual_vx={actual_vx:+.2f} "
                        f"yaw={yaw_rate:+.2f} "
                        f"planned={planned_contact.tolist()} "
                        f"measured={measured_contact.tolist()} "
                        f"solve={solve_ms:.1f}ms"
                    )
                    last_log_time = float(env.mjData.time)

            qpos = env.mjData.qpos.copy()
            qvel = env.mjData.qvel.copy()
            feedback = args.feedback_kp * (
                np.asarray(q_des) - qpos[7 : 7 + config.n_joints]
            ) - args.feedback_kd * qvel[6 : 6 + config.n_joints]
            requested_torque = np.asarray(tau_ff) + feedback
            torque_overshoot = np.maximum(
                np.maximum(torque_low - requested_torque, requested_torque - torque_high),
                0.0,
            )
            saturated_torque_elements += int(np.count_nonzero(torque_overshoot))
            total_torque_elements += int(requested_torque.size)
            max_torque_overshoot = max(
                max_torque_overshoot, float(np.max(torque_overshoot))
            )
            applied_torque = np.clip(requested_torque, torque_low, torque_high)
            _, _, terminated, _, info = env.step(action=applied_torque)
            step_count += 1
            total_step_count += 1

            if terminated:
                resets += 1
                invalid_contacts = info.get("invalid_contacts") or {}
                print(
                    "Controller rollout terminated; resetting simulation. "
                    f"contacts={sorted(invalid_contacts)} resets={resets}"
                )
                env.reset(qpos=initial_qpos, qvel=initial_qvel, random=False)
                _set_command(env, vx, args.max_yaw_rate)
                env._ref_base_ang_yaw_dot = yaw_rate
                controller.reset(
                    env.mjData.qpos.copy(), env.mjData.qvel.copy()
                )
                step_count = 0

            if not args.headless:
                env.render(tint_robot=False)
                elapsed = time.perf_counter() - step_start
                if elapsed < 1.0 / SIM_FREQUENCY_HZ:
                    time.sleep(1.0 / SIM_FREQUENCY_HZ - elapsed)

            if (
                args.duration_seconds is not None
                and total_step_count / SIM_FREQUENCY_HZ
                >= args.duration_seconds
            ):
                break
    except KeyboardInterrupt:
        print("Interrupted by user")
    finally:
        env.close()

    print(
        f"Finished: sim_steps={total_step_count}, solves={solve_count}, "
        f"resets={resets}"
    )
    saturation_fraction = (
        saturated_torque_elements / total_torque_elements
        if total_torque_elements
        else 0.0
    )
    print(
        "Actuator-limit saturation: "
        f"elements={saturated_torque_elements}/{total_torque_elements} "
        f"fraction={saturation_fraction:.8f} "
        f"max_overshoot={max_torque_overshoot:.8f} N*m"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
