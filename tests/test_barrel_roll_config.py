"""Focused checks for the Go2 barrel-roll MPC definition."""

import importlib
import sys
from pathlib import Path

import jax.numpy as jnp
import mujoco
import numpy as np
import pytest


MPX_ROOT = Path(__file__).resolve().parents[1]
if str(MPX_ROOT) not in sys.path:
    sys.path.insert(0, str(MPX_ROOT))

from mpx.config import config_barrel_roll as config
from mpx.config import config_go2
from mpx.utils import objectives
from mpx.utils.mpc_wrapper import MPCControllerWrapper


I1 = int(round(config.INITIAL_STANCE_DURATION / config.dt))
I2 = int(
    round(
        (config.INITIAL_STANCE_DURATION + config.LATERAL_SUPPORT_DURATION)
        / config.dt
    )
)
I3 = int(
    round(
        (
            config.INITIAL_STANCE_DURATION
            + config.LATERAL_SUPPORT_DURATION
            + config.FLIGHT_DURATION
        )
        / config.dt
    )
)
I4 = int(
    round(
        (
            config.INITIAL_STANCE_DURATION
            + config.LATERAL_SUPPORT_DURATION
            + config.FLIGHT_DURATION
            + config.LANDING_DURATION
        )
        / config.dt
    )
)
I_ROLL_END = int(round(config.ROLL_END_TIME / config.dt))


def test_go2_model_entities_and_dimensions_resolve():
    config.validate_go2_model()


def test_robot_specific_values_match_go2_config():
    # Velocity-generator tests intentionally mutate this module-level gait
    # value, so reload the checked-in defaults before comparing configurations.
    go2_defaults = importlib.reload(config_go2)
    assert config.model_path == go2_defaults.model_path
    assert config.robot_height == go2_defaults.robot_height
    assert config.BARREL_STANCE_HEIGHT == go2_defaults.robot_height
    assert config.BARREL_LANDING_HEIGHT == go2_defaults.robot_height
    np.testing.assert_allclose(config.p0, go2_defaults.p0)
    np.testing.assert_allclose(config.quat0, go2_defaults.quat0)
    np.testing.assert_allclose(config.q0, go2_defaults.q0)
    np.testing.assert_allclose(config.p_legs0, go2_defaults.p_legs0)
    np.testing.assert_allclose(config.timer_t, go2_defaults.timer_t)
    assert config.duty_factor == go2_defaults.duty_factor
    assert config.step_freq == go2_defaults.step_freq
    assert config.step_height == go2_defaults.step_height
    assert config.use_terrain_estimation == go2_defaults.use_terrain_estimation
    assert np.all(np.asarray(config.min_torque) <= 0.0)
    assert np.all(np.asarray(config.max_torque) >= 0.0)


def _reference():
    reference, parameter = config.reference(
        config.N + 1,
        config.dt,
        config.n_joints,
        config.n_contact,
        config.p_legs0,
        config.q0,
    )
    return np.asarray(reference), np.asarray(parameter)


def test_global_horizon_reference_is_finite_and_staged():
    reference, parameter = _reference()

    assert reference.shape == (config.N + 1, 53)
    assert parameter.shape == (config.N + 1, config.n_contact + 3 * config.n_contact)
    assert np.isfinite(reference).all()
    assert np.isfinite(parameter).all()
    assert np.isclose(config.N * config.dt, config.HORIZON_DURATION)
    assert np.isclose(
        config.INITIAL_STANCE_DURATION
        + config.LATERAL_SUPPORT_DURATION
        + config.FLIGHT_DURATION
        + config.LANDING_DURATION
        + config.FINAL_STANCE_DURATION,
        config.HORIZON_DURATION,
    )
    assert config.BARREL_REPLAN_STABLE_STEPS == 5
    assert np.asarray(config.BARREL_TRACKING_KP).shape == (config.n_joints,)
    assert np.asarray(config.BARREL_TRACKING_KD).shape == (config.n_joints,)
    assert np.isclose(
        config.BARREL_REPLAN_EARLIEST_STOP_TIME / (2 * config.dt),
        round(config.BARREL_REPLAN_EARLIEST_STOP_TIME / (2 * config.dt)),
    )
    contacts = parameter[:, : config.n_contact]
    assert np.array_equal(contacts[0], [1, 1, 1, 1])
    assert np.array_equal(contacts[I1], config.BARREL_SUPPORT_CONTACTS)
    assert np.array_equal(contacts[I2], [0, 0, 0, 0])
    assert np.array_equal(contacts[I3], [1, 1, 1, 1])
    assert np.array_equal(contacts[I4], [1, 1, 1, 1])
    np.testing.assert_allclose(reference[0, :3], config.p0)
    np.testing.assert_allclose(reference[0, 7 : 7 + config.n_joints], config.q0)
    assert np.isclose(reference[I3, 2], config.BARREL_TOUCHDOWN_HEIGHT)
    assert np.isclose(reference[-1, 2], config.BARREL_LANDING_HEIGHT)


def test_global_time_position_velocity_and_boundary_indexing_are_continuous():
    reference, parameter = _reference()
    position = reference[:, :3]
    velocity = reference[:, 19:22]
    takeoff_velocity = (
        config.BARREL_TOUCHDOWN_HEIGHT
        - config.BARREL_TAKEOFF_HEIGHT
        + 0.5 * 9.81 * config.FLIGHT_DURATION**2
    ) / config.FLIGHT_DURATION
    touchdown_velocity = takeoff_velocity - 9.81 * config.FLIGHT_DURATION

    expected = {
        I1: ([0.0, 0.0, config.BARREL_CROUCH_HEIGHT], [0.0, 0.0, 0.0]),
        I2: (
            [
                0.0,
                config.BARREL_LATERAL_SPEED * config.LATERAL_SUPPORT_DURATION,
                config.BARREL_TAKEOFF_HEIGHT,
            ],
            [0.0, config.BARREL_LATERAL_SPEED, takeoff_velocity],
        ),
        I3: (
            [
                0.0,
                config.BARREL_LATERAL_SPEED
                * (config.LATERAL_SUPPORT_DURATION + config.FLIGHT_DURATION),
                config.BARREL_TOUCHDOWN_HEIGHT,
            ],
            [0.0, config.BARREL_LATERAL_SPEED, touchdown_velocity],
        ),
        I4: (
            [
                0.0,
                config.BARREL_LATERAL_SPEED
                * (
                    config.LATERAL_SUPPORT_DURATION
                    + config.FLIGHT_DURATION
                    + 0.5 * config.LANDING_DURATION
                ),
                config.BARREL_LANDING_HEIGHT,
            ],
            [0.0, 0.0, 0.0],
        ),
    }
    for index, (expected_position, expected_velocity) in expected.items():
        np.testing.assert_allclose(position[index], expected_position, atol=1e-6)
        np.testing.assert_allclose(velocity[index], expected_velocity, atol=3e-6)

    trapezoid_step = 0.5 * (velocity[:-1] + velocity[1:]) * config.dt
    np.testing.assert_allclose(np.diff(position, axis=0), trapezoid_step, atol=3e-4)
    switches = np.flatnonzero(
        np.any(np.diff(parameter[:, : config.n_contact], axis=0) != 0.0, axis=1)
    ) + 1
    assert np.array_equal(switches, [I1, I2, I3])


def test_quaternion_is_continuous_and_accumulates_exact_signed_full_turn():
    reference, _ = _reference()
    quaternion = reference[:, 3:7]
    angular_velocity = reference[:, 22:25]
    np.testing.assert_allclose(np.linalg.norm(quaternion, axis=1), 1.0, atol=1e-6)
    assert np.all(np.sum(quaternion[:-1] * quaternion[1:], axis=1) > 0.0)

    half_angles = np.unwrap(np.arctan2(quaternion[:, 1], quaternion[:, 0]))
    roll = 2.0 * half_angles
    assert np.isclose(
        config.ROLL_DIRECTION_SIGN * (roll[-1] - roll[0]),
        2.0 * np.pi,
        atol=1e-6,
    )
    np.testing.assert_allclose(quaternion[-1], [-1.0, 0.0, 0.0, 0.0], atol=1e-6)
    assert angular_velocity[I1, 0] == 0.0
    assert angular_velocity[I_ROLL_END, 0] == 0.0
    np.testing.assert_allclose(
        quaternion[I_ROLL_END], [-1.0, 0.0, 0.0, 0.0], atol=1e-6
    )
    np.testing.assert_allclose(angular_velocity[:, 1:], 0.0)
    np.testing.assert_allclose(
        np.diff(roll),
        0.5 * (angular_velocity[:-1, 0] + angular_velocity[1:, 0]) * config.dt,
        atol=4e-3,
    )


def test_joint_references_are_phase_dependent_and_touchdown_feet_are_on_ground():
    reference, parameter = _reference()
    joint_reference = reference[:, 7 : 7 + config.n_joints]
    np.testing.assert_allclose(joint_reference[0], config.q0)
    np.testing.assert_allclose(joint_reference[I1], config.BARREL_CROUCH_Q)
    np.testing.assert_allclose(joint_reference[I2], config.BARREL_PUSH_OFF_Q)
    tuck_in_nodes = int(round(config.BARREL_TUCK_IN_DURATION / config.dt))
    tuck_out_nodes = int(round(config.BARREL_TUCK_OUT_DURATION / config.dt))
    tuck_out_start = int(round(config.BARREL_TUCK_OUT_START_TIME / config.dt))
    tuck_out_end = tuck_out_start + tuck_out_nodes
    np.testing.assert_allclose(
        joint_reference[I2 + tuck_in_nodes], config.BARREL_TUCK_Q
    )
    np.testing.assert_allclose(
        joint_reference[tuck_out_start], config.BARREL_TUCK_Q
    )
    np.testing.assert_allclose(
        joint_reference[tuck_out_end], config.BARREL_TOUCHDOWN_Q
    )
    recovery_nodes = int(round(config.BARREL_RECOVERY_DURATION / config.dt))
    np.testing.assert_allclose(
        joint_reference[tuck_out_end + recovery_nodes], config.BARREL_FINAL_Q
    )
    assert not np.allclose(joint_reference, np.asarray(config.q0)[None, :])

    foot_reference = parameter[:, config.n_contact :].reshape(-1, config.n_contact, 3)
    np.testing.assert_allclose(foot_reference[I3:, :, 2], 0.0)
    np.testing.assert_allclose(foot_reference[I3], foot_reference[-1])
    final_base_y = reference[-1, 1]
    np.testing.assert_allclose(
        foot_reference[-1, :, 1],
        np.asarray(config.p_legs0).reshape(config.n_contact, 3)[:, 1] + final_base_y,
    )


def test_barrel_objective_uses_ordered_model_actuator_limits():
    model = mujoco.MjModel.from_xml_path(config.model_path)
    limits = np.asarray(config.ACTUATOR_CTRLRANGE)
    np.testing.assert_allclose(limits, model.actuator_ctrlrange, atol=1e-6, rtol=0.0)
    np.testing.assert_array_equal(np.asarray(config.min_torque), limits[:, 0])
    np.testing.assert_array_equal(np.asarray(config.max_torque), limits[:, 1])
    np.testing.assert_array_equal(config.cost.keywords["torque_limits"], limits)
    np.testing.assert_array_equal(config.hessian_approx.keywords["torque_limits"], limits)
    np.testing.assert_array_equal(config.dynamics.keywords["torque_limits"], limits)

    margins = np.asarray(objectives.actuator_limit_margins(jnp.zeros(12), limits))
    np.testing.assert_array_equal(margins.reshape(12, 2), -limits[:, ::-1] * [-1.0, 1.0])
    at_upper = np.asarray(objectives.actuator_limit_margins(limits[:, 1], limits))
    np.testing.assert_allclose(at_upper.reshape(12, 2)[:, 1], 0.0)


def test_receding_horizon_update_keeps_phase_schedule_and_shifts_warm_start():
    controller = MPCControllerWrapper(config, use_go2_sysid=True)
    qpos = np.concatenate((np.asarray(config.p0), np.asarray(config.quat0), np.asarray(config.q0)))
    qvel = np.zeros(controller.model.nv)
    controller.reset(qpos, qvel)

    calls = []

    def fake_solve(reference, parameter, _weights, x0, X0, U0, V0):
        calls.append({
            "reference": np.asarray(reference).copy(),
            "parameter": np.asarray(parameter).copy(),
            "x0": np.asarray(x0).copy(),
            "U0": np.asarray(U0).copy(),
        })
        row_markers = jnp.arange(config.N, dtype=U0.dtype)[:, None]
        U = jnp.tile(row_markers, (1, config.n_joints))
        return X0, U, V0

    controller._solve = fake_solve
    controller._barrel_roll_model_evaluator = lambda *_args: (
        jnp.array(1.0),
        jnp.zeros((config.N + 1, config.n)),
    )
    controller._ref_gen = lambda **_kwargs: (_ for _ in ()).throw(
        AssertionError("generic gait reference must not be used")
    )

    first_time = config.INITIAL_STANCE_DURATION - 0.02
    second_time = config.INITIAL_STANCE_DURATION
    first = controller.run_barrel_roll(qpos, qvel, elapsed_time=first_time)
    perturbed_qpos = qpos.copy()
    perturbed_qpos[7] += 1.0e-3
    second = controller.run_barrel_roll(
        perturbed_qpos, qvel, elapsed_time=second_time
    )
    third = controller.run_barrel_roll(
        perturbed_qpos,
        qvel,
        elapsed_time=second_time + 0.02,
        replan=False,
    )

    assert len(calls) == 2
    assert np.array_equal(first["parameter"][0, : config.n_contact], [1, 1, 1, 1])
    assert np.array_equal(
        second["parameter"][0, : config.n_contact], config.BARREL_SUPPORT_CONTACTS
    )
    assert np.isclose(calls[1]["x0"][7], perturbed_qpos[7])
    assert np.all(calls[1]["U0"][0] == 2.0)
    assert second["diagnostics"]["warm_start_shift"] == 2
    assert second["tau"].shape == (2, config.n_joints)
    assert second["q"].shape == (2, config.n_joints)
    assert second["dq"].shape == (2, config.n_joints)
    assert second["diagnostics"]["finite"]
    assert third["diagnostics"]["replanned"] is False
    assert third["diagnostics"]["iterations"] == 0
    assert third["diagnostics"]["warm_start_shift"] == 2
    assert np.all(third["tau"][0] == 2.0)


def test_barrel_roll_tail_caps_reference_phase_after_validating_requested_grid():
    controller = MPCControllerWrapper(config, use_go2_sysid=True)
    qpos = np.concatenate((np.asarray(config.p0), np.asarray(config.quat0), np.asarray(config.q0)))
    qvel = np.zeros(controller.model.nv)
    controller.reset(qpos, qvel)

    controller._solve = lambda _reference, _parameter, _weights, _x0, X0, U0, V0: (
        X0,
        U0,
        V0,
    )
    controller._barrel_roll_model_evaluator = lambda *_args: (
        jnp.array(1.0),
        jnp.zeros((config.N + 1, config.n)),
    )

    controller.run_barrel_roll(qpos, qvel, elapsed_time=0.0)
    horizon = controller.run_barrel_roll(
        qpos, qvel, elapsed_time=config.HORIZON_DURATION, replan=False
    )
    tail = controller.run_barrel_roll(qpos, qvel, elapsed_time=2.50, replan=False)

    assert horizon["diagnostics"]["phase_index"] == config.N
    assert tail["diagnostics"]["phase_index"] == config.N
    assert tail["diagnostics"]["elapsed_time"] == pytest.approx(
        config.HORIZON_DURATION, abs=1.0e-12
    )
    assert tail["diagnostics"]["warm_start_shift"] == 0
    np.testing.assert_array_equal(tail["reference"], horizon["reference"])

    with pytest.raises(ValueError, match="align"):
        controller.run_barrel_roll(qpos, qvel, elapsed_time=2.505, replan=False)
