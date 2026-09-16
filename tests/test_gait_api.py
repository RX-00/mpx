from types import SimpleNamespace

import jax.numpy as jnp
import numpy as np
import pytest

from mpx.config import config_go2
from mpx.config.gait_presets import GO2_CONTACT_ORDER, GO2_GAIT_PHASE_PRESETS
from mpx.examples.mjx_quad import (
    _clamp_keyboard_command,
    _parser,
    _validate_args,
)
from mpx.utils import mpc_utils
from mpx.utils.models import mask_contact_system
from mpx.utils.mpc_wrapper import (
    BatchedMPCControllerWrapper,
    MPCControllerWrapper,
    _resolve_gait_parameters,
)


def _validation_config(**overrides):
    values = {
        "contact_frame": list(GO2_CONTACT_ORDER),
        "n_contact": 4,
        "timer_t": jnp.array(GO2_GAIT_PHASE_PRESETS["trot"]),
        "duty_factor": 0.5,
        "step_freq": 2.0,
        "step_height": 0.065,
    }
    values.update(overrides)
    return SimpleNamespace(**values)


def _contacts_over_cycle(phase, duty_factor):
    timer = jnp.asarray(phase)
    contacts = []
    steps_per_cycle = int(round(1.0 / (config_go2.dt * config_go2.step_freq)))
    for _ in range(steps_per_cycle):
        contact, timer = mpc_utils.timer_run(
            duty_factor, config_go2.step_freq, timer, config_go2.dt
        )
        contacts.append(np.asarray(contact, dtype=np.int8))
    return np.asarray(contacts)


@pytest.mark.parametrize(
    ("gait", "expected_first_contact"),
    [
        ("trot", [0, 1, 1, 0]),
        ("bound_hind_first", [0, 0, 1, 1]),
        ("bound_front_first", [1, 1, 0, 0]),
    ],
)
def test_go2_phase_presets_map_to_expected_contact_order(
    gait, expected_first_contact
):
    _, phase, duty_factor, step_frequency_hz, _ = _resolve_gait_parameters(
        _validation_config(), gait=gait
    )

    contact, _ = mpc_utils.timer_run(
        duty_factor, step_frequency_hz, phase, config_go2.dt
    )

    assert tuple(config_go2.contact_frame) == GO2_CONTACT_ORDER
    np.testing.assert_array_equal(contact, expected_first_contact)


def test_default_parameters_are_unchanged_trot_defaults():
    default = _resolve_gait_parameters(_validation_config())
    explicit_trot = _resolve_gait_parameters(_validation_config(), gait="trot")

    assert default[0] == "config_default"
    assert explicit_trot[0] == "trot"
    np.testing.assert_array_equal(default[1], explicit_trot[1])
    assert default[2:] == explicit_trot[2:]
    np.testing.assert_array_equal(default[1], config_go2.timer_t)
    assert default[2] == config_go2.duty_factor
    assert default[3] == config_go2.step_freq
    assert default[4] == config_go2.step_height


@pytest.mark.parametrize("gait", ["bound_hind_first", "bound_front_first"])
def test_bound_presets_keep_front_and_rear_pairs_synchronized(gait):
    contacts = _contacts_over_cycle(GO2_GAIT_PHASE_PRESETS[gait], 0.5)

    np.testing.assert_array_equal(contacts[:, 0], contacts[:, 1])
    np.testing.assert_array_equal(contacts[:, 2], contacts[:, 3])
    assert np.any(np.all(contacts == [1, 1, 0, 0], axis=1))
    assert np.any(np.all(contacts == [0, 0, 1, 1], axis=1))


@pytest.mark.parametrize("gait", ["bound_hind_first", "bound_front_first"])
def test_bound_below_half_duty_factor_has_planned_flight(gait):
    contacts = _contacts_over_cycle(GO2_GAIT_PHASE_PRESETS[gait], 0.45)

    assert np.any(np.all(contacts == 0, axis=1))


def test_swing_splines_use_physical_velocity_units_and_requested_peak():
    duration = mpc_utils.swing_duration(0.5, 3.0)
    phases = jnp.linspace(0.0, 1.0, 201)

    horizontal = mpc_utils.cubic_spline_xy(
        0.0, 0.08, -0.4, phases, duration
    )
    horizontal_velocity = mpc_utils.cubic_spline_xy_dot(
        0.0, 0.08, -0.4, phases, duration
    )
    vertical = mpc_utils.quartic_spline_z(
        0.0, 0.0, 0.03, phases, duration
    )
    vertical_velocity = mpc_utils.quartic_spline_z_dot(
        0.0, 0.0, 0.03, phases, duration
    )

    assert duration == pytest.approx(1.0 / 6.0)
    assert float(horizontal[0]) == pytest.approx(0.0)
    assert float(horizontal[-1]) == pytest.approx(0.08, abs=1e-6)
    assert float(horizontal_velocity[0]) == pytest.approx(-0.4)
    assert float(horizontal_velocity[-1]) == pytest.approx(0.0, abs=1e-5)
    assert float(vertical[0]) == pytest.approx(0.0)
    assert float(vertical[len(phases) // 2]) == pytest.approx(0.03, abs=1e-6)
    assert float(vertical[-1]) == pytest.approx(0.0, abs=1e-6)
    assert float(jnp.max(vertical)) == pytest.approx(0.03, abs=1e-6)
    assert float(vertical_velocity[0]) == pytest.approx(0.7)
    assert float(vertical_velocity[len(phases) // 2]) == pytest.approx(
        0.0, abs=1e-5
    )
    assert float(vertical_velocity[-1]) == pytest.approx(0.0, abs=1e-5)


def test_contact_system_excludes_swing_leg_constraints():
    matrix = jnp.arange(144, dtype=jnp.float32).reshape(12, 12)
    matrix = matrix @ matrix.T + jnp.eye(12)
    rhs = jnp.arange(12, dtype=jnp.float32)

    active_system, active_rhs = mask_contact_system(
        matrix, rhs, jnp.array([1.0, 1.0, 0.0, 0.0]), regularization=0.0
    )

    np.testing.assert_allclose(active_system[:6, :6], matrix[:6, :6])
    np.testing.assert_allclose(active_system[:6, 6:], 0.0)
    np.testing.assert_allclose(active_system[6:, :6], 0.0)
    np.testing.assert_allclose(active_system[6:, 6:], np.eye(6))
    np.testing.assert_allclose(active_rhs[:6], rhs[:6])
    np.testing.assert_allclose(active_rhs[6:], 0.0)


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"gait": "pace"}, "Unknown Go2 gait"),
        (
            {"gait": "trot", "initial_phase": [0.0, 0.0, 0.5, 0.5]},
            "either gait or initial_phase",
        ),
        ({"initial_phase": [0.0, 0.5]}, "shape"),
        ({"initial_phase": [0.0, 0.0, np.nan, 0.5]}, "finite"),
        ({"initial_phase": [0.0, 0.0, -0.1, 0.5]}, r"\[0, 1\)"),
        ({"initial_phase": [0.0, 0.0, 1.0, 0.5]}, r"\[0, 1\)"),
        ({"duty_factor": 0.0}, "duty_factor"),
        ({"duty_factor": 1.01}, "duty_factor"),
        ({"duty_factor": np.nan}, "duty_factor"),
        ({"step_frequency_hz": 0.0}, "step_frequency_hz"),
        ({"step_frequency_hz": np.inf}, "step_frequency_hz"),
        ({"step_height_m": -0.01}, "step_height_m"),
        ({"step_height_m": np.nan}, "step_height_m"),
    ],
)
def test_invalid_gait_parameters_are_rejected(kwargs, message):
    with pytest.raises(ValueError, match=message):
        _resolve_gait_parameters(_validation_config(), **kwargs)


def test_named_presets_reject_wrong_contact_order():
    config = _validation_config(contact_frame=["FR", "FL", "RR", "RL"])

    with pytest.raises(ValueError, match="contact order"):
        _resolve_gait_parameters(config, gait="bound_hind_first")


def test_selected_gait_survives_reset():
    controller = MPCControllerWrapper(
        config_go2,
        gait="bound_hind_first",
        duty_factor=0.45,
        step_frequency_hz=1.8,
        step_height_m=0.08,
    )
    qpos = np.concatenate([config_go2.p0, config_go2.quat0, config_go2.q0])
    qvel = np.zeros(6 + config_go2.n_joints)
    controller.contact_time = jnp.array([0.2, 0.2, 0.7, 0.7])
    controller.duty_factor = 0.6536288
    controller.step_height = 0.001

    controller.reset(qpos, qvel)

    np.testing.assert_array_equal(
        controller.contact_time, GO2_GAIT_PHASE_PRESETS["bound_hind_first"]
    )
    assert controller.gait_parameters["gait_name"] == "bound_hind_first"
    assert controller.duty_factor == 0.45
    assert controller.step_freq == 1.8
    assert controller.step_height == 0.08


def test_planned_diagnostics_are_the_schedule_passed_to_solve():
    controller = MPCControllerWrapper(
        config_go2,
        gait="bound_front_first",
        enable_planned_contact_diagnostics=True,
    )
    captured = {}

    def fake_solve(reference, parameter, weights, x0, x_warm, u_warm, v_warm):
        del reference, weights, x0
        captured["parameter"] = np.asarray(parameter, dtype=np.int8).copy()
        return x_warm, u_warm, v_warm

    controller._solve = fake_solve
    qpos = np.concatenate([config_go2.p0, config_go2.quat0, config_go2.q0])
    qvel = np.zeros(6 + config_go2.n_joints)
    command = np.array([0.2, 0.0, 0.0, 0.0, 0.0, 0.0, config_go2.robot_height])

    controller.run(qpos, qvel, command, np.zeros(config_go2.n_contact))

    np.testing.assert_array_equal(
        controller.planned_contact_schedule, captured["parameter"]
    )
    np.testing.assert_array_equal(
        controller.planned_contact_schedule[:, 0],
        controller.planned_contact_schedule[:, 1],
    )
    np.testing.assert_array_equal(
        controller.planned_contact_schedule[:, 2],
        controller.planned_contact_schedule[:, 3],
    )


def test_planned_diagnostics_must_be_enabled():
    controller = MPCControllerWrapper(config_go2)

    with pytest.raises(RuntimeError, match="diagnostics are disabled"):
        _ = controller.planned_contact_schedule


def test_wrapper_rejects_inconsistent_solver_initial_state():
    controller = MPCControllerWrapper(config_go2, gait="bound_front_first")
    qpos = np.concatenate([config_go2.p0, config_go2.quat0, config_go2.q0])
    qvel = np.zeros(6 + config_go2.n_joints)
    controller.reset(qpos, qvel)

    bad_x = controller.X0.at[0, 7].add(1.0)
    bad_u = controller.U0.at[0, 0].set(10_000.0)
    _, _, _, tau, q_des, _ = controller.update_and_extract(
        bad_u,
        bad_x,
        controller.V0,
        jnp.concatenate(
            [qpos, qvel, controller.liftoff, jnp.zeros(3 * config_go2.n_contact)]
        ),
        controller.X0,
        controller.U0,
    )

    np.testing.assert_allclose(tau, 0.0)
    np.testing.assert_allclose(q_des, qpos[7:])


def test_batched_wrapper_rejects_gait_overrides_explicitly():
    with pytest.raises(NotImplementedError, match="does not support gait overrides"):
        BatchedMPCControllerWrapper(
            config_go2,
            n_env=2,
            gait="bound_hind_first",
        )


def test_interactive_demo_defaults_preserve_trot_and_training_speed_range():
    args = _parser().parse_args([])

    _validate_args(args)
    assert args.gait == "trot"
    assert args.duty_factor == 0.5
    assert args.initial_vx == 0.0
    assert (args.min_vx, args.max_vx) == (0.0, 0.5)
    assert args.max_yaw_rate == 0.0


def test_interactive_demo_accepts_bound_and_rejects_unsafe_cli_combinations():
    bound_args = _parser().parse_args(
        [
            "--gait=bound_hind_first",
            "--initial-vx=0.2",
            "--headless",
            "--duration-seconds=0.1",
        ]
    )
    _validate_args(bound_args)

    outside_range = _parser().parse_args(["--initial-vx=0.6"])
    with pytest.raises(ValueError, match="initial-vx"):
        _validate_args(outside_range)

    unbounded_headless = _parser().parse_args(["--headless"])
    with pytest.raises(ValueError, match="requires --duration-seconds"):
        _validate_args(unbounded_headless)


def test_interactive_demo_clamps_keyboard_commands():
    env = SimpleNamespace(
        _ref_base_lin_vel_H=np.array([0.9, 0.2, -0.1]),
        _ref_base_ang_yaw_dot=2.0,
    )

    command = _clamp_keyboard_command(
        env,
        min_vx=0.0,
        max_vx=0.5,
        max_yaw_rate=1.0,
    )

    assert command == (0.5, 1.0)
    np.testing.assert_array_equal(env._ref_base_lin_vel_H, [0.5, 0.0, 0.0])
    assert env._ref_base_ang_yaw_dot == 1.0
