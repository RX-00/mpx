"""Focused checks for the Go2 barrel-roll MPC definition."""

import sys
from pathlib import Path

import numpy as np


MPX_ROOT = Path(__file__).resolve().parents[1]
if str(MPX_ROOT) not in sys.path:
    sys.path.insert(0, str(MPX_ROOT))

from mpx.config import config_barrel_roll as config


def test_go2_model_entities_and_dimensions_resolve():
    config.validate_go2_model()


def test_fixed_one_second_reference_is_finite_and_staged():
    reference, parameter = config.reference(
        config.N + 1,
        config.dt,
        config.n_joints,
        config.n_contact,
        config.p_legs0,
        config.q0,
    )
    reference = np.asarray(reference)
    parameter = np.asarray(parameter)

    assert reference.shape[0] == config.N + 1
    assert parameter.shape == (config.N + 1, config.n_contact + 3 * config.n_contact)
    assert np.isfinite(reference).all()
    assert np.isfinite(parameter).all()
    assert config.N * config.dt == 1.0
    contacts = parameter[:, : config.n_contact]
    assert np.array_equal(contacts[0], [1, 1, 1, 1])
    assert np.array_equal(contacts[20], [0, 1, 0, 1])
    assert np.array_equal(contacts[40], [0, 0, 0, 0])
    assert np.array_equal(contacts[80], [1, 1, 1, 1])
    assert np.isclose(
        config.ROLL_DIRECTION_SIGN
        * (2 * np.pi / (config.ROLL_END_TIME - config.ROLL_START_TIME))
        * (config.ROLL_END_TIME - config.ROLL_START_TIME),
        2 * np.pi,
    )
