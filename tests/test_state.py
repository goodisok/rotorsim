"""
test_state.py — Unit tests for rotorsim.core.state.SimState.

Tests data integrity, copy semantics, and serialization (to_dict / to_numpy).
"""

import numpy as np
import pytest
from rotorsim.core.state import SimState


class TestSimStateCreation:
    """Construction and defaults."""

    def test_default_initialization(self):
        """Default state: zero position, zero velocity, identity attitude, zero angular velocity."""
        s = SimState()
        np.testing.assert_allclose(s.pos, [0.0, 0.0, 0.0])
        np.testing.assert_allclose(s.vel, [0.0, 0.0, 0.0])
        np.testing.assert_allclose(s.quat, [1.0, 0.0, 0.0, 0.0])
        np.testing.assert_allclose(s.omega, [0.0, 0.0, 0.0])

    def test_full_initialization(self):
        """All fields can be set explicitly."""
        pos = np.array([1.0, 2.0, -3.0])
        vel = np.array([0.1, -0.2, 0.3])
        quat = np.array([0.5, 0.5, 0.5, 0.5])
        omega = np.array([0.01, 0.02, 0.03])

        s = SimState(pos=pos, vel=vel, quat=quat, omega=omega)
        np.testing.assert_allclose(s.pos, pos)
        np.testing.assert_allclose(s.vel, vel)
        np.testing.assert_allclose(s.quat, quat)
        np.testing.assert_allclose(s.omega, omega)

    def test_quaternion_normalized_on_construction(self):
        """A non-unit quaternion is normalized automatically."""
        # 2 * identity should be normalized to unit
        s = SimState(quat=np.array([2.0, 0.0, 0.0, 0.0]))
        np.testing.assert_allclose(s.quat, [1.0, 0.0, 0.0, 0.0])


class TestSimStateCopy:
    """Copy semantics — state is independent after copy."""

    def test_copy_produces_independent_state(self):
        s1 = SimState(pos=np.array([10.0, 20.0, -5.0]))
        s2 = s1.copy()
        # Modify s2
        s2.pos[0] = 999.0
        # s1 should be unchanged
        assert s1.pos[0] == 10.0
        assert s2.pos[0] == 999.0


class TestSimStateSerialization:
    """to_dict and to_numpy produce correct outputs."""

    def test_to_dict_keys(self):
        """to_dict returns a flat dict with expected keys."""
        s = SimState()
        d = s.to_dict()
        assert "pos_x" in d
        assert "pos_y" in d
        assert "pos_z" in d
        assert "vel_x" in d
        assert "vel_y" in d
        assert "vel_z" in d
        assert "quat_w" in d
        assert "quat_x" in d
        assert "quat_y" in d
        assert "quat_z" in d
        assert "omega_p" in d
        assert "omega_q" in d
        assert "omega_r" in d

    def test_to_dict_values(self):
        """to_dict preserves numeric values."""
        s = SimState(
            pos=np.array([1.0, 2.0, 3.0]),
            omega=np.array([0.1, 0.2, 0.3]),
        )
        d = s.to_dict()
        assert d["pos_x"] == 1.0
        assert d["pos_y"] == 2.0
        assert d["pos_z"] == 3.0
        assert d["omega_p"] == 0.1
        assert d["omega_q"] == 0.2
        assert d["omega_r"] == 0.3

    def test_to_numpy(self):
        """to_numpy returns (pos, vel, quat, omega) tuple with correct shapes."""
        s = SimState(
            pos=np.array([1.0, 2.0, 3.0]),
            vel=np.array([0.1, 0.2, 0.3]),
            quat=np.array([1.0, 0.0, 0.0, 0.0]),
            omega=np.array([0.01, 0.02, 0.03]),
        )
        pos, vel, quat, omega = s.to_numpy()
        assert pos.shape == (3,)
        assert vel.shape == (3,)
        assert quat.shape == (4,)
        assert omega.shape == (3,)
        np.testing.assert_allclose(pos, [1.0, 2.0, 3.0])
