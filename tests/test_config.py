"""
test_config.py — Unit tests for rotorsim.io.config.

Tests RotorConfig dataclass creation, YAML parsing, and basic validation.
"""

import numpy as np
import pytest
from rotorsim.io.config import RotorConfig, load_config, InertiaConfig


class TestRotorConfig:
    """RotorConfig dataclass creation and defaults."""

    def test_default_config(self):
        """Default config has reasonable values."""
        c = RotorConfig()
        assert c.mass > 0
        assert c.arm_length > 0

    def test_custom_config(self):
        """All fields settable via constructor."""
        c = RotorConfig(
            mass=2.0,
            arm_length=0.3,
            arm_angle=np.deg2rad(60),
            kf=1e-5,
            km=2e-7,
            dt=0.002,
            g=9.81,
            motor_count=6,
            motor_tau=0.03,
        )
        assert c.mass == 2.0
        assert c.arm_length == 0.3
        assert c.arm_angle == pytest.approx(np.deg2rad(60))
        assert c.motor_count == 6

    def test_inertia_config(self):
        """InertiaConfig stores diagonal moments."""
        I = InertiaConfig(Ixx=0.03, Iyy=0.03, Izz=0.06)
        assert I.Ixx == 0.03
        assert I.as_diagonal().shape == (3, 3)

    def test_inertia_as_diagonal(self):
        """as_diagonal returns a proper 3x3 diagonal matrix."""
        I = InertiaConfig(Ixx=0.01, Iyy=0.02, Izz=0.03)
        J = I.as_diagonal()
        np.testing.assert_allclose(np.diag(J), [0.01, 0.02, 0.03])
        # Off-diagonals are zero
        assert J[0, 1] == 0.0
        assert J[1, 0] == 0.0


class TestLoadConfig:
    """YAML config loading."""

    def test_load_quad_x(self):
        """Load the quad_x.yaml example config."""
        import os
        cfg_path = os.path.join(
            os.path.dirname(__file__), "..", "examples", "configs", "quad_x.yaml"
        )
        cfg = load_config(cfg_path)
        assert cfg.mass == 1.5
        assert cfg.arm_length == 0.255
        assert cfg.arm_angle == pytest.approx(np.deg2rad(45.0))
        assert cfg.g == 9.80665

    def test_load_quad_x_inertia(self):
        """Config loads inertia correctly."""
        import os
        cfg_path = os.path.join(
            os.path.dirname(__file__), "..", "examples", "configs", "quad_x.yaml"
        )
        cfg = load_config(cfg_path)
        assert cfg.inertia.Ixx == 0.029125
        assert cfg.inertia.Iyy == 0.029125
        assert cfg.inertia.Izz == 0.055225
