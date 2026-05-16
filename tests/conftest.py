"""
conftest.py — Pytest fixtures for rotorsim.

Provides shared test fixtures: default quad_x config, zero state, etc.
"""

import os
import pytest
import numpy as np

# Point tests to the example configs
CONFIG_DIR = os.path.join(os.path.dirname(__file__), "examples", "configs")
QUAD_X_CONFIG = os.path.join(CONFIG_DIR, "quad_x.yaml")


@pytest.fixture
def quad_x_config_path():
    """Return the path to the standard quad_x.yaml config."""
    assert os.path.exists(QUAD_X_CONFIG), f"Missing {QUAD_X_CONFIG}"
    return QUAD_X_CONFIG


@pytest.fixture
def quat_identity():
    """Identity quaternion: [w=1, x=0, y=0, z=0]."""
    return np.array([1.0, 0.0, 0.0, 0.0])


@pytest.fixture
def quat_90deg_yaw():
    """90° yaw quaternion: cos(45°), 0, 0, sin(45°)."""
    a = np.sqrt(2) / 2  # cos(45°) = sin(45°)
    return np.array([a, 0.0, 0.0, a])
