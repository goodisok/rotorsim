"""Tests for StateLogger — simulation history recording."""

import numpy as np
import pytest
from rotorsim.core.state import SimState
from rotorsim.core.logger import StateLogger


class TestStateLoggerBasic:
    """Basic record/retrieve functionality."""

    def test_logger_starts_empty(self):
        logger = StateLogger()
        data = logger.to_arrays()
        assert data is None
        assert len(logger) == 0

    def test_record_single_state(self):
        logger = StateLogger()
        state = SimState(pos=np.array([1.0, 2.0, 3.0]))
        logger.record(0.0, state)
        assert len(logger) == 1

    def test_record_multiple_states(self):
        logger = StateLogger()
        for i in range(10):
            logger.record(float(i), SimState(pos=np.array([i, 0.0, 0.0])))
        assert len(logger) == 10

    def test_record_appends(self):
        logger = StateLogger()
        logger.record(0.0, SimState())
        logger.record(0.1, SimState(pos=np.array([1.0, 0.0, 0.0])))
        assert len(logger) == 2


class TestStateLoggerExport:
    """Export to numpy arrays."""

    def test_to_arrays_single_row(self):
        logger = StateLogger()
        state = SimState(
            pos=np.array([1.0, 2.0, 3.0]),
            vel=np.array([0.1, 0.2, 0.3]),
            quat=np.array([1.0, 0.0, 0.0, 0.0]),
            omega=np.array([0.0, 0.0, 0.0]),
        )
        logger.record(5.0, state)
        data = logger.to_arrays()
        assert data is not None
        t, pos, vel, quat, omega = data
        assert t.shape == (1,)
        assert t[0] == 5.0
        assert pos.shape == (1, 3)
        assert np.allclose(pos[0], [1.0, 2.0, 3.0])
        assert vel.shape == (1, 3)
        assert quat.shape == (1, 4)
        assert omega.shape == (1, 3)

    def test_to_arrays_multiple_rows_shape(self):
        logger = StateLogger()
        for i in range(5):
            logger.record(float(i), SimState(pos=np.array([i, 0.0, 0.0])))
        data = logger.to_arrays()
        assert data is not None
        t, pos, vel, quat, omega = data
        assert t.shape == (5,)
        assert pos.shape == (5, 3)
        assert np.allclose(pos[:, 0], [0, 1, 2, 3, 4])

    def test_to_arrays_returns_none_when_empty(self):
        logger = StateLogger()
        assert logger.to_arrays() is None


class TestStateLoggerReset:
    """Reset and clear."""

    def test_reset_clears_all(self):
        logger = StateLogger()
        logger.record(0.0, SimState())
        logger.record(0.1, SimState())
        logger.reset()
        assert len(logger) == 0
        assert logger.to_arrays() is None


class TestDecimation:
    """Every-N-step recording."""

    def test_decimate10_records_every_10th(self):
        logger = StateLogger(decimation=10)
        for i in range(100):
            logger.record(float(i) * 0.001, SimState(pos=np.array([i, 0.0, 0.0])))
        data = logger.to_arrays()
        assert data is not None
        t, pos, _, _, _ = data
        assert t.shape == (10,)
        # Decimation=10 records at call #10, #20, ... #100 (1-indexed),
        # so with range(100) it captures i=9, 19, 29, ..., 99
        assert np.allclose(pos[:, 0], [9, 19, 29, 39, 49, 59, 69, 79, 89, 99])

    def test_decimate1_records_every_step(self):
        logger = StateLogger(decimation=1)
        for i in range(5):
            logger.record(float(i), SimState())
        assert len(logger) == 5


class TestSimulatorIntegration:
    """StateLogger works with Simulator."""

    def test_integrated_with_simulator(self):
        from rotorsim.io.config import RotorConfig
        from rotorsim.core.simulator import Simulator

        cfg = RotorConfig(
            mass=1.5,
            arm_length=0.255,
            arm_angle=np.deg2rad(45),
            motor_count=4,
            kf=8.54858e-6,
            km=1.6e-7,
            motor_tau=0.02,
            g=9.80665,
            dt=0.001,
            method="rk4",
        )
        sim = Simulator(cfg)
        logger = StateLogger(decimation=100)  # record every 0.1s

        hover_omega = np.sqrt(1.5 * 9.80665 / (4 * 8.54858e-6))
        omegas = np.full(4, hover_omega)
        directions = np.array([1, -1, 1, -1])

        for _ in range(1000):  # 1 second
            logger.record(sim.t, sim.state)
            sim.step(omegas, directions)

        # Final record after loop
        logger.record(sim.t, sim.state)

        data = logger.to_arrays()
        assert data is not None
        t, pos, _, _, _ = data
        # 1000 loop calls (records at call 100,200,...,1000) = 10 records.
        # Final extra call is #1001 → 1001%100≠0 → skipped.
        assert t.shape[0] == 10
