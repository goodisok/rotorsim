#!/usr/bin/env python3
"""
End-to-end flight demo — hover → climb → descend → land.

Full pipeline:
  Simulator ←→ QuadXMixer → MotorDynamics → Simulator

Logs all states and saves to NumPy NPZ for plotting.

Usage:
    python scripts/flight_demo.py
    python scripts/flight_demo.py --duration 5
"""

import argparse
import sys
from pathlib import Path

# Allow running script from anywhere
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np

from rotorsim.io.config import RotorConfig, InertiaConfig
from rotorsim.core.simulator import Simulator
from rotorsim.core.logger import StateLogger
from rotorsim.core.motor_dynamics import MotorDynamics
from rotorsim.control.mixer import QuadXMixer

# ── Default configuration ─────────────────────────────────────────────────────

def quad_config(dt: float = 0.001) -> RotorConfig:
    """Standard quad-X with moderate drag for realism."""
    return RotorConfig(
        mass=1.5,
        inertia=InertiaConfig(Ixx=0.03, Iyy=0.03, Izz=0.06),
        arm_length=0.255,
        arm_angle=np.deg2rad(45.0),
        motor_count=4,
        kf=8.54858e-6,
        km=1.6e-7,
        motor_tau=0.02,
        g=9.80665,
        rho=1.225,
        cd=0.5,
        body_area=0.1,
        method="rk4",
        dt=dt,
    )


# ── Flight script ─────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Quadcopter flight demo")
    parser.add_argument("--duration", type=float, default=4.0,
                        help="Total flight duration (s)")
    parser.add_argument("--output", type=str, default="flight_log.npz",
                        help="Output log file")
    parser.add_argument("--dt", type=float, default=0.001,
                        help="Integration step (s)")
    parser.add_argument("--no-motor-lag", action="store_true",
                        help="Skip motor dynamics (instant response)")
    args = parser.parse_args()

    cfg = quad_config(dt=args.dt)
    hover_omega = np.sqrt(cfg.mass * cfg.g / (4 * cfg.kf))
    hover_rpm = hover_omega * 60 / (2 * np.pi)
    directions = np.array([1, -1, 1, -1])  # CW/CCW pattern

    print(f"Quad-X demo | mass={cfg.mass}kg  hover={hover_rpm:.0f} rpm")
    print(f"dt={cfg.dt}s  duration={args.duration}s  "
          f"steps={int(args.duration/cfg.dt)}")
    print(f"Drag: cd={cfg.cd}  area={cfg.body_area}m²  rho={cfg.rho}kg/m³")
    print(f"Motor lag: {'off' if args.no_motor_lag else f'τ={cfg.motor_tau}s'}")

    # ── Setup ─────────────────────────────────────────────────────────
    sim = Simulator(cfg)
    mixer = QuadXMixer(cfg)

    # 4 independent motor-dynamics instances
    if args.no_motor_lag:
        motors = None
    else:
        motors = [MotorDynamics(tau=cfg.motor_tau, dt=cfg.dt)
                  for _ in range(4)]

    logger = StateLogger()

    # ── Flight plan ───────────────────────────────────────────────────
    # throttle: > 10 means absolute omega (rad/s) in QuadXMixer
    # Phase fractions: hover(10%) → climb(20%) → hover_hi(15%) → descend(30%) → land(25%)
    total = args.duration
    phases = [
        {"name": "hover",    "throttle": hover_omega,          "duration": total * 0.10},
        {"name": "climb",    "throttle": hover_omega * 1.02,   "duration": total * 0.20},
        {"name": "hover_hi", "throttle": hover_omega,          "duration": total * 0.15},
        {"name": "descend",  "throttle": hover_omega * 0.98,   "duration": total * 0.30},
        {"name": "land",     "throttle": hover_omega * 0.99,   "duration": total * 0.25},
    ]

    total_steps = sum(int(p["duration"] / cfg.dt) for p in phases)
    print(f"Flight plan: {len(phases)} phases, {total_steps} steps total\n")

    # ── Run ───────────────────────────────────────────────────────────
    step = 0
    for phase in phases:
        n = int(phase["duration"] / cfg.dt)
        throttle = phase["throttle"]

        for _ in range(n):
            # Mixer: [throttle, roll, pitch, yaw] → motor omega commands
            omega_cmd = mixer.mix(throttle, 0.0, 0.0, 0.0)

            if motors is not None:
                omega_actual = np.array([
                    m.update(m.omega, omega_cmd[i])
                    for i, m in enumerate(motors)
                ])
            else:
                omega_actual = omega_cmd

            # Simulator step
            sim.step(omega_actual, directions)
            logger.record(sim.t, sim.state)

            step += 1

            # Land detection: stop when near ground
            if phase["name"] == "land" and sim.state.z < 0.005:
                print(f"  Touchdown at t={sim.t:.2f}s  z={sim.state.z:.4f}m  "
                      f"vz={sim.state.vz:.3f}m/s")
                break

    # ── Summary ───────────────────────────────────────────────────────
    n_frames = len(logger)
    arrays = logger.to_arrays()
    t, pos, vel, quat, omega = arrays

    print(f"\nFlight complete: {step} steps, {sim.t:.2f}s, {n_frames} log frames")
    print(f"  Final position: [{sim.state.x:.3f}, {sim.state.y:.3f}, "
          f"{sim.state.z:.3f}] m")
    print(f"  Final velocity: [{sim.state.vx:.3f}, {sim.state.vy:.3f}, "
          f"{sim.state.vz:.3f}] m/s")
    print(f"  Peak altitude:  {pos[:, 2].max():.3f} m")
    print(f"  Max speed:      {np.linalg.norm(vel, axis=1).max():.3f} m/s")

    # ── Save ──────────────────────────────────────────────────────────
    np.savez(args.output, t=t, pos=pos, vel=vel, quat=quat, omega=omega)
    filesize = Path(args.output).stat().st_size
    print(f"\nLog saved to {args.output} ({filesize} bytes, {n_frames} frames)")


if __name__ == "__main__":
    main()
