# rotorsim

[![Tests](https://img.shields.io/badge/tests-150%20passed-brightgreen)](https://github.com/goodisok/rotorsim)
[![Python](https://img.shields.io/badge/python-3.10%2B-blue)](https://pypi.org/project/rotorsim/)
[![License](https://img.shields.io/badge/license-MIT-green)](LICENSE)

Open-source multirotor flight dynamics library in Python.

> [中文说明](#rotorsim-中文说明)

**rotorsim** is a pure-Python 6-DOF quadcopter dynamics simulator — ideal for control algorithm development, reinforcement learning environments, and flight dynamics education. Zero external simulators required: you supply motor speeds, rotorsim computes forces, torques, and integrates the equations of motion.

## Features

- **6-DOF Rigid Body** — position, velocity, attitude (quaternion/DCM/Euler), angular velocity
- **3 Integrators** — Euler, Midpoint, RK4
- **Propulsion** — quadratic thrust/torque model with 1st-order motor dynamics
- **Forces** — gravity + quadratic body-frame drag
- **Control Mixer** — Quad-X mixer (throttle/roll/pitch/yaw → motor commands)
- **Config-Driven** — YAML/JSON config files for rapid vehicle prototyping
- **Logging** — built-in state logger with NPZ export
- **Motor Lag** — configurable 1st-order motor dynamics for realistic response

## Installation

```bash
pip install rotorsim
```

## Quick Start

```python
import numpy as np
from rotorsim.io.config import RotorConfig, InertiaConfig
from rotorsim.core.simulator import Simulator

# Configure a standard quadcopter
cfg = RotorConfig(
    mass=1.5, arm_length=0.255, arm_angle=np.deg2rad(45),
    motor_count=4, kf=8.55e-6, km=1.6e-7,
    inertia=InertiaConfig(Ixx=0.03, Iyy=0.03, Izz=0.06),
    dt=0.001, method="rk4",
)

# Create simulator and run
sim = Simulator(cfg)
hover_omega = np.sqrt(cfg.mass * cfg.g / (4 * cfg.kf))
directions = np.array([1, -1, 1, -1])  # CW/CCW

for _ in range(1000):
    sim.step(np.array([hover_omega] * 4), directions)

print(f"Position: {sim.state.pos}")
print(f"Velocity: {sim.state.vel}")
```

## Run the Demo

```bash
python scripts/flight_demo.py --duration 4
```

Full flight: hover → climb → hover → descend → land.

## Architecture

```
rotorsim/
├── math/          # Quaternion, rotation math
├── core/          # State, integration, simulator, logger, motor dynamics
├── propulsion/    # Motor thrust/torque models
├── forces/        # Gravity, drag
├── control/       # Control mixer (Quad-X)
├── io/            # Config loading, dataclasses
├── aero/          # Advanced aerodynamic models (planned)
└── integration/   # External simulator integration (planned)
```

## Testing

```bash
# Full suite
python -m pytest tests/ -v

# Single module
python -m pytest tests/test_drag.py -v
```

150 tests, all passing.

## License

MIT

---

# rotorsim 中文说明

开源的 Python 多旋翼飞行动力学库。

**rotorsim** 是纯 Python 实现的六自由度四旋翼动力学仿真器——适用于控制算法开发、强化学习环境、飞行动力学教学。无需任何外部仿真器：你提供电机转速，rotorsim 计算力/力矩并积分运动方程。

## 特性

- **六自由度刚体** — 位置、速度、姿态（四元数/DCM/欧拉角）、角速度
- **3 种积分器** — 欧拉法、中点法、RK4
- **推进模型** — 二次推力/力矩 + 一阶电机延迟
- **力模型** — 重力 + 二次机身阻力
- **控制混控器** — Quad-X 混控（油门/滚转/俯仰/偏航 → 电机指令）
- **配置驱动** — YAML/JSON 配置快速切换机型
- **日志记录** — 内置状态记录器，支持 NPZ 导出
- **电机延迟** — 可配置的一阶电机动力学

## 安装

```bash
pip install rotorsim
```

## 快速开始

```python
import numpy as np
from rotorsim.io.config import RotorConfig, InertiaConfig
from rotorsim.core.simulator import Simulator

cfg = RotorConfig(
    mass=1.5, arm_length=0.255, arm_angle=np.deg2rad(45),
    motor_count=4, kf=8.55e-6, km=1.6e-7,
    inertia=InertiaConfig(Ixx=0.03, Iyy=0.03, Izz=0.06),
    dt=0.001, method="rk4",
)

sim = Simulator(cfg)
hover_omega = np.sqrt(cfg.mass * cfg.g / (4 * cfg.kf))
directions = np.array([1, -1, 1, -1])

for _ in range(1000):
    sim.step(np.array([hover_omega] * 4), directions)

print(f"位置: {sim.state.pos}")
print(f"速度: {sim.state.vel}")
```

## 运行演示

```bash
python scripts/flight_demo.py --duration 4
```

完整飞行：悬停 → 爬升 → 悬停 → 下降 → 着陆。

## 测试

```bash
python -m pytest tests/ -v   # 全量 150 项，全部通过
```
