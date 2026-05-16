"""
integration.py — ODE integration methods for multirotor dynamics.

Provides classical integration schemes:
  - Euler (1st order)
  - Midpoint (2nd order, symplectic-like)
  - RK4 (4th order, workhorse)

All functions accept a derivative function f(t, y) → dy/dt
and return the state at the next time step.

Usage
-----
>>> from rotorsim.core.integration import rk4_step
>>> y_next = rk4_step(my_ode, t, y, dt)
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

__all__ = ["euler_step", "midpoint_step", "rk4_step"]


def euler_step(
    f, t: float, y: NDArray, dt: float
) -> NDArray:
    """
    Forward Euler step: y_{n+1} = y_n + dt * f(t_n, y_n).

    O(dt) accuracy. Simple but not recommended for production
    multirotor simulations due to energy drift.

    Parameters
    ----------
    f : callable
        Derivative function f(t, y) → dy/dt.
    t : float
        Current time.
    y : ndarray
        Current state vector.
    dt : float
        Time step.

    Returns
    -------
    ndarray
        State at t + dt.
    """
    return y + dt * f(t, y)


def midpoint_step(
    f, t: float, y: NDArray, dt: float
) -> NDArray:
    """
    Explicit midpoint (modified Euler) step.

    k1 = f(t_n, y_n)
    k2 = f(t_n + dt/2, y_n + dt/2 * k1)
    y_{n+1} = y_n + dt * k2

    O(dt²) accuracy. Good balance of simplicity and accuracy
    for many multirotor applications.

    Parameters
    ----------
    f : callable
        Derivative function f(t, y) → dy/dt.
    t : float
        Current time.
    y : ndarray
        Current state vector.
    dt : float
        Time step.

    Returns
    -------
    ndarray
        State at t + dt.
    """
    k1 = f(t, y)
    k2 = f(t + 0.5 * dt, y + 0.5 * dt * k1)
    return y + dt * k2


def rk4_step(
    f, t: float, y: NDArray, dt: float
) -> NDArray:
    """
    Classical Runge-Kutta 4th order step.

    k1 = f(t_n, y_n)
    k2 = f(t_n + dt/2, y_n + dt/2 * k1)
    k3 = f(t_n + dt/2, y_n + dt/2 * k2)
    k4 = f(t_n + dt,   y_n + dt * k3)
    y_{n+1} = y_n + dt/6 * (k1 + 2*k2 + 2*k3 + k4)

    O(dt⁴) accuracy. The default choice for production multirotor
    simulations — excellent accuracy at modest cost.

    Parameters
    ----------
    f : callable
        Derivative function f(t, y) → dy/dt.
    t : float
        Current time.
    y : ndarray
        Current state vector.
    dt : float
        Time step.

    Returns
    -------
    ndarray
        State at t + dt.
    """
    k1 = f(t, y)
    k2 = f(t + 0.5 * dt, y + 0.5 * dt * k1)
    k3 = f(t + 0.5 * dt, y + 0.5 * dt * k2)
    k4 = f(t + dt, y + dt * k3)
    return y + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
