"""Single-environment G1 torso inertial perturbations in SI units."""

import numpy as np


def _shift(r):
    return (r @ r) * np.eye(3) - np.outer(r, r)


def _box_inputs(mass, position, half_size):
    mass = float(mass)
    p = np.asarray(position, dtype=np.float64)
    h = np.asarray(half_size, dtype=np.float64)
    if p.shape != (3,) or h.shape != (3,):
        raise ValueError("position and half_size must each have shape (3,)")
    if not (np.isfinite(mass) and np.isfinite(p).all() and np.isfinite(h).all()):
        raise ValueError("box parameters must be finite")
    if mass < 0 or np.any(h < 0):
        raise ValueError("box mass and half sizes must be nonnegative")
    return mass, p, h


def inertia_vector(mass, position, half_size):
    """Return [mass, first moment xyz, origin inertia xx yy zz xy xz yz] for a box."""
    mass, p, h = _box_inputs(mass, position, half_size)
    x, y, z = p
    xx, yy, zz = p * p + h * h / 3.0
    return mass * np.array([1, x, y, z, yy + zz, xx + zz, xx + yy, -x*y, -x*z, -y*z])


class InertiaBasis:
    """Apply absolute changes relative to the nominal torso, never the last update."""

    def __init__(self, backend):
        if backend.backend_type != "mujoco" or backend.num_envs != 1:
            raise ValueError("InertiaBasis requires one MuJoCo environment")
        self._backend = backend
        body = backend.get_body_id("torso_link")
        self._env_ids = np.array([0], dtype=np.int64)
        self._body_ids = np.array([body], dtype=np.int64)
        self._mass = float(backend.get_body_mass()[body])
        self._com = backend.get_body_ipos()[body].copy()
        self._inertia = backend.get_body_inertia_tensor()[body].copy()
        self._moment = self._mass * self._com
        self._origin = self._inertia + self._mass * _shift(self._com)

    def _apply(self, mass, com, inertia):
        self._backend.set_body_mass_and_com(
            self._env_ids,
            self._body_ids,
            mass=np.array([[mass]]),
            center_of_mass=com[None, None, :],
            inertia_tensor=inertia[None, None, :, :],
        )

    def set_inertia(self, delta):
        """Apply a signed body-origin inertial delta in inertia_vector order."""
        d = np.asarray(delta, dtype=np.float64)
        if d.shape != (10,) or not np.isfinite(d).all():
            raise ValueError("delta must be a finite vector of shape (10,)")
        if not d.any():
            self._apply(self._mass, self._com, self._inertia)
            return
        mass = self._mass + d[0]
        if mass <= 0:
            raise ValueError("total torso mass must be positive")
        com = (self._moment + d[1:4]) / mass
        xx, yy, zz, xy, xz, yz = d[4:]
        origin = self._origin + np.array([[xx, xy, xz], [xy, yy, yz], [xz, yz, zz]])
        self._apply(mass, com, origin - mass * _shift(com))

    def set_box(self, mass, position, half_size):
        """Compose a rigid body-aligned box directly about the combined COM."""
        mass, p, h = _box_inputs(mass, position, half_size)
        total = self._mass + mass
        offset = p - self._com
        com = self._com + (mass / total) * offset
        a, b, c = h * h
        box = (mass / 3.0) * np.diag([b + c, a + c, a + b])
        reduced_mass = self._mass * mass / total
        self._apply(total, com, self._inertia + box + reduced_mass * _shift(offset))
