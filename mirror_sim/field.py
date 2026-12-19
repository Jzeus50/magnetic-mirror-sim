"""Magnetic field of a simple magnetic mirror made from two coaxial current loops.

Everything is in SI units (metres, amperes, tesla).

The field of a single circular loop has an exact closed form in terms of the
complete elliptic integrals K(m) and E(m). We compute those with the
arithmetic-geometric mean (AGM), so the only dependency is numpy.
"""

import numpy as np

MU0 = 1.25663706212e-6  # vacuum permeability [T m / A]


def ellipke(m, tol=1e-15, max_iter=30):
    """Complete elliptic integrals of the first and second kind, K(m) and E(m).

    Uses the parameter convention m = k^2 (the same one scipy uses).
    The AGM converges quadratically, so a handful of iterations is enough
    everywhere except right next to a wire, where no particle ever goes.
    """
    m = np.asarray(m, dtype=float)
    a = np.ones_like(m)
    b = np.sqrt(1.0 - m)
    c = np.sqrt(m)
    power = 0.5          # 2^(n-1) for n = 0
    total = power * c**2
    for _ in range(max_iter):
        a, b, c = 0.5 * (a + b), np.sqrt(a * b), 0.5 * (a - b)
        power *= 2.0
        total = total + power * c**2
        if np.all(np.abs(c) < tol):
            break
    K = np.pi / (2.0 * a)
    E = K * (1.0 - total)
    return K, E


class CurrentLoop:
    """A circular loop of radius `radius` [m] in the plane z = `z0`, centred on the
    z axis, carrying current `current` [A] (counter-clockwise seen from +z)."""

    def __init__(self, radius, z0, current):
        self.a = float(radius)
        self.z0 = float(z0)
        self.current = float(current)

    def field_rz(self, r, z):
        """Return (B_r, B_z) at cylindrical coordinates (r, z)."""
        r = np.asarray(r, dtype=float)
        z = np.asarray(z, dtype=float)
        a, zeta = self.a, z - self.z0
        alpha2 = a**2 + r**2 + zeta**2 - 2.0 * a * r
        beta2 = a**2 + r**2 + zeta**2 + 2.0 * a * r
        beta = np.sqrt(beta2)
        m = 1.0 - alpha2 / beta2
        K, E = ellipke(m)
        C = MU0 * self.current / np.pi

        Bz = C / (2.0 * alpha2 * beta) * ((a**2 - r**2 - zeta**2) * E + alpha2 * K)

        # B_r is exactly zero on the axis; avoid dividing by r = 0 there.
        on_axis = r < 1e-12
        r_safe = np.where(on_axis, 1.0, r)
        Br = C * zeta / (2.0 * alpha2 * beta * r_safe) * ((a**2 + r**2 + zeta**2) * E - alpha2 * K)
        Br = np.where(on_axis, 0.0, Br)
        return Br, Bz

    def flux_function(self, r, z):
        """Return psi = r * A_phi. Lines of constant psi are magnetic field lines."""
        r = np.asarray(r, dtype=float)
        z = np.asarray(z, dtype=float)
        a, zeta = self.a, z - self.z0
        m = 4.0 * a * r / ((a + r) ** 2 + zeta**2)
        K, E = ellipke(m)
        k = np.sqrt(np.maximum(m, 1e-300))
        r_safe = np.maximum(r, 1e-300)
        A_phi = MU0 * self.current / (np.pi * k) * np.sqrt(a / r_safe) * ((1.0 - m / 2.0) * K - E)
        return np.where(r < 1e-12, 0.0, r * A_phi)

    def on_axis_bz(self, z):
        """Textbook on-axis field, used to test field_rz."""
        zeta = np.asarray(z, dtype=float) - self.z0
        return MU0 * self.current * self.a**2 / (2.0 * (self.a**2 + zeta**2) ** 1.5)


class MagneticMirror:
    """Two identical coaxial loops at z = -half_length and z = +half_length.

    The field is weakest at the centre (z = 0) and strongest near the coils, so
    field lines bulge outward in the middle and pinch together at the ends.
    """

    def __init__(self, coil_radius, half_length, current):
        self.coil_radius = float(coil_radius)
        self.half_length = float(half_length)
        self.loops = [
            CurrentLoop(coil_radius, -half_length, current),
            CurrentLoop(coil_radius, +half_length, current),
        ]

    @classmethod
    def with_center_field(cls, coil_radius, half_length, B_center):
        """Build a mirror whose on-axis field at z = 0 equals `B_center` [T]."""
        unit = cls(coil_radius, half_length, 1.0)
        b_per_amp = unit.on_axis_bz(0.0)
        return cls(coil_radius, half_length, B_center / b_per_amp)

    @property
    def current(self):
        return self.loops[0].current

    def field_rz(self, r, z):
        Br = 0.0
        Bz = 0.0
        for loop in self.loops:
            br, bz = loop.field_rz(r, z)
            Br = Br + br
            Bz = Bz + bz
        return Br, Bz

    def field(self, pos):
        """Cartesian field B (shape (..., 3)) at Cartesian positions pos (shape (..., 3))."""
        x, y, z = pos[..., 0], pos[..., 1], pos[..., 2]
        r = np.hypot(x, y)
        Br, Bz = self.field_rz(r, z)
        r_safe = np.where(r < 1e-12, 1.0, r)
        Bx = np.where(r < 1e-12, 0.0, Br * x / r_safe)
        By = np.where(r < 1e-12, 0.0, Br * y / r_safe)
        return np.stack([Bx, By, Bz], axis=-1)

    def flux_function(self, r, z):
        return sum(loop.flux_function(r, z) for loop in self.loops)

    def on_axis_bz(self, z):
        return sum(loop.on_axis_bz(z) for loop in self.loops)

    def axis_profile(self, n=4001):
        """On-axis field from the centre out to a bit past the coil."""
        z = np.linspace(0.0, 1.5 * self.half_length, n)
        return z, self.on_axis_bz(z)

    def mirror_ratio(self):
        """R = B_max / B_min along the axis (B_min is at the centre)."""
        z, B = self.axis_profile()
        return B.max() / B[0]

    def peak_position(self):
        """Where the on-axis field peaks (just inside the coil plane)."""
        z, B = self.axis_profile()
        return z[np.argmax(B)]
