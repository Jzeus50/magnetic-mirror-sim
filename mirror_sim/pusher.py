"""Charged-particle motion with the Boris integrator.

The Boris method is the standard particle pusher in plasma codes. In a pure
magnetic field it rotates the velocity vector without changing its length, so
kinetic energy is conserved to round-off error no matter how long you run it.
"""

import numpy as np

E_CHARGE = 1.602176634e-19      # elementary charge [C]
AMU = 1.66053906660e-27         # atomic mass unit [kg]
DEUTERON_MASS = 2.013553212745 * AMU


def boris_rotate(v, B, q_over_m, dt):
    """Rotate velocities v (N, 3) about B (N, 3) through one time step dt."""
    t = (0.5 * q_over_m * dt) * B
    s = 2.0 * t / (1.0 + np.sum(t * t, axis=-1, keepdims=True))
    v_prime = v + np.cross(v, t)
    return v + np.cross(v_prime, s)


def gyro_period(B, q_over_m):
    return 2.0 * np.pi / (abs(q_over_m) * B)


def init_particles(mirror, energy_eV, pitch_deg, mass=DEUTERON_MASS, charge=E_CHARGE,
                   z0=0.0, gyrophase=0.0, gc_offset=0.0):
    """Start particles at z = z0 with their guiding centre on the axis
    (or a distance gc_offset [m] off the axis, along x).

    pitch_deg is the angle between the velocity and the magnetic field. One
    particle is made for each pitch angle. The particle itself sits one Larmor
    radius off the axis, so that it gyrates around the axis.
    Returns (positions, velocities), each of shape (N, 3).
    """
    pitch = np.radians(np.atleast_1d(np.asarray(pitch_deg, dtype=float)))
    n = pitch.size
    speed = np.sqrt(2.0 * energy_eV * E_CHARGE / mass)

    gc = np.zeros((n, 3))
    gc[:, 0] = gc_offset
    gc[:, 2] = z0
    B = mirror.field(gc)                      # on the axis this points along +z
    Bmag = np.linalg.norm(B, axis=-1, keepdims=True)
    b = B / Bmag

    # Two unit vectors perpendicular to b (b is along z on the axis).
    e1 = np.cross(b, np.array([0.0, 1.0, 0.0]))
    e1 /= np.linalg.norm(e1, axis=-1, keepdims=True)
    e2 = np.cross(b, e1)

    v_par = speed * np.cos(pitch)[:, None] * b
    v_perp = speed * np.sin(pitch)[:, None] * (np.cos(gyrophase) * e1 + np.sin(gyrophase) * e2)
    v = v_par + v_perp

    # Particle = guiding centre + (m / (q B^2)) (B x v)
    pos = gc + (mass / (charge * Bmag**2)) * np.cross(B, v)
    return pos, v


def run(mirror, pos, vel, q_over_m, dt, n_steps, record_every=1, z_wall=None):
    """Push particles for n_steps steps of length dt.

    Velocities live at half steps (leapfrog), so the initial velocity is first
    moved back half a step. If z_wall is given, a particle counts as escaped
    the first time |z| exceeds it.

    Returns a dict with recorded times t (M,), positions x (M, N, 3),
    velocities v (M, N, 3), the escaped flags (N,) and the largest |z| that
    each particle reached before escaping.
    """
    x = np.array(pos, dtype=float)
    v = boris_rotate(np.array(vel, dtype=float), mirror.field(x), q_over_m, -0.5 * dt)
    n = x.shape[0]

    escaped = np.zeros(n, dtype=bool)
    max_abs_z = np.abs(x[:, 2]).copy()
    ts, xs, vs = [0.0], [x.copy()], [v.copy()]

    for step in range(1, n_steps + 1):
        v = boris_rotate(v, mirror.field(x), q_over_m, dt)
        x = x + v * dt
        if z_wall is not None:
            still_in = ~escaped
            max_abs_z[still_in] = np.maximum(max_abs_z[still_in], np.abs(x[still_in, 2]))
            escaped |= np.abs(x[:, 2]) > z_wall
        if step % record_every == 0:
            ts.append(step * dt)
            xs.append(x.copy())
            vs.append(v.copy())

    return {
        "t": np.array(ts),
        "x": np.array(xs),
        "v": np.array(vs),
        "escaped": escaped,
        "max_abs_z": max_abs_z,
    }


def magnetic_moment(mirror, x, v, mass=DEUTERON_MASS):
    """mu = m v_perp^2 / (2 |B|), using the field at each recorded position."""
    B = mirror.field(x)
    Bmag = np.linalg.norm(B, axis=-1)
    b = B / Bmag[..., None]
    v_par = np.sum(v * b, axis=-1)
    v_perp2 = np.sum(v * v, axis=-1) - v_par**2
    return mass * v_perp2 / (2.0 * Bmag)
