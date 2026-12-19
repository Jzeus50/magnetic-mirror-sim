"""Loss-cone theory and the simulated test of it.

Theory: a particle's magnetic moment mu = m v_perp^2 / (2B) stays (nearly)
constant, and so does its energy. As it moves into stronger field, v_perp must
grow and v_parallel must shrink. It turns around where v_parallel reaches zero,
which is where B = B_min / sin^2(theta), with theta its pitch angle at the
centre. If that field is larger than B_max, the particle never turns around and
escapes. So particles with sin^2(theta) < 1/R are lost, where R = B_max / B_min.
"""

import numpy as np

from .pusher import init_particles, run, gyro_period, E_CHARGE, DEUTERON_MASS


def theory_loss_cone_deg(R):
    """Loss-cone half angle theta_c, from sin^2(theta_c) = 1 / R."""
    return np.degrees(np.arcsin(1.0 / np.sqrt(R)))


def theory_turning_point(mirror, pitch_deg):
    """Predicted |z| where a particle starting at the centre turns around.

    Returns NaN for particles inside the loss cone (they never turn around).
    """
    z, B = mirror.axis_profile()
    i_peak = np.argmax(B)
    z, B = z[: i_peak + 1], B[: i_peak + 1]        # B rises monotonically here
    B_turn = B[0] / np.sin(np.radians(np.asarray(pitch_deg, dtype=float))) ** 2
    zt = np.interp(B_turn, B, z)
    return np.where(B_turn <= B[-1], zt, np.nan)


def simulate_pitch_sweep(mirror, energy_eV, pitch_deg, mass=DEUTERON_MASS,
                         charge=E_CHARGE, steps_per_gyro=40, n_transits=12):
    """Launch one particle per pitch angle from the centre and see which escape.

    The time step resolves the fastest gyration (at B_max). The run lasts long
    enough for the slowest particle to reach a mirror several times over.
    """
    q_over_m = charge / mass
    z_peak = mirror.peak_position()
    B_max = mirror.on_axis_bz(z_peak)
    dt = gyro_period(B_max, q_over_m) / steps_per_gyro
    speed = np.sqrt(2.0 * energy_eV * E_CHARGE / mass)
    t_max = n_transits * mirror.half_length / speed
    n_steps = int(np.ceil(t_max / dt))

    pos, vel = init_particles(mirror, energy_eV, pitch_deg, mass=mass, charge=charge)
    out = run(mirror, pos, vel, q_over_m, dt, n_steps,
              record_every=n_steps, z_wall=1.1 * mirror.half_length)
    return out["escaped"], out["max_abs_z"]


def simulated_loss_cone_deg(mirror, energy_eV, coarse_step=1.0, fine_step=0.05, **kw):
    """Find the pitch angle that separates escaping from trapped particles.

    A coarse sweep brackets the boundary, then a fine sweep pins it down.
    Returns (theta_c estimate, uncertainty), both in degrees.
    """
    coarse = np.arange(coarse_step, 90.0, coarse_step)
    escaped, _ = simulate_pitch_sweep(mirror, energy_eV, coarse, **kw)
    lo = coarse[escaped].max() if escaped.any() else 0.0
    hi = coarse[~escaped].min() if (~escaped).any() else 90.0
    if hi < lo:
        # Escaping and trapped particles are mixed together: there is no sharp
        # loss cone. This happens when the Larmor radius gets comparable to the
        # size of the device and mu is no longer conserved.
        return np.nan, np.nan

    fine = np.arange(lo, hi + fine_step / 2, fine_step)
    escaped, _ = simulate_pitch_sweep(mirror, energy_eV, fine, **kw)
    lo = fine[escaped].max() if escaped.any() else lo
    trapped_above = fine[(~escaped) & (fine > lo)]
    hi = trapped_above.min() if trapped_above.size else hi
    return 0.5 * (lo + hi), 0.5 * (hi - lo)
