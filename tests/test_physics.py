"""Physics checks. Run with:  python3 tests/test_physics.py   (or: pytest)"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from mirror_sim import (MagneticMirror, CurrentLoop, ellipke, init_particles, run,
                        gyro_period, E_CHARGE, DEUTERON_MASS)
from mirror_sim.losscone import theory_loss_cone_deg, simulated_loss_cone_deg

Q_OVER_M = E_CHARGE / DEUTERON_MASS


def test_elliptic_integrals_match_tabulated_values():
    K, E = ellipke(np.array([0.0, 0.5, 0.9]))
    assert np.allclose(K, [np.pi / 2, 1.8540746773013719, 2.5780921133481733], rtol=1e-12)
    assert np.allclose(E, [np.pi / 2, 1.3506438810476755, 1.1047747327040733], rtol=1e-12)


def test_loop_field_matches_on_axis_formula():
    loop = CurrentLoop(radius=0.3, z0=0.1, current=1e5)
    z = np.linspace(-1, 1, 21)
    Br, Bz = loop.field_rz(np.zeros_like(z), z)
    assert np.allclose(Br, 0.0)
    assert np.allclose(Bz, loop.on_axis_bz(z), rtol=1e-12)


def test_field_has_no_divergence_and_no_curl():
    """In empty space a magnetic field satisfies div B = 0 and curl B = 0."""
    m = MagneticMirror.with_center_field(0.25, 0.5, 1.0)
    h = 1e-5
    for r, z in [(0.05, 0.0), (0.1, 0.3), (0.15, -0.45), (0.02, 0.6)]:
        Br_p, _ = m.field_rz(r + h, z)
        Br_m, _ = m.field_rz(r - h, z)
        _, Bz_p = m.field_rz(r, z + h)
        _, Bz_m = m.field_rz(r, z - h)
        Br, Bz = m.field_rz(r, z)
        div = ((r + h) * Br_p - (r - h) * Br_m) / (2 * h * r) + (Bz_p - Bz_m) / (2 * h)
        dBr_dz = (m.field_rz(r, z + h)[0] - m.field_rz(r, z - h)[0]) / (2 * h)
        dBz_dr = (m.field_rz(r + h, z)[1] - m.field_rz(r - h, z)[1]) / (2 * h)
        scale = np.hypot(Br, Bz) / 0.25
        assert abs(div) < 1e-5 * scale
        assert abs(dBr_dz - dBz_dr) < 1e-5 * scale


def test_boris_conserves_energy():
    m = MagneticMirror.with_center_field(0.25, 0.5, 1.0)
    pos, vel = init_particles(m, 10e3, [40.0, 60.0, 80.0])
    dt = gyro_period(6.0, Q_OVER_M) / 40
    out = run(m, pos, vel, Q_OVER_M, dt, 3000, record_every=100)
    speed2 = np.sum(out["v"] ** 2, axis=-1)
    assert np.max(np.abs(speed2 / speed2[0] - 1)) < 1e-12


def test_particle_gyrates_at_the_larmor_radius():
    """A 90 degree particle at the centre circles the axis at r = m v / (q B).

    The field at r = 2 cm is about 0.3% weaker than on the axis, so the match is
    checked to 1%.
    """
    m = MagneticMirror.with_center_field(0.25, 0.5, 1.0)
    pos, vel = init_particles(m, 10e3, [90.0])
    dt = gyro_period(1.0, Q_OVER_M) / 200
    out = run(m, pos, vel, Q_OVER_M, dt, 200, record_every=1)
    r = np.hypot(out["x"][:, 0, 0], out["x"][:, 0, 1])
    larmor = np.sqrt(2 * 10e3 * E_CHARGE / DEUTERON_MASS) / Q_OVER_M
    assert np.allclose(r, larmor, rtol=1e-2)


def test_loss_cone_matches_theory():
    m = MagneticMirror.with_center_field(0.25, 0.4, 1.0)
    sim, err = simulated_loss_cone_deg(m, 10e3)
    assert abs(sim - theory_loss_cone_deg(m.mirror_ratio())) < 0.2


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for t in tests:
        t()
        print("passed", t.__name__)
    print(f"all {len(tests)} tests passed")
