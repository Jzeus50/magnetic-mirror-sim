"""Run the whole magnetic mirror study and save the figures to figures/.

    python3 run_all.py            # everything (about a minute)
    python3 run_all.py --quick    # skip the slowest mirror ratio
"""

import argparse
import os

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from mirror_sim import MagneticMirror, init_particles, run, magnetic_moment, gyro_period
from mirror_sim import E_CHARGE, DEUTERON_MASS
from mirror_sim.losscone import (theory_loss_cone_deg, theory_turning_point,
                                 simulate_pitch_sweep, simulated_loss_cone_deg)

# ---- Set-up ---------------------------------------------------------------
COIL_RADIUS = 0.25      # m
HALF_LENGTH = 0.50      # m, coils sit at z = -0.5 and z = +0.5
B_CENTER = 1.0          # T, field at the middle of the mirror
ENERGY_EV = 10e3        # 10 keV deuterons
Q_OVER_M = E_CHARGE / DEUTERON_MASS

TRAPPED_PITCH = 35.0    # degrees, outside the loss cone
ESCAPING_PITCH = 15.0   # degrees, inside the loss cone

# Colours: one per role, used the same way in every figure.
TRAPPED_C = "#257de0"
ESCAPE_C = "#f47230"
THEORY_C = "#191919"
FIELD_C = "#b5b5b5"
TEXT_2 = "#666666"

plt.rcParams.update({
    "figure.dpi": 130,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.edgecolor": "#999999",
    "axes.labelcolor": "#191919",
    "xtick.color": TEXT_2,
    "ytick.color": TEXT_2,
    "axes.grid": True,
    "grid.color": "#ececec",
    "grid.linewidth": 0.8,
    "lines.linewidth": 2.0,
    "font.size": 10,
    "legend.frameon": False,
})

FIG_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures")


def save(fig, name):
    os.makedirs(FIG_DIR, exist_ok=True)
    path = os.path.join(FIG_DIR, name)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print("  saved figures/" + name)


def fig_field(mirror):
    """Field lines in the x-z plane, and the field strength along the axis."""
    R = mirror.mirror_ratio()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2),
                                   gridspec_kw={"width_ratios": [1.4, 1]})

    z = np.linspace(-0.9, 0.9, 361)
    x = np.linspace(-0.35, 0.35, 141)
    Z, X = np.meshgrid(z, x)
    psi = mirror.flux_function(np.abs(X), Z)
    levels = np.linspace(0.0, mirror.flux_function(0.2, 0.0), 12)[1:]
    ax1.contour(Z, X, psi, levels=levels, colors=FIELD_C, linewidths=1.0)
    ax1.axhline(0.0, color=FIELD_C, lw=1.0)
    for zc in (-HALF_LENGTH, HALF_LENGTH):
        ax1.plot([zc, zc], [-COIL_RADIUS, COIL_RADIUS], "o", color="#191919", ms=8)
    ax1.text(HALF_LENGTH, COIL_RADIUS + 0.04, "coil", ha="center", color=TEXT_2)
    ax1.set_xlabel("z  (m)")
    ax1.set_ylabel("x  (m)")
    ax1.set_title("Field lines: wide in the middle, pinched at the coils", loc="left")
    ax1.set_aspect("equal")
    ax1.grid(False)

    zz = np.linspace(-0.9, 0.9, 1001)
    B = mirror.on_axis_bz(zz)
    ax2.plot(zz, B, color=THEORY_C)
    ax2.set_xlabel("z  (m)")
    ax2.set_ylabel("|B| on the axis  (T)")
    ax2.set_ylim(bottom=0)
    zp = mirror.peak_position()
    ax2.annotate(f"B_max = {mirror.on_axis_bz(zp):.2f} T", (zp, mirror.on_axis_bz(zp)),
                 xytext=(8, -4), textcoords="offset points", color=TEXT_2)
    ax2.annotate(f"B_min = {B_CENTER:.2f} T", (0, B_CENTER), xytext=(0, -16),
                 textcoords="offset points", ha="center", color=TEXT_2)
    ax2.set_title(f"Mirror ratio R = B_max / B_min = {R:.2f}", loc="left")
    save(fig, "fig1_field.png")


def simulate_two_orbits(mirror, t_max=9e-6):
    """One trapped and one escaping particle, guiding centres 6 cm off the axis."""
    B_max = mirror.on_axis_bz(mirror.peak_position())
    dt = gyro_period(B_max, Q_OVER_M) / 60
    n_steps = int(t_max / dt)
    pos, vel = init_particles(mirror, ENERGY_EV, [TRAPPED_PITCH, ESCAPING_PITCH],
                              gc_offset=0.06)
    out = run(mirror, pos, vel, Q_OVER_M, dt, n_steps, record_every=2,
              z_wall=1.1 * HALF_LENGTH)
    return out


def fig_orbits(mirror, out):
    t_us = out["t"] * 1e6
    x = out["x"]
    escape_visible = np.abs(x[:, 1, 2]) < 1.0      # stop drawing once it is well gone

    fig = plt.figure(figsize=(12, 5.2))
    ax = fig.add_subplot(1, 2, 1, projection="3d")
    phi = np.linspace(0, 2 * np.pi, 200)
    for zc in (-HALF_LENGTH, HALF_LENGTH):
        ax.plot(COIL_RADIUS * np.cos(phi), COIL_RADIUS * np.sin(phi), zc + 0 * phi,
                color="#191919", lw=2.5)
    ax.plot(x[:, 0, 0], x[:, 0, 1], x[:, 0, 2], color=TRAPPED_C, lw=0.7,
            label=f"trapped ({TRAPPED_PITCH:.0f} deg pitch)")
    ax.plot(x[escape_visible, 1, 0], x[escape_visible, 1, 1], x[escape_visible, 1, 2],
            color=ESCAPE_C, lw=0.7, label=f"escaping ({ESCAPING_PITCH:.0f} deg pitch)")
    ax.set_xlim(-0.3, 0.3)
    ax.set_ylim(-0.3, 0.3)
    ax.set_zlim(-1.0, 1.0)
    ax.set_xticks([-0.25, 0, 0.25])
    ax.set_yticks([-0.25, 0, 0.25])
    ax.set_zticks([-1, -0.5, 0, 0.5, 1])
    ax.set_box_aspect((1, 1, 2.0))
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.set_zlabel("z (m)")
    ax.view_init(elev=18, azim=-60)
    ax.legend(loc="upper left", fontsize=9)
    ax.set_title("Deuteron orbits, 10 keV", loc="left")

    ax2 = fig.add_subplot(1, 2, 2)
    ax2.plot(t_us, x[:, 0, 2], color=TRAPPED_C, lw=1.2, label="trapped")
    ax2.plot(t_us[escape_visible], x[escape_visible, 1, 2], color=ESCAPE_C, lw=1.2,
             label="escaping")
    for zc in (-HALF_LENGTH, HALF_LENGTH):
        ax2.axhline(zc, color="#999999", lw=1, ls="--")
    ax2.text(t_us[-1], HALF_LENGTH + 0.03, "coil", ha="right", color=TEXT_2)
    ax2.set_xlabel("time  (microseconds)")
    ax2.set_ylabel("z  (m)")
    ax2.set_ylim(-1.0, 1.0)
    ax2.legend(loc="lower right")
    ax2.set_title("The trapped particle bounces; the other leaves", loc="left")
    save(fig, "fig2_orbits.png")


def fig_conservation(mirror, out):
    t_us = out["t"] * 1e6
    v = out["v"][:, 0]
    energy = 0.5 * DEUTERON_MASS * np.sum(v * v, axis=-1)
    mu = magnetic_moment(mirror, out["x"][:, 0], v)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 3.6))
    ax1.plot(t_us, (energy - energy[0]) / energy[0], color=TRAPPED_C, lw=1.0)
    ax1.set_xlabel("time  (microseconds)")
    ax1.set_ylabel("relative change in kinetic energy")
    ax1.set_title("Energy: exact to round-off", loc="left")
    ax1.ticklabel_format(axis="y", style="sci", scilimits=(0, 0))

    ax2.plot(t_us, mu / mu[0], color=TRAPPED_C, lw=0.8)
    ax2.set_xlabel("time  (microseconds)")
    ax2.set_ylabel("magnetic moment  mu / mu(0)")
    ax2.set_title("Magnetic moment: wiggles within each gyration, no drift", loc="left")
    save(fig, "fig3_conservation.png")
    return np.max(np.abs(energy - energy[0]) / energy[0]), mu.min() / mu[0], mu.max() / mu[0]


def fig_loss_cone(mirror, quick=False):
    R = mirror.mirror_ratio()
    theta_c = theory_loss_cone_deg(R)

    # (a) every pitch angle: where does the particle turn around?
    pitches = np.arange(1.0, 90.0, 2.0)
    escaped, max_z = simulate_pitch_sweep(mirror, ENERGY_EV, pitches)
    fine = np.linspace(theta_c + 1e-3, 89.9, 400)
    zt_theory = theory_turning_point(mirror, fine)
    zp = mirror.peak_position()

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))
    ax1.axvspan(0, theta_c, color="#fde3d6", lw=0)
    ax1.text(theta_c / 2, 1.07, "loss cone", ha="center", color=TEXT_2)
    ax1.plot(fine, zt_theory / zp, color=THEORY_C, lw=2, label="theory (mu conserved)")
    ax1.plot(pitches[~escaped], max_z[~escaped] / zp, "o", ms=5, color=TRAPPED_C,
             markeredgecolor="white", markeredgewidth=0.8, label="simulated: trapped")
    ax1.plot(pitches[escaped], np.full(escaped.sum(), 1.0), "o", ms=5, color=ESCAPE_C,
             markeredgecolor="white", markeredgewidth=0.8, label="simulated: escaped")
    ax1.set_xlim(0, 90)
    ax1.set_ylim(0, 1.15)
    ax1.set_xlabel("pitch angle at the centre  (degrees)")
    ax1.set_ylabel("turning point  |z| / z of peak field")
    ax1.set_title(f"Where each particle turns around (R = {R:.2f})", loc="left")
    ax1.legend(loc="center right")

    # (b) the loss-cone angle for several mirror ratios
    half_lengths = [0.3, 0.4, 0.5, 0.6] + ([] if quick else [0.8])
    rows = []
    for L in half_lengths:
        m = MagneticMirror.with_center_field(COIL_RADIUS, L, B_CENTER)
        Rm = m.mirror_ratio()
        sim, err = simulated_loss_cone_deg(m, ENERGY_EV)
        rows.append((L, Rm, theory_loss_cone_deg(Rm), sim, err))
        print(f"    coils at +/-{L:.1f} m: R = {Rm:6.2f}, theory {rows[-1][2]:6.2f} deg, "
              f"simulated {sim:6.2f} +/- {err:.2f} deg")
    rows = np.array(rows)
    R_curve = np.linspace(1.05, rows[:, 1].max() * 1.1, 300)
    ax2.plot(R_curve, theory_loss_cone_deg(R_curve), color=THEORY_C,
             label="theory: sin^2(theta_c) = 1/R")
    ax2.plot(rows[:, 1], rows[:, 3], "o", ms=8, color=TRAPPED_C,
             markeredgecolor="white", markeredgewidth=1.0, label="simulated boundary")
    ax2.set_xscale("log")
    ax2.set_xticks([1, 2, 3, 5, 10, 20])
    ax2.set_xticklabels(["1", "2", "3", "5", "10", "20"])
    ax2.minorticks_off()
    ax2.set_xlabel("mirror ratio R  (log scale)")
    ax2.set_ylabel("loss-cone angle theta_c  (degrees)")
    ax2.set_ylim(0, 80)
    ax2.set_title("Loss-cone angle versus mirror ratio", loc="left")
    ax2.legend(loc="upper right")
    save(fig, "fig4_loss_cone.png")
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true", help="skip the slowest case")
    args = parser.parse_args()

    mirror = MagneticMirror.with_center_field(COIL_RADIUS, HALF_LENGTH, B_CENTER)
    R = mirror.mirror_ratio()
    speed = np.sqrt(2 * ENERGY_EV * E_CHARGE / DEUTERON_MASS)
    print(f"Mirror: coils of radius {COIL_RADIUS} m at z = +/-{HALF_LENGTH} m, "
          f"{mirror.current / 1e6:.2f} MA-turns each")
    print(f"  B_min = {B_CENTER:.2f} T, B_max = {B_CENTER * R:.2f} T, R = {R:.2f}, "
          f"theory loss cone = {theory_loss_cone_deg(R):.2f} deg")
    print(f"  10 keV deuteron: speed {speed:.3g} m/s, "
          f"Larmor radius at the centre {speed / (Q_OVER_M * B_CENTER) * 100:.1f} cm")

    print("Figure 1: field")
    fig_field(mirror)
    print("Figure 2: orbits")
    out = simulate_two_orbits(mirror)
    print(f"  trapped particle escaped? {out['escaped'][0]}; "
          f"escaping particle escaped? {out['escaped'][1]}")
    fig_orbits(mirror, out)
    print("Figure 3: conservation")
    dE, mu_lo, mu_hi = fig_conservation(mirror, out)
    print(f"  largest relative energy change {dE:.1e}; "
          f"mu stays between {mu_lo:.3f} and {mu_hi:.3f} of its start value")
    print("Figure 4: loss cone")
    fig_loss_cone(mirror, quick=args.quick)


if __name__ == "__main__":
    main()
