# magnetic-mirror-sim

A small Python simulation of charged particles in a magnetic mirror, the simplest magnetic bottle for a plasma. It builds the field of two current loops from the exact formula, follows deuterons through it with the Boris integrator, and checks the results against the textbook theory of the loss cone.

![Loss cone check](figures/fig4_loss_cone.png)

## The physics in brief

**A magnetic mirror** is made by two coaxial coils with a gap between them. The field is weakest in the middle and strongest at the coils, so the field lines bulge out in the centre and squeeze together at each end. Mirror machines such as the WHAM experiment at UW–Madison use this shape to hold a hot plasma.

**Why particles bounce.** A charged particle spirals around a field line. When the field changes slowly compared with one turn of that spiral, the quantity

    mu = m v_perp^2 / (2B)

(the magnetic moment) stays nearly constant. Energy is also conserved, since a magnetic field does no work. So as the particle moves into stronger field, its sideways speed v_perp has to grow and its speed along the field line has to shrink. If the forward speed reaches zero before the particle gets to the strongest point, it turns around and heads back. That is the mirror.

**Why some particles escape.** Call the angle between the particle's velocity and the field its pitch angle theta, measured at the centre. Using the two conservation laws, a particle turns around where B = B_min / sin^2(theta). If that is more than the peak field B_max, it never turns around. With the mirror ratio R = B_max / B_min, every particle with

    sin^2(theta) < 1 / R

escapes. Those velocities fill a cone around the field line called the loss cone. A larger mirror ratio means a narrower loss cone and better confinement.

**The Boris integrator** is the standard way plasma codes move particles. Each time step it rotates the velocity around the local magnetic field by the right angle. Because it only rotates the velocity, the speed and so the energy stay constant to round-off error, even over very long runs.

## What the code does

| File | What it holds |
| --- | --- |
| `mirror_sim/field.py` | Exact field of a current loop (complete elliptic integrals, computed with the arithmetic-geometric mean), and a two-coil mirror |
| `mirror_sim/pusher.py` | The Boris pusher, particle start-up and the magnetic moment |
| `mirror_sim/losscone.py` | Loss-cone theory and the pitch-angle sweeps that test it |
| `run_all.py` | Runs everything and saves the four figures |
| `tests/test_physics.py` | Six checks: elliptic integrals, on-axis field, div B = 0 and curl B = 0, energy conservation, Larmor radius, loss cone |

The default set-up is two coils of radius 25 cm at z = ±50 cm, with the current set so the field at the centre is 1 T. That gives B_max = 5.67 T and a mirror ratio of 5.67. Particles are 10 keV deuterons, which spiral with a Larmor radius of about 2 cm at the centre. (The coils carry 2.2 MA-turns each; a real magnet would spread that over many turns of superconductor.)

## Results

**Figure 1: the field.** Field lines pinch together at the coils, and the field on the axis rises from 1 T at the centre to 5.67 T just inside each coil.

![Field](figures/fig1_field.png)

**Figure 2: two orbits.** A particle with a 35° pitch angle (outside the 24.8° loss cone) bounces back and forth between the mirrors, turning around about 31 cm from the centre. A particle with a 15° pitch angle (inside the loss cone) goes straight through the coil and leaves.

![Orbits](figures/fig2_orbits.png)

**Figure 3: conservation.** Over about four bounces the energy changes by less than 2 parts in 10^14, which is round-off error. The magnetic moment wobbles by about ±5% within each gyration, because the field changes a little across the 2 cm orbit, but it returns to the same value every bounce and shows no drift. That is what an adiabatic invariant should do.

![Conservation](figures/fig3_conservation.png)

**Figure 4: the loss cone.** On the left, each dot is one particle launched from the centre at a given pitch angle. Particles inside the predicted loss cone all escape, and every trapped particle turns around exactly where mu conservation says it should. On the right, the coil spacing is changed to give mirror ratios from 2 to 19, and the simulated loss-cone angle is found by sweeping pitch angles in steps of 0.05°:

| Coil positions | Mirror ratio R | Theory theta_c | Simulated theta_c |
| --- | --- | --- | --- |
| ±0.3 m | 2.02 | 44.78° | 44.72° ± 0.02° |
| ±0.4 m | 3.45 | 32.58° | 32.57° ± 0.02° |
| ±0.5 m | 5.67 | 24.83° | 24.83° ± 0.03° |
| ±0.6 m | 8.86 | 19.63° | 19.63° ± 0.03° |
| ±0.8 m | 18.91 | 13.29° | 13.28° ± 0.03° |

Simulation and theory agree to better than 0.1° in every case. The small differences come from the particle's finite orbit size, which the theory ignores.

## Running it on a Mac

You need Python 3, which you can get from python.org or with `brew install python`. In Terminal:

```bash
cd mirror-sim
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

python3 run_all.py              # about 40 seconds; saves figures/*.png
python3 tests/test_physics.py   # runs the six physics checks
open figures/fig4_loss_cone.png
```

`python3 run_all.py --quick` skips the slowest mirror ratio. To try your own set-up, change the constants at the top of `run_all.py` (coil radius, coil spacing, centre field, particle energy, pitch angles).

## Earlier lesson scripts

These short scripts came first and work straight from the loss-cone formula, with no particle tracking:

| File | What it does |
| --- | --- |
| `lesson1.py` | Sorts a few pitch angles into trapped or escaping for R = 4 |
| `lesson2.py` | Plots the forward speed left at the mirror against pitch angle for R = 4 (`loss_cone.png`) |
| `problem7.py` | Plots the loss-cone edge against the mirror ratio (`mirrior_ratio_vs_loss_cone.png`) |

## Limits and ideas for next steps

- **Collisions.** Real plasma particles scatter off each other, which slowly kicks them into the loss cone. Adding random pitch-angle scattering (a Monte Carlo collision step) would show how a mirror loses particles over time.
- **Breaking mu conservation.** At much higher energies the orbit becomes comparable to the size of the device and the sharp loss cone disappears. At 1 MeV in this set-up (orbit radius about 20 cm), escaping and trapped particles get mixed together. Mapping where that happens is a good study of non-adiabatic motion.
- **Electric fields.** Real mirrors build up an electric potential that holds electrons and ions together. The Boris step already has a place for an electric field.
- **Speed.** The pusher handles hundreds of particles at once with numpy. Numba or a compiled language would allow full particle distributions.
