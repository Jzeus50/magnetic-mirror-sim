"""A small magnetic mirror simulation: coil fields plus a Boris particle pusher."""

from .field import MagneticMirror, CurrentLoop, ellipke
from .pusher import (init_particles, run, magnetic_moment, gyro_period,
                     E_CHARGE, DEUTERON_MASS)
