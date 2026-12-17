import numpy as np                 # NumPy: math on whole lists of numbers

R = 4                              # end field is 4x the middle field
angles = np.array([10, 20, 40, 60, 80])   # an "array" of angles in degrees

sin_sq = np.sin(np.radians(angles))**2    # runs on all five at once
trapped = sin_sq > 1/R                    # True or False for each

for angle, result in zip(angles, trapped):
    print(angle, "trapped" if result else "escapes")