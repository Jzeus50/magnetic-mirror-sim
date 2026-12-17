import numpy as np
import matplotlib.pyplot as plt

R = 4
theta = np.linspace(0, 90, 500)          # 500 evenly spaced angles
left_over = 1 - R * np.sin(np.radians(theta))**2
cutoff = np.degrees(np.arcsin(np.sqrt(1 / R)))

plt.plot(theta, left_over)               # x values, then y values
plt.axhline(0, color="gray")             # flat line at zero
plt.axvline(cutoff, color="red", linestyle="--", label=f"cutoff = {cutoff:.1f} deg")

plt.xlabel("Pitch angle (degrees)")
plt.ylabel("Forward speed squared left at the end")
plt.title(f"Loss cone for mirror ratio R = {R}")
plt.legend()
plt.savefig("loss_cone.png")             # save a copy for your README
plt.show()                               # open the plot window