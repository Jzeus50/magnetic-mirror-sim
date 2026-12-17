import numpy as np
import matplotlib.pyplot as plt

R = np.linspace(2, 40, 500)
edge = np.degrees(np.arcsin(np.sqrt(1/R)))

plt.plot(R, edge)
plt.xlabel("Mirror ratio R")
plt.ylabel("Loss cone edge (degrees)")
plt.savefig("mirrior_ratio_vs_loss_cone.png")
plt.show()