import json

import matplotlib.pyplot as plt
import numpy as np

data = json.load(open("benchmarks/summary.json"))
fig, axes = plt.subplots(1, 3, figsize=(11, 4))
for name, ax in zip(["linear", "xor", "iris"], axes):
    hist = np.asarray(data[name]["history"])
    ax.semilogy(hist[:, 0], label="Training", color="#224788")
    ax.semilogy(hist[:, 1], label="Validation", color="#cc603c")
    ax.set_title(name.upper())
    ax.set_xlabel("Epoch index")
    ax.legend()
fig.tight_layout()
fig.savefig("docs/curves.png")
