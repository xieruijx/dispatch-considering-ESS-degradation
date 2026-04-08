import pandas as pd
import matplotlib.pyplot as plt

bo = pd.read_csv("data/result/improved_bo_history.csv")
pso = pd.read_csv("data/result/improved_pso_history.csv")

bo_best = bo["obj"].cummin()
pso_best = pso["obj"].cummin()

max_len = max(len(bo_best), len(pso_best))

bo_best = bo_best.reindex(range(max_len), method=None, fill_value=bo_best.iloc[-1])
pso_best = pso_best.reindex(range(max_len), method=None, fill_value=pso_best.iloc[-1])

plt.rcParams['font.family'] = 'Times New Roman' 
plt.rcParams['pdf.fonttype'] = 42 
plt.rcParams['ps.fonttype'] = 42
fontsize_large = 14
fontsize_small = 12

fig, ax = plt.subplots(figsize=(6, 2.5))
ax.plot(range(1, len(bo_best) + 1), bo_best, linewidth=2.0, color="#1f77b4", label="Bayesian Optimization")
ax.plot(range(1, len(pso_best) + 1), pso_best, linewidth=2.0, color="#2ca02c", label="Particle Swarm Optimization")

ax.set_xlabel("Number of Explored Points", fontsize=fontsize_large)
ax.set_ylabel("Objective Value ($)", fontsize=fontsize_large)
ax.tick_params(axis='both', which='major', labelsize=fontsize_small)
ax.set_xlim(0, 300)
ax.set_ylim(1.70e7, 1.75e7)
ax.legend(loc='upper right', fontsize=fontsize_small)
ax.grid(True, alpha=0.3)
fig.tight_layout()
fig.savefig('figure/convergence.pdf', dpi=600, bbox_inches='tight')
plt.close(fig)