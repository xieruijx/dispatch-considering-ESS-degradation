import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

from utils.distribution import DistributionUtils

scale = 1e5

Set_distance = np.loadtxt('data/processed/Wasserstein_distance.csv', delimiter=',') * scale
dist_quantiles = np.array([0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 1])
predicted_distribution = np.loadtxt('data/processed/new_predicted_distribution.csv', delimiter=',')
dist_begin = predicted_distribution[:, 0]
dist_end = predicted_distribution[:, 1]
dist_rates = predicted_distribution[:, 2:] * scale
num_dist = len(dist_begin)

worst_rates = np.zeros_like(dist_rates)
Set_exp_ref = np.zeros_like(dist_begin)
Set_exp_worst = np.zeros_like(dist_begin)
for i in range(num_dist):
    worst_rate, exp_ref, exp_worst = DistributionUtils.cal_worst(dist_quantiles, dist_rates[i, :], Set_distance[i])
    worst_rates[i, :] = worst_rate
    Set_exp_ref[i] = exp_ref
    Set_exp_worst[i] = exp_worst
np.savetxt('data/processed/worst_rates.csv', worst_rates, delimiter=',')

## Draw figure
plt.rcParams['font.family'] = 'Times New Roman' 
plt.rcParams['pdf.fonttype'] = 42 
plt.rcParams['ps.fonttype'] = 42
fontsize_large = 14
fontsize_small = 12

fig, ax = plt.subplots(figsize=(6, 3)) 
ax.plot((dist_begin + dist_end)/2, Set_exp_ref / scale, color="blue", marker='o', markersize=5, 
        linewidth=1, label='Nominal expectation')
ax.plot((dist_begin + dist_end)/2, Set_exp_worst / scale, color="green", marker='s', markersize=5, 
        linewidth=1, label='Worst-case expectation')
ax.plot((dist_begin + dist_end)/2, Set_distance / scale, color="red", marker='^', markersize=5, 
        linewidth=1, label='Wasserstein distance')
for x in dist_begin[1:]:
    ax.axvline(x=x, color='gray', linestyle='--', alpha=0.7, linewidth=0.8)

ax.legend(loc='upper right', fontsize=fontsize_small)
ax.set_xlim(0.8, 1.0)
ax.set_xlabel('Current SOH', fontsize=fontsize_large, labelpad=8)
ax.set_ylabel(f'SOH Degradation Rate (1/EFC)', 
                fontsize=fontsize_large, labelpad=15)

print(Set_distance)
print(Set_exp_worst - Set_exp_ref)

plt.savefig('figure/expectation.pdf', dpi=600, bbox_inches='tight')
plt.close()

colors = ["#b8e3fe", "#157FD0"]
cmap = LinearSegmentedColormap.from_list("diverging", colors)
paired_colors = [cmap(i) for i in np.linspace(0, 1, 9)] 

fig, ax = plt.subplots(figsize=(6, 4)) 

for interval in range(num_dist):
    for i in range(2, 20):
        x_plot = np.vstack((dist_begin[interval], dist_end[interval])).ravel('F')
        y_plot1 = np.repeat(dist_rates[interval, i-1]/scale, 2)
        y_plot2 = np.repeat(dist_rates[interval, i]/scale, 2)
        color1 = 1 - np.abs(1 - 2 * worst_rates[interval, i - 1])
        color2 = 1 - np.abs(1 - 2 * worst_rates[interval, i])
        ax.fill_between(x_plot,
                        y_plot1,
                        y_plot2,
                        color=cmap(np.maximum(color1, color2)),
                        alpha=1)

ax.set_xlabel('Current SOH', fontsize=fontsize_large, labelpad=8)
ax.tick_params(axis='both', which='major', labelsize=fontsize_small)
ax.grid(True, linestyle='--', alpha=0.3)

ax.set_ylabel(f'SOH Degradation Rate (1/EFC)', 
                fontsize=fontsize_large, labelpad=15)

sm = plt.cm.ScalarMappable(cmap=cmap.reversed(), norm=plt.Normalize(vmin=5, vmax=95))
cbar = fig.colorbar(sm, ax=ax)
cbar.set_label('Prediction Interval Width (%)', rotation=270, fontsize=fontsize_large, labelpad=25)
cbar.ax.tick_params(labelsize=fontsize_small)

ax.set_xlim(0.8, 1.0)

plt.savefig('figure/wrost_distribution.pdf', dpi=600, bbox_inches='tight')
plt.close()
