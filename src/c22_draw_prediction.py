### Draw figures for the trained forecasting model
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

from utils.predict import Predict

num_points = 10000

Set_Initial_SOH = np.linspace(0.8, 1, num_points)

quantiles = [0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95]
quantile_pairs = [(0.05, 0.95), (0.10, 0.90), (0.15, 0.85), 
                  (0.20, 0.80), (0.25, 0.75), (0.30, 0.70),
                  (0.35, 0.65), (0.40, 0.60), (0.45, 0.55)]
Predictor = Predict(quantiles)

plt.rcParams['font.family'] = 'Times New Roman' 
plt.rcParams['pdf.fonttype'] = 42 
plt.rcParams['ps.fonttype'] = 42
fontsize_large = 14
fontsize_small = 12
colors = ["#b8e3fe", "#157FD0"]
cmap = LinearSegmentedColormap.from_list("diverging", colors)
paired_colors = [cmap(i) for i in np.linspace(0, 1, 9)] 

## Draw figure
fig, ax = plt.subplots(figsize=(6, 3.1)) 

pred = Predictor.predict_quantiles(Set_Initial_SOH.reshape(-1, 1))

ax.plot(Set_Initial_SOH, pred[0.50], color="#047AD3", linewidth=1, linestyle='-', label='Median')

for i, (q_low, q_high) in enumerate(quantile_pairs):
    ax.fill_between(Set_Initial_SOH,
                    pred[q_low],
                    pred[q_high],
                    color=paired_colors[i],
                    alpha=1,
                    label=f'{int(q_low*100)}-{int(q_high*100)}%' if i%2==0 else "")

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

plt.savefig('figure/predicted_distribution.pdf', dpi=600, bbox_inches='tight')
plt.close()

endpoint = [0.8, 1.0]
index_endpoint = []
for i in range(1, num_points):
    point_predictions_1 = np.array([pred[q][i - 1] for q in quantiles])
    point_predictions_2 = np.array([pred[q][i] for q in quantiles])
    if not np.array_equal(point_predictions_1, point_predictions_2):
        endpoint.append(Set_Initial_SOH[i])
        index_endpoint.append(i - 1)
index_endpoint.append(num_points - 1)
endpoint = np.sort(np.array(endpoint))

num_dist = len(endpoint) - 1
dist_begin = endpoint[0:-1]
dist_end = endpoint[1:]
dist_quantiles = np.array([0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 1])
dist_rate = np.zeros((num_dist, len(dist_quantiles)))
for i in range(num_dist):
    dist_rate[i, 1:-1] = np.array([pred[q][index_endpoint[i]] for q in quantiles])
    dist_rate[i, -1] = dist_rate[i, -2] + 0.00005

np.savetxt('data/processed/predicted_distribution.csv', 
           np.hstack((dist_begin.reshape(-1, 1), dist_end.reshape(-1, 1), dist_rate)), 
           delimiter=',')

new_dist_begin_index = np.array([0, 7, 17, 23, 30, 39, 48, 56, 60, 63, 65, 69])
new_dist_end_index = np.append(new_dist_begin_index[1:]-1, len(dist_end)-1)
new_dist_begin = dist_begin[new_dist_begin_index]
new_dist_end = dist_end[new_dist_end_index]
num_new_dist = len(new_dist_begin_index)
new_dist_rate = np.zeros((num_new_dist, len(dist_quantiles)))
for i in range(num_new_dist):
    new_dist_rate[i, :] = dist_rate[new_dist_begin_index[i]:new_dist_end_index[i]+1, :].T @ (dist_end[new_dist_begin_index[i]:new_dist_end_index[i]+1] - dist_begin[new_dist_begin_index[i]:new_dist_end_index[i]+1]) / (new_dist_end[i] - new_dist_begin[i])
print(new_dist_rate)

np.savetxt('data/processed/new_predicted_distribution.csv', 
           np.hstack((new_dist_begin.reshape(-1, 1), new_dist_end.reshape(-1, 1), new_dist_rate)), 
           delimiter=',')

## Draw figure
fig, ax = plt.subplots(figsize=(6, 3.1)) 

for x in new_dist_begin[1:]:
    ax.axvline(x=x, color='gray', linestyle='--', alpha=0.7, linewidth=0.8)

x_plot = np.vstack((new_dist_begin, new_dist_end)).ravel('F')
y_plot = np.repeat(new_dist_rate[:, 10], 2)
ax.plot(x_plot, y_plot, color="#047AD3", linewidth=1, linestyle='-')

for i in range(1, 10):
    y_plot1 = np.repeat(new_dist_rate[:, i], 2)
    y_plot2 = np.repeat(new_dist_rate[:, 20-i], 2)
    ax.fill_between(x_plot,
                    y_plot1,
                    y_plot2,
                    color=paired_colors[i-1],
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

# Set_distance = np.loadtxt('data/processed/Wasserstein_distance.csv', delimiter=',')
# ax.scatter((new_dist_begin + new_dist_end)/2, Set_distance, color="red", s=10, label='Wasserstein Distance')

# ax.legend(loc='upper right', fontsize=fontsize_small)

plt.savefig('figure/combined_predicted_distribution.pdf', dpi=600, bbox_inches='tight')
plt.close()