import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

from utils.distribution import DistributionUtils

scale = 1e5

multiples = [0.0, 0.5, 1.5]

for multiple in multiples:
    Set_distance = np.loadtxt('data/processed/Wasserstein_distance.csv', delimiter=',') * scale * multiple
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
    np.savetxt('data/processed/worst_rates_' + str(multiple) + '.csv', worst_rates, delimiter=',')
