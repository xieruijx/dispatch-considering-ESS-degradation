import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from utils.distribution import DistributionUtils

num_points = 100
start_value = 0.0
end_value = 0.0004
dist_quantiles = np.array([0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 1])
predicted_distribution = np.loadtxt('data/processed/new_predicted_distribution.csv', delimiter=',')
dist_begin = predicted_distribution[:, 0]
dist_end = predicted_distribution[:, 1]
dist_rates = predicted_distribution[:, 2:]
num_dist = len(dist_begin)

for i in range(1, num_dist):
    cdf1 = DistributionUtils.pdf_cdf_quantiles(start_value, end_value, dist_quantiles, dist_rates[i - 1, :], num_points=num_points)[2]
    cdf2 = DistributionUtils.pdf_cdf_quantiles(start_value, end_value, dist_quantiles, dist_rates[i, :], num_points=num_points)[2]
    distance = DistributionUtils.wasserstein_distance(cdf1, cdf2, np.linspace(start_value, end_value, num_points))
    print(f'Wasserstein distance between distribution {i-1} and {i}: {distance}')

random_state = 42

df = pd.read_csv('data/processed/degradation.csv')
X = df[['Initial SOH']].to_numpy()
y = np.array(df['Rate']) # SOH degradation rate

X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.4, random_state=random_state)
X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.5, random_state=random_state)

X_val = X_val.reshape(-1)
X_val[X_val < 0.8] = 0.8
X_val[X_val > 1.0] = 1.0
index_X_val = np.zeros(len(X_val), dtype=int)
for i in range(len(X_val)):
    index_X_val[i] = np.where((dist_begin <= X_val[i]) & (dist_end >= X_val[i]))[0][0]

Set_distance = np.zeros(num_dist)
for i in range(num_dist):
    pred_cdf = DistributionUtils.pdf_cdf_quantiles(start_value, end_value, dist_quantiles, dist_rates[i, :], num_points=num_points)[2]
    data_cdf = DistributionUtils.cdf_points(start_value, end_value, y_val[index_X_val == i], num_points=num_points)[1]
    Set_distance[i] = DistributionUtils.wasserstein_distance(pred_cdf, data_cdf, np.linspace(start_value, end_value, num_points))
np.savetxt('data/processed/Wasserstein_distance.csv', Set_distance, delimiter=',')
