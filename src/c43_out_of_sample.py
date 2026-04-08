import numpy as np

from utils.dispatch import Dispatch
from utils.case import Case

NUM_TEST = 100
set_params = np.array([
    [-0.001, 0.040]
])

param_fixed, param_predicted, param_test = Case.Num_T_24()
param_adjustable = {}

num_params = set_params.shape[0]
for i in range(num_params):
    param_adjustable['lambda'] = set_params[i, 0]
    param_adjustable['pi'] = set_params[i, 1]

    set_total_cost = np.zeros((NUM_TEST,))

    for j in range(NUM_TEST):
        dispatch = Dispatch(param_fixed, param_adjustable, param_predicted, file_probability='data/processed/worst_rates_0.0.csv')
        _, total_cost = dispatch.simulate()
        set_total_cost[j] = total_cost
        np.savetxt('data/result/out_of_sample_' + str(set_params[i, :]) + '.csv', set_total_cost, delimiter=',')
