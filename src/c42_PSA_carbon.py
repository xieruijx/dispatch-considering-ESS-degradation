## Optimize the adjustable parameters
import numpy as np

from utils.dispatch import Dispatch
from utils.case import Case
from utils.bo import BayesianOptimization

np.random.seed(42)

param_fixed, param_predicted, param_test = Case.Num_T_24()
param_fixed['mpc']['co2_price'] = param_fixed['mpc']['co2_price'] * 1.5
MAX_TIME_SECONDS = 50000 # [Iter 120/120] eval=95.95s iter=96.97s elapsed=11515.75s eta=0.00s # [Iter 200/200] eval=105.87s iter=107.45s elapsed=8559.03s eta=0.00s

def life_cycle_cost(x):
    param_adjustable = {}
    # param_adjustable['lambda'] = x[0]
    # param_adjustable['pi'] = x[1] - x[0]
    param_adjustable['lambda'] = x[0]
    param_adjustable['pi'] = x[1] - x[0]

    dispatch = Dispatch(param_fixed, param_adjustable, param_predicted)
    _, total_cost = dispatch.simulate()
    return total_cost

bo = BayesianOptimization(
    objective_func=life_cycle_cost, 
    n_dimensions=2,
    bounds=[(-0.3, 0.0), (0, 0.3)],
    # bounds=[(-0.1, 0.1), (-0.1, 0.1)],
    # bounds=[(-0.05, 0.05), (-0.05, 0.05)],
    n_init=10,
    max_iter=500,
    max_time_seconds=MAX_TIME_SECONDS,
    xi=0.01,
    history_directory="data/result/PSA_radius_history_c1.5.csv",
    resume_from_history=True,
)

res = bo.optimize()
print(res.best_x, res.best_y)
