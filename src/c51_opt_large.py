## Optimize the adjustable parameters on the large IEEE 123-node case
import numpy as np

from utils.dispatch import Dispatch
from utils.case import Case
from utils.bo import BayesianOptimization

np.random.seed(42)

param_fixed, param_predicted, param_test = Case.Num_T_24_large()
MAX_TIME_SECONDS = 100000

def life_cycle_cost(x):
    param_adjustable = {}
    param_adjustable['lambda'] = x[0]
    param_adjustable['pi'] = x[1] - x[0]

    dispatch = Dispatch(param_fixed, param_adjustable, param_predicted)
    _, total_cost = dispatch.simulate()
    return total_cost

bo = BayesianOptimization(
    objective_func=life_cycle_cost,
    n_dimensions=2,
    bounds=[(-0.3, 0.0), (0, 0.3)],
    n_init=10,
    max_iter=500,
    max_time_seconds=MAX_TIME_SECONDS,
    xi=0.01,
    history_directory="data/result/improved_bo_history_large.csv",
    resume_from_history=True,
)

res = bo.optimize()
print(res.best_x, res.best_y)
