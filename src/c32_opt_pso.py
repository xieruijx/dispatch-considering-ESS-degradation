## Optimize the adjustable parameters with PSO
import numpy as np

from utils.dispatch import Dispatch
from utils.case import Case
from utils.pso import PSO

np.random.seed(42)

param_fixed, param_predicted, param_test = Case.Num_T_24()
MAX_TIME_SECONDS = 50000


def life_cycle_cost(x):
    param_adjustable = {}
    param_adjustable['lambda'] = x[0]
    param_adjustable['pi'] = x[1] - x[0]

    dispatch = Dispatch(param_fixed, param_adjustable, param_predicted)
    _, total_cost = dispatch.simulate()
    return total_cost


pso = PSO(
    objective_func=life_cycle_cost,
    n_particles=10,
    n_dimensions=2,
    bounds=[(-0.3, 0.0), (0, 0.3)],
    # bounds=[(-0.1, 0.0), (0, 0.1)],
    # bounds=[(-0.1, 0.1), (-0.1, 0.1)],
    w=0.8,
    c1=0.5,
    c2=0.3,
    max_iter=500,
    max_time_seconds=MAX_TIME_SECONDS,
    history_directory='data/result/improved_pso_history.csv',
)

best_position, best_score = pso.optimize()
print(best_position, best_score)
