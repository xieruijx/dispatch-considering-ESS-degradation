### Some tools for probability distribution processing
import numpy as np
import gurobipy as gp
from gurobipy import GRB

class DistributionUtils(object):
    """
    DistributionUtils class for processing probability distributions
    """

    @staticmethod
    def pdf_cdf_quantiles(start_value, end_value, dist_quantiles, dist_values, num_points=10000):
        """
        Calculate the probability density function (PDF) and the cumulative distribution function (CDF) from quantiles
        """
        x = np.linspace(start_value, end_value, num_points)
        pdf = np.zeros(num_points)
        cdf = np.zeros(num_points)
        for i in range(len(dist_values) - 1):
            mask = (x > dist_values[i]) & (x <= dist_values[i + 1])
            pdf[mask] = (dist_quantiles[i + 1] - dist_quantiles[i]) / (dist_values[i + 1] - dist_values[i])
            cdf[mask] = dist_quantiles[i] + pdf[mask] * (x[mask] - dist_values[i])
        cdf[x > dist_values[-1]] = 1.0

        return x, pdf, cdf
    
    @staticmethod
    def cdf_points(start_value, end_value, points, num_points=10000):
        """
        Calculate the cumulative distribution function (CDF) from discrete points
        """
        
        points = np.sort(points)
        x = np.linspace(start_value, end_value, num_points)
        cdf = np.zeros_like(x)
        for i in range(len(points) - 1):
            mask = (x > points[i]) & (x <= points[i + 1])
            cdf[mask] = (i + 1) / len(points)
        cdf[x > points[-1]] = 1.0
        
        return x, cdf
    
    @staticmethod
    def wasserstein_distance(cdf1, cdf2, x):
        """
        Calculate the Wasserstein distance between two CDFs
        """
        distance = np.trapezoid(np.abs(cdf1 - cdf2), x)
        return distance
    
    @staticmethod
    def cal_worst(dist_quantiles, dist_values, distance):
        """
        Calculate the worst-case distribution
        """
        q = dist_quantiles # 0, 1, 2, ..., K
        r = dist_values # 0, 1, 2, ..., K
        epsilon = distance
        K = len(q) - 1

        model = gp.Model("worst")

        nu = model.addMVar((K,), lb=0, vtype=GRB.CONTINUOUS) # 1, 2, ..., K
        qp = model.addMVar((K + 1,), lb=0, vtype=GRB.CONTINUOUS) # 0, 1, 2, ..., K
        delta = model.addMVar((K + 1,), lb=-float('inf'), vtype=GRB.CONTINUOUS) # 0, 1, 2, ..., K
        zeta = model.addMVar((K + 1,), lb=0, vtype=GRB.CONTINUOUS) # 0, 1, 2, ..., K
        z = model.addMVar((K + 1,), vtype=GRB.BINARY) # 0, 1, 2, ..., K
        iota = model.addMVar((K + 1,), lb=0, vtype=GRB.CONTINUOUS) # 0, 1, 2, ..., K

        model.addConstr(nu.sum() == 1)
        model.addConstrs((qp[k] == nu[:k].sum() for k in range(K + 1)))
        model.addConstr(delta == q - qp)
        model.addConstr(zeta >= delta)
        model.addConstr(zeta >= - delta)
        model.addConstr(zeta <= delta + 2*(1 - z))
        model.addConstr(zeta <= - delta + 2*z)
        model.addConstrs((0.5 * (delta[k - 1] + delta[k]) * (r[k] - r[k - 1]) <= iota[k] for k in range(1, K + 1)))
        model.addConstrs((0.5 * (- delta[k - 1] - delta[k]) * (r[k] - r[k - 1]) <= iota[k] for k in range(1, K + 1)))
        model.addConstrs((delta[k - 1] * delta[k - 1] + delta[k] * delta[k] <= 2 * iota[k] * (zeta[k - 1] + zeta[k]) / (r[k] - r[k - 1]) for k in range(1, K + 1)))
        model.addConstr(iota.sum() <= epsilon)

        model.setObjective(0.5 * gp.quicksum(((r[k+1] + r[k]) * nu[k] for k in range(K))), GRB.MAXIMIZE)

        model.setParam('OutputFlag', 0)
        model.optimize()

        exp_ref = 0.5 * np.sum(list((r[k+1] + r[k]) * (q[k + 1] - q[k]) for k in range(K)))
        exp_worst = model.ObjVal

        return qp.X, exp_ref, exp_worst
    
class Gen_Quantile(object):
    """
    Generate random numbers according to distribution
    """
    def __init__(self, file_quantile='data/processed/new_predicted_distribution.csv', file_probability='data/processed/worst_rates.csv', b_robust=False):
        """
        Initiation
        Read data
        """
        data_quantile = np.loadtxt(file_quantile, delimiter=',')
        self.dist_begin = data_quantile[:, 0]
        self.dist_end = data_quantile[:, 1]
        self.quantile = data_quantile[:, 2:]
        self.probability = np.loadtxt(file_probability, delimiter=',')
        self.rng = np.random.default_rng()
        self.b_robust = b_robust

    def gen(self, x):
        """
        Generate random numbers
        Every element of X is a sample
        """
        x = np.asarray(x, dtype=float).reshape(-1)
        x = np.clip(x, np.min(self.dist_begin), np.max(self.dist_end))

        soh = np.searchsorted(self.dist_begin, x, side="right") - 1
        soh = np.clip(soh, 0, self.probability.shape[0] - 1)

        if self.b_robust:
            y = self.quantile[soh, -2]
        else:
            r = self.rng.random(size=x.size)
            prob_rows = self.probability[soh, :]
            rate = np.sum(prob_rows <= r[:, None], axis=1) - 1
            rate = np.clip(rate, 0, prob_rows.shape[1] - 2)

            q0 = self.quantile[soh, rate]
            q1 = self.quantile[soh, rate + 1]
            p0 = prob_rows[np.arange(x.size), rate]
            p1 = prob_rows[np.arange(x.size), rate + 1]
            denom = np.maximum(p1 - p0, 1e-12)
            y = q0 + (q1 - q0) * (r - p0) / denom

        return y
