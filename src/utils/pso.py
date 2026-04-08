import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import time

class PSO:
    """
    PSO class for particle swarm optimizer
    """
    def __init__(self, objective_func, n_particles, n_dimensions, bounds, w=0.8, c1=0.5, c2=0.3, max_iter=100, history_directory='data/result/pso_history.csv', max_time_seconds=None):
        """
        Intiation
        bounds: [(min, max), ...]
        """
        self.objective_func = objective_func
        self.n_particles = n_particles
        self.n_dimensions = n_dimensions
        self.bounds = np.array(bounds)
        self.w = w
        self.c1 = c1
        self.c2 = c2
        self.max_iter = max_iter
        self.max_time_seconds = float(max_time_seconds) if max_time_seconds is not None else None
        self._run_start = time.perf_counter()
        
        self.positions = np.random.uniform(low=self.bounds[:, 0], 
                                          high=self.bounds[:, 1], 
                                          size=(n_particles, n_dimensions))
        self.velocities = np.random.uniform(low=-np.abs(self.bounds[:, 1]-self.bounds[:, 0]), 
                                           high=np.abs(self.bounds[:, 1]-self.bounds[:, 0]), 
                                           size=(n_particles, n_dimensions))
        
        self.pbest_positions = self.positions.copy()
        self.pbest_scores = np.array([objective_func(p) for p in self.positions])
        self.gbest_position = self.pbest_positions[np.argmin(self.pbest_scores)]
        self.gbest_score = np.min(self.pbest_scores)
        
        self.history_directory = history_directory
        self.history = pd.DataFrame(self.positions, columns=[f"col_{i}" for i in range(n_dimensions)])
        self.history['obj'] = self.pbest_scores
        self.history.to_csv(self.history_directory, index=False)

    def _time_limit_reached(self):
        if self.max_time_seconds is None:
            return False
        return (time.perf_counter() - self._run_start) >= self.max_time_seconds
    
    def optimize(self):
        """
        PSO optimization
        """
        if self.pbest_scores.size == 0:
            raise RuntimeError("PSO has no initial samples to optimize from.")

        for iter in range(self.max_iter):
            if self._time_limit_reached():
                print(f"PSO time limit reached ({self.max_time_seconds:.2f}s). Early stop.")
                break
            print(f"PSO iteration: {iter}")
            r1 = np.random.rand(self.n_particles, self.n_dimensions)
            r2 = np.random.rand(self.n_particles, self.n_dimensions)
            
            self.velocities = (self.w * self.velocities + 
                              self.c1 * r1 * (self.pbest_positions - self.positions) + 
                              self.c2 * r2 * (self.gbest_position - self.positions))
            
            self.positions += self.velocities            
            
            current_scores = np.array([self.objective_func(p) for p in self.positions])
            
            improved_indices = current_scores < self.pbest_scores
            self.pbest_positions[improved_indices] = np.copy(self.positions[improved_indices])
            self.pbest_scores[improved_indices] = np.copy(current_scores[improved_indices])
            
            if np.min(current_scores) < self.gbest_score:
                self.gbest_position = np.copy(self.positions[np.argmin(current_scores)])
                self.gbest_score = np.min(current_scores)

            print(f"Current optimal solution: {self.gbest_position}")
            print(f"Current optimal value: {self.gbest_score}")
            
            self.history = pd.concat([self.history, pd.DataFrame(np.hstack([self.positions, current_scores.reshape(-1, 1)]), columns=self.history.columns)], ignore_index=True)
            self.history.to_csv(self.history_directory, index=False)
        
        return self.gbest_position, self.gbest_score
