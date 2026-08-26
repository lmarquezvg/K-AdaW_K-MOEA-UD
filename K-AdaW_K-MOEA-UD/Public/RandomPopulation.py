"""
Random population.
"""

import numpy as np

from Public.Population import population

def randomPopulation(N, n, m, lb, ub, evaluate):
    """Generates a random population"""
    decision = lb+(np.random.rand(N, n)*(ub-lb))
    objective = evaluate(decision, m)
    return population(decision, objective)

def latinHypercubeSampling(N, n, m, lb, ub, evaluate):
    """Generates a random population using Latin Hypercube Sampling"""
    decision = np.argsort(np.random.rand(N, n), 0)
    decision = (np.random.rand(N, n)+decision)/N
    decision = np.tile(lb, (N, 1))+decision*np.tile(ub-lb, (N, 1))
    objective = evaluate(decision, m)
    return population(decision, objective)
