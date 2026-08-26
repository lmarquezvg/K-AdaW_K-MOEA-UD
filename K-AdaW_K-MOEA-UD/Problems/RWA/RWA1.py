"""
RWA1 test problem. (Honeycomb heat sink)

S. Zapotecas-Martínez, A. García-Nájera, and A. Menchaca-Méndez, "Engineering 
applications of multi-objective evolutionary algorithms: A test suite of box-
constrained real-world problems", in Engineering Applications of Artificial 
Intelligence, vol. 123, part A, 106192, 2023.
"""

import numpy as np

def parameters(m):
    """Returns number of decision variables, lower bounds, and upper bounds"""
    n = 5
    lb = np.array([20.0, 6.0, 20.0, 0.0, 8000.0])
    ub = np.array([60.0, 15.0, 40.0, 30.0, 25000.0])
    return n, lb, ub

def evaluate(P, m):
    """Evaluates a population for the RWA1 test problem"""
    H, t, Sy, theta, Re = np.split(P, P.shape[1], axis=1)
    
    Nu = 89.027 + 0.300 * H - 0.096 * t - 1.124 * Sy - 0.968 * theta \
			+ 4.148 * 10e-3 * Re + 0.0464 * H * t - 0.0244 * H * Sy \
			+ 0.0159 * H * theta + 4.151 * 10e-5 * H * Re + 0.1111 * t * Sy \
			- 4.121 * 10e-5 * Sy * Re + 4.192 * 10e-5 * theta * Re
    
    f = 0.4753 - 0.0181 * H + 0.0420 * t + 5.481 * 10e-3 * Sy - 0.0191 * theta \
			- 3.416 * 10e-6 * Re - 8.851 * 10e-4 * H * Sy \
			+ 8.702 * 10e-4 * H * theta + 1.536 * 10e-3 * t * theta \
			- 2.761 * 10e-6 * t * Re - 4.400 * 10e-4 * Sy * theta \
			+ 9.714 * 10e-7 * Sy * Re + 6.777 * 10e-4 * H * H
    
    return np.hstack((-Nu, f))
