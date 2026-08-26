"""
RWA2 test problem. (Crash-worthiness design of vehicles)

S. Zapotecas-Martínez, A. García-Nájera, and A. Menchaca-Méndez, "Engineering 
applications of multi-objective evolutionary algorithms: A test suite of box-
constrained real-world problems", in Engineering Applications of Artificial 
Intelligence, vol. 123, part A, 106192, 2023.
"""

import numpy as np

def parameters(m):
    """Returns number of decision variables, lower bounds, and upper bounds"""
    n = 5
    lb = np.ones(n)
    ub = np.full(n, 3.0)
    return n, lb, ub

def evaluate(P, m):
    """Evaluates a population for the RWA2 test problem"""
    t1, t2, t3, t4, t5 = np.split(P, P.shape[1], axis=1)
    
    Mass = 1640.2823 + 2.3573285 * t1 + 2.3220035 * t2 + 4.5688768 * t3 \
			+ 7.7213633 * t4 + 4.4559504 * t5
    
    Ain = 6.5856 + 1.15 * t1 - 1.0427 * t2 + 0.9738 * t3 + 0.8364 * t4 \
			- 0.3695 * t1 * t4 + 0.0861 * t1 * t5 + 0.3628 * t2 * t4 \
			- 0.1106 * t1 * t1 - 0.3437 * t3 * t3 + 0.1764 * t4 * t4
    
    Intrusion = -0.0551 + 0.0181 * t1 + 0.1024 * t2 + 0.0421 * t3 \
			- 0.0073 * t1 * t2 + 0.024 * t2 * t3 - 0.0118 * t2 * t4 \
			- 0.0204 * t3 * t4 - 0.008 * t3 * t5 - 0.0241 * t2 * t2 \
			+ 0.0109 * t4 * t4
    
    return np.hstack((Mass, Ain, Intrusion))
