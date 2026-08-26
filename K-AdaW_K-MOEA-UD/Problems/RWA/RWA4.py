"""
RWA4 test problem. (Wire electrical discharge machining)

S. Zapotecas-Martínez, A. García-Nájera, and A. Menchaca-Méndez, "Engineering 
applications of multi-objective evolutionary algorithms: A test suite of box-
constrained real-world problems", in Engineering Applications of Artificial 
Intelligence, vol. 123, part A, 106192, 2023.
"""

import numpy as np

def parameters(m):
    """Returns number of decision variables, lower bounds, and upper bounds"""
    n = 5
    lb = np.array([1.0, 10.0, 850.0, 20.0, 4.0])
    ub = np.array([1.4, 26.0, 1650.0, 40.0, 8.0])
    return n, lb, ub

def evaluate(P, m):
    """Evaluates a population for the RWA4 test problem"""
    x1, x2, x3, x4, x5 = np.split(P, P.shape[1], axis=1)
    
    CR = 1.74 + 0.42 * x1 - 0.27 * x2 + 0.087 * x3 - 0.19 * x4 + 0.18 * x5 \
			+ 0.11 * x1 * x1 + 0.036 * x4 * x4 - 0.025 * x5 * x5 \
			+ 0.044 * x1 * x2 + 0.034 * x1 * x4 + 0.17 * x1 * x5 \
			- 0.028 * x2 * x4 + 0.093 * x3 * x4 - 0.033 * x4 * x5
    
    Ra = 2.19 + 0.26 * x1 - 0.088 * x2 + 0.037 * x3 - 0.16 * x4 + 0.069 * x5 \
			+ 0.036 * x1 * x1 + 0.11 * x1 * x3 - 0.077 * x1 * x4 \
			- 0.075 * x2 * x3 + 0.054 * x2 * x4 + 0.090 * x3 * x5 \
			+ 0.041 * x4 * x5
    
    DD = 0.095 + 0.013 * x1 - 8.625 * 1e-003 * x2 - 5.458 * 1e-003 * x3 \
			- 0.012 * x4 + 1.462 * 1e-003 * x1 * x1 - 6.635 * 1e-004 * x2 * x2 \
			- 1.788 * 1e-003 * x4 * x4 - 0.011 * x1 * x2 \
			- 6.188 * 1e-003 * x1 * x3 + 8.937 * 1e-003 * x1 * x4 \
			- 4.563 * 1e-003 * x1 * x5 - 0.012 * x2 * x3 \
			- 1.063 * 1e-003 * x2 * x4 + 2.438 * 1e-003 * x2 * x5 \
			- 1.937 * 1e-003 * x3 * x4 - 1.188 * 1e-003 * x3 * x5 \
			- 3.312 * 1e-003 * x4 * x5
    
    return np.hstack((-CR, Ra, DD))
