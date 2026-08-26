"""
RWA10 test problem. (Water and oil repellent fabric development)

S. Zapotecas-Martínez, A. García-Nájera, and A. Menchaca-Méndez, "Engineering 
applications of multi-objective evolutionary algorithms: A test suite of box-
constrained real-world problems", in Engineering Applications of Artificial 
Intelligence, vol. 123, part A, 106192, 2023.
"""

import numpy as np

def parameters(m):
    """Returns number of decision variables, lower bounds, and upper bounds"""
    n = 3
    lb = np.array([10.0, 10.0, 150.0])
    ub = np.array([50.0, 50.0, 170.0])
    return n, lb, ub

def evaluate(P, m):
    """Evaluates a population for the RWA10 test problem"""
    X1, X2, X3 = np.split(P, P.shape[1], axis=1)
    
    WCA = -1331.04 + 1.99 * X1 + 0.33 * X2 + 17.12 * X3 - 0.02 * X1 * X1 \
			- 0.05 * X3 * X3 - 15.33
    
    OCA = -4231.14 + 4.27 * X1 + 1.50 * X2 + 52.30 * X3 - 0.04 * X1 * X2 \
			- 0.04 * X1 * X1 - 0.16 * X3 * X3 - 29.33
    
    AP = 1766.80 - 32.32 * X1 - 24.56 * X2 - 10.48 * X3 + 0.24 * X1 * X3 \
			+ 0.19 * X2 * X3 - 0.06 * X1 * X1 - 0.10 * X2 * X2 - 413.33
    
    CRA = -2342.13 - 1.556 * X1 + 0.77 * X2 + 31.14 * X3 + 0.03 * X1 * X1 \
			- 0.10 * X3 * X3 - 73.33
    
    Stiffness = 9.34 + 0.02 * X1 - 0.03 * X2 - 0.03 * X3 - 0.001 * X1 * X2 \
			+ 0.0009 * X2 * X2 + 0.22
    
    Tear = 1954.71 + 14.246 * X1 + 5.00 * X2 - 4.30 * X3 - 0.22 * X1 * X1 \
			- 0.33 * X2 * X2 - 8413.33
    
    Tensile = 828.16 + 3.55 * X1 + 73.65 * X2 + 10.80 * X3 - 0.56 * X2 * X3 \
			+ 0.20 * X2 * X2 - 2814.83
    
    return np.hstack((-WCA, -OCA, -AP, -CRA, Stiffness, -Tear, -Tensile))
