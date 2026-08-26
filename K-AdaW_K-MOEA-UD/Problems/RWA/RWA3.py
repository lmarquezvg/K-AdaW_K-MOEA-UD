"""
RWA3 test problem. (Synthesis gas production)

S. Zapotecas-Martínez, A. García-Nájera, and A. Menchaca-Méndez, "Engineering 
applications of multi-objective evolutionary algorithms: A test suite of box-
constrained real-world problems", in Engineering Applications of Artificial 
Intelligence, vol. 123, part A, 106192, 2023.
"""

import numpy as np

def parameters(m):
    """Returns number of decision variables, lower bounds, and upper bounds"""
    n = 3
    lb = np.array([0.25, 10000.0, 600.0])
    ub = np.array([0.55, 20000.0, 1100.0])
    return n, lb, ub

def evaluate(P, m):
    """Evaluates a population for the RWA3 test problem"""
    O2CH4, GV, T = np.split(P, P.shape[1], axis=1)
    
    HC4_conversion = (-8.87e-6) \
			* (86.74 + 14.6 * O2CH4 - 3.06 * GV + 18.82 * T + 3.14 * O2CH4 * GV \
					- 6.91 * O2CH4 * O2CH4 - 13.31 * T * T)
    
    CO_selectivity = (-2.152e-9) \
			* (39.46 + 5.98 * O2CH4 - 2.4 * GV + 13.06 * T + 2.5 * O2CH4 * GV \
					+ 1.64 * GV * T - 3.9 * O2CH4 * O2CH4 - 10.15 * T * T \
					- 3.69 * GV * GV * O2CH4) + 45.7
    
    H2_CO_ratio = \
			(4.425e-10) \
					* (1.29 - 0.45 * T - 0.112 * O2CH4 * GV - 0.142 * T * GV \
							+ 0.109 * O2CH4 * O2CH4 + 0.405 * T * T \
							+ 0.167 * T * T * GV) + 0.18
    
    return np.hstack((-HC4_conversion, -CO_selectivity, H2_CO_ratio))
