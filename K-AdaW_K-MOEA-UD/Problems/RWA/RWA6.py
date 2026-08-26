"""
RWA6 test problem. (Milling parameters for ultrahigh-strength steel)

S. Zapotecas-Martínez, A. García-Nájera, and A. Menchaca-Méndez, "Engineering 
applications of multi-objective evolutionary algorithms: A test suite of box-
constrained real-world problems", in Engineering Applications of Artificial 
Intelligence, vol. 123, part A, 106192, 2023.
"""

import numpy as np

def parameters(m):
    """Returns number of decision variables, lower bounds, and upper bounds"""
    n = 4
    lb = np.array([12.56, 0.02, 1.0, 0.5])
    ub = np.array([25.12, 0.06, 5.0, 2.0])
    return n, lb, ub

def evaluate(P, m):
    """Evaluates a population for the RWA6 test problem"""
    vc, fz, ap, ae = np.split(P, P.shape[1], axis=1)
    d, z = 2.5, 1.0
    
    Ft = -54.3 - 1.18 * vc - 2429 * fz + 104.2 * ap + 129.0 * ae \
			- 18.9 * vc * fz - 0.209 * vc * ap - 0.673 * vc * ae + 265 * fz * ap \
			+ 1209 * fz * ae + 22.76 * ap * ae + 0.066 * vc * vc \
			+ 32117 * fz * fz - 16.98 * ap * ap - 47.6 * ae * ae
    
    Ra = 0.227 - 0.0072 * vc + 1.89 * fz - 0.0203 * ap + 0.3075 * ae \
			- 0.198 * vc * fz - 0.000955 * vc * ap - 0.00656 * vc * ae \
			+ 0.209 * fz * ap + 0.783 * fz * ae + 0.02275 * ap * ae \
			+ 0.000355 * vc * vc + 35 * fz * fz + 0.00037 * ap * ap \
			- 0.0791 * ae * ae
    
    MRR = (1000.0 * vc * fz * z * ap * ae) / (np.pi * d)
    
    return np.hstack((Ft, Ra, -MRR))
