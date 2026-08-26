"""
RWA8 test problem. (Liquid-rocket single element injector design)

S. Zapotecas-Martínez, A. García-Nájera, and A. Menchaca-Méndez, "Engineering 
applications of multi-objective evolutionary algorithms: A test suite of box-
constrained real-world problems", in Engineering Applications of Artificial 
Intelligence, vol. 123, part A, 106192, 2023.
"""

import numpy as np

def parameters(m):
    """Returns number of decision variables, lower bounds, and upper bounds"""
    n = 4
    lb = np.zeros(n)
    ub = np.ones(n)
    return n, lb, ub

def evaluate(P, m):
    """Evaluates a population for the RWA8 test problem"""
    a, DHA, DOA, OPTT = np.split(P, P.shape[1], axis=1)
    
    TFmax = 0.692 + 0.477 * a - 0.687 * DHA - 0.080 * DOA - 0.0650 * OPTT \
			- 0.167 * a * a - 0.0129 * DHA * a + 0.0796 * DHA * DHA \
			- 0.0634 * DOA * a - 0.0257 * DOA * DHA + 0.0877 * DOA * DOA \
			- 0.0521 * OPTT * a + 0.00156 * OPTT * DHA + 0.00198 * OPTT * DOA \
			+ 0.0184 * OPTT * OPTT
    
    TW4 = 0.758 + 0.358 * a - 0.807 * DHA + 0.0925 * DOA - 0.0468 * OPTT \
			- 0.172 * a * a + 0.0106 * DHA * a + 0.0697 * DHA * DHA \
			- 0.146 * DOA * a - 0.0416 * DOA * DHA + 0.102 * DOA * DOA \
			- 0.0694 * OPTT * a - 0.00503 * OPTT * DHA + 0.0151 * OPTT * DOA \
			+ 0.0173 * OPTT * OPTT
    
    TTmax = 0.370 - 0.205 * a + 0.0307 * DHA + 0.108 * DOA + 1.019 * OPTT \
			- 0.135 * a * a + 0.0141 * DHA * a + 0.0998 * DHA * DHA \
			+ 0.208 * DOA * a - 0.0301 * DOA * DHA - 0.226 * DOA * DOA \
			+ 0.353 * OPTT * a - 0.0497 * OPTT * DOA - 0.423 * OPTT * OPTT \
			+ 0.202 * DHA * a * a - 0.281 * DOA * a * a - 0.342 * DHA * DHA * a \
			- 0.245 * DHA * DHA * DOA + 0.281 * DOA * DOA * DHA \
			- 0.184 * OPTT * OPTT * a - 0.281 * DHA * a * DOA
    
    Xcc = 0.153 - 0.322 * a + 0.396 * DHA + 0.424 * DOA + 0.0226 * OPTT \
			+ 0.175 * a * a + 0.0185 * DHA * a - 0.0701 * DHA * DHA \
			- 0.251 * DOA * a + 0.179 * DOA * DHA + 0.0150 * DOA * DOA \
			+ 0.0134 * OPTT * a + 0.0296 * OPTT * DHA + 0.0752 * OPTT * DOA \
			+ 0.0192 * OPTT * OPTT
    
    return np.hstack((TFmax, TW4, TTmax, Xcc))
