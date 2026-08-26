Documentation of the module optimize.py used to test K-AdaW and K-MOEA-UD for: 
Towards the Use of Multi-Objective Evolutionary Algorithms with Adaptive Weight 
Vectors to Handle Expensive Problems.

NAME
       optimize.py - test a multi-objective evolutionary algorithm (MOEA)

SYNOPSIS
       optimize.py MOEA N MOP OBJS EVALS RUNS PARALLELIZE
       optimize.py OPTION

DESCRIPTION
       This module is used to test a MOEA on a selected multi-objective problem 
       (MOP) with a given number of objective functions for a specific number 
       of independent runs. The required arguments are described as follows:

       MOEA
              It must be a valid MOEA name. The valid MOEA names are: AdaW, 
              MOEA-UD, K-MOEAD, K-AdaW, and K-MOEA-UD.

       N
              It must be an integer greater than zero. It represents the 
              population size. In our experiments, we use 50, 45, 56, 50, 56, 
              44, and 65 for MOPs with 2, 3, 4, 5, 7, 8, and 10 objective 
              functions, respectively.

       MOP
              It must be a valid MOP name. The valid MOP names are: DTLZ1, 
              DTLZ2, DTLZ5, DTLZ7, DTLZ1_MINUS, DTLZ2_MINUS, DTLZ5_MINUS, 
              DTLZ7_MINUS, WFG1, WFG2, WFG3, WFG4, WFG1_MINUS, WFG2_MINUS, 
              WFG3_MINUS, WFG4_MINUS, RWA1, RWA2, RWA3, RWA4, RWA5, RWA6, RWA7, 
              RWA8, RWA9, and RWA10,.

       OBJS
              It must be an integer greater than one. It represents the number 
              of objective functions of the MOP. In our experiments, all MOPs 
              from the DTLZ, WFG, Minus-DTLZ, and Minus-WFG test suites are 
              scaled to 3, 5, 8, and 10 objective functions. The MOPs from the 
              RWA test suite are not scalable in the objective space. RWA1 has 
              2 objective functions, RWA2-RWA7 have 3 objective functions, RWA8 
              has 4 objective functions, RWA9 has 5 objective functions, and 
              RWA10 has 7 objective functions.

       EVALS
              It must be an integer greater than zero. It represents the 
              maximum number of objective function evaluations for the 
              execution of the MOEA. For all MOPs, we use 300 objective 
              function evaluations.

       RUNS
              It must be an integer greater than zero. It represents the number 
              of independent runs that the MOEA will be tested on the selected 
              MOP. In our experiments, we execute 30 independent runs in each MOP.

       PARALLELIZE
              I must be zero or one, representing a boolean value to select the 
              execution type. A zero will execute the required runs 
              sequentially, while a one will execute the required runs in 
              parallel.

       The following option can be used:

       --help 
              Display this help and exit.

REQUIREMENTS
       A computer with the installation of Python 3.8 is needed. The modules 
       numpy, matplotlib, and scipy are required.

EXAMPLE
       For running the module optimize.py, go to K-AdaW_K-MOEA-UD/ and write:

       IPython console users:
              %run optimize.py K-MOEA-UD 45 DTLZ1_MINUS 3 300 30 1

       Windows users:
              python optimize.py K-MOEA-UD 45 DTLZ1_MINUS 3 300 30 1

       Linux users:
              python3 optimize.py K-MOEA-UD 45 DTLZ1_MINUS 3 300 30 1

       The previous line executes the module optimize.py to test the K-MOEA-UD 
       on the DTLZ1_MINUS with 3 objective functions for 30 independent runs 
       that will be executed in parallel. A population size of 45 is selected 
       and the maximum number of objective function evaluations is set to 300.

RESULTS
       On success, the output files are generated in K-AdaW_K-MOEA-UD/Results/
       Approximations/.

CONTENTS
       The folder "K-AdaW_K-MOEA-UD" contains the source code of the module 
       optimize.py.
