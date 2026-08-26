import os

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"

import sys
import math
import numpy as np
import multiprocessing as mp

from Public.ValidateArguments import validateArguments
from Public.ValidateObjectives import validateObjectives
from Public.UploadAlgorithm import uploadAlgorithm
from Public.SaveApproximationSet import saveApproximationSet

def helperFunction(algorithm, N, problem, m, max_evaluations, run, seed, parallelize):    
    """Helper function to select the execution type of the main function"""
    np.random.seed(seed)
    print('Algorithm:', algorithm, '| Population size:', N, 
          '| Problem:', problem, '| Objectives:', m, '| Evaluations:', 
          max_evaluations, '| Run:', run, flush=True)
    main = uploadAlgorithm(algorithm)
    P = main(N, problem, m, max_evaluations)
    saveApproximationSet(P.obj, algorithm, problem, max_evaluations, run, seed, 'save_all')

if __name__ == '__main__':
    if (str(sys.argv[1]) == '--help'):
        f = open('../README.txt', 'r')
        contents = f.read()
        f.close()
        print(contents)
    else:
        if (len(sys.argv) != 8):
            sys.exit('Incorrect number of arguments. Use: main.py --help')
        algorithm = str(sys.argv[1])
        N = int(sys.argv[2])
        problem = str(sys.argv[3])
        m = int(sys.argv[4])
        max_evaluations = int(sys.argv[5])
        runs = int(sys.argv[6])
        parallelize = bool(int(sys.argv[7]))
        
        validateArguments(algorithm, N, problem, m, max_evaluations, runs, parallelize)
        m = validateObjectives(problem, m)
        
        seeds = np.random.choice(10000000, runs, replace=False)
        seeds = seeds.tolist()
        
        if parallelize:
            parallelize = [parallelize for i in range(0, runs)]
            algorithm = [algorithm for i in range(0, runs)]
            N = [N for i in range(0, runs)]
            problem = [problem for i in range(0, runs)]
            m = [m for i in range(0, runs)]
            max_evaluations = [max_evaluations for i in range(0, runs)]
            runs = [i for i in range(1, runs+1)]
            
            threads = mp.cpu_count()
            if threads > len(runs):
                workers = len(runs)
            elif threads > math.ceil(len(runs)/2):
                workers = math.ceil(len(runs)/2)
            else:
                workers = threads-1
            
            with mp.Pool(workers) as pool:
                pool.starmap(helperFunction, zip(algorithm, N, problem, m, max_evaluations, runs, seeds, parallelize))
        else:
            for i in range(runs):
                helperFunction(algorithm, N, problem, m, max_evaluations, i+1, seeds[i], parallelize)
