"""
Efficient Nondominated Sort.

X. Zhang, Y. Tian, R. Cheng, and Y. Jin, "An Efficient Approach to Nondominated 
Sorting for Evolutionary Multiobjective Optimization," in IEEE Transactions on 
Evolutionary Computation, vol. 19, no. 2, pp. 201-213, 2015.

X. Zhang, Y. Tian, R. Cheng, and Y. Jin, "A Decision Variable Clustering Based 
Evolutionary Algorithm for Large-scale Many-objective Optimization", in IEEE 
Transactions on Evolutionary Computation, vol. 22, no. 1, pp. 97-112, 2016.

Y. Tian, R. Cheng, X. Zhang, and Y. Jin, "PlatEMO: A MATLAB platform for 
evolutionary multi-objective optimization," in IEEE Computational Intelligence 
Magazine, vol. 12, no. 4, pp. 73-87, 2017.
"""

import numpy as np

def efficientNonDominatedSort(A, nSort):
    N, m = np.shape(A)
    if m < 3 or N < 500:
        FrontNo, MaxFNo = ENS_SS(A, nSort)
    else:
        FrontNo, MaxFNo = T_ENS(A, nSort)
    return FrontNo, MaxFNo

def ENS_SS(A, nSort):
    """Executes the efficient non-dominated sort with sequential search"""
    A, Loc, Table = np.unique(A, return_inverse=True, return_counts=True, axis=0)
    N, m = np.shape(A)
    FrontNo = np.full(N, np.inf)
    MaxFNo = 0
    while sum(Table[FrontNo<np.inf]) < min(nSort, len(Loc)):
        MaxFNo += 1
        for i in range(0, N):
            if FrontNo[i] == np.inf:
                Dominated = False
                for j in range(i-1, -1, -1):
                    if FrontNo[j] == MaxFNo:
                        k = 1
                        while k < m and A[i,k] >= A[j,k]:
                            k += 1
                        Dominated = k == m
                        if Dominated or m == 2:
                            break
                if not Dominated:
                    FrontNo[i] = MaxFNo
    return FrontNo[Loc], MaxFNo

def T_ENS(A, nSort):
    """Executes the tree-based efficient non-dominated sort"""
    A, Loc, Table = np.unique(A, return_inverse=True, return_counts=True, axis=0)
    N, m = np.shape(A)
    FrontNo = np.full(N, np.inf)
    MaxFNo = 0
    Forest = np.full(N, -1)
    Children = np.full((N, m-1), -1)
    LeftChild = np.full(N, m-1)
    Father = np.full(N, -1)
    Brother = np.full(N, m-1)
    ORank = np.argsort(-A[:,1:], axis=1) + 1
    while sum(Table[FrontNo<np.inf]) < min(nSort, len(Loc)):
        MaxFNo += 1
        root = np.flatnonzero(FrontNo == np.inf)[0]
        Forest[MaxFNo-1] = root
        FrontNo[root] = MaxFNo
        for p in range(0, N):
            if FrontNo[p] == np.inf:
                Pruning = np.full(N, -1)
                q = Forest[MaxFNo-1]
                while True:
                    k = 0
                    while k < m-1 and A[p,ORank[q,k]] >= A[q,ORank[q,k]]:
                        k += 1
                    if k == m-1:
                        break
                    else:
                        Pruning[q] = k
                        if LeftChild[q] <= Pruning[q]:
                            q = Children[q, LeftChild[q]]
                        else:
                            while Father[q] != -1 and Brother[q] > Pruning[Father[q]]:
                                q = Father[q]
                            if Father[q] != -1:
                                q = Children[Father[q], Brother[q]]
                            else:
                                break
                if k < m-1:
                    FrontNo[p] = MaxFNo
                    q = Forest[MaxFNo-1]
                    while Children[q,Pruning[q]] != -1:
                        q = Children[q,Pruning[q]]
                    Children[q,Pruning[q]] = p
                    Father[p] = q
                    if LeftChild[q] > Pruning[q]:
                        Brother[p] = LeftChild[q]
                        LeftChild[q] = Pruning[q]
                    else:
                        bro = Children[q,LeftChild[q]]
                        while Brother[bro] < Pruning[q]:
                            bro = Children[q,Brother[bro]]
                        Brother[p] = Brother[bro]
                        Brother[bro] = Pruning[q]
    return FrontNo[Loc], MaxFNo
