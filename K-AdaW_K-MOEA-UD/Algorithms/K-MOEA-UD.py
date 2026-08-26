"""
K-MOEA-UD.
"""

import numpy as np
from scipy.spatial import distance
from pydacefit.dace import DACE, corr_gauss, regr_linear

from Public.Population import population
from Public.UploadTestProblem import uploadTestProblem
from Public.GenerateWeightVectors import uniformWeightVectors, randomWeightVectors
from Public.RandomPopulation import latinHypercubeSampling
from Public.GenerateOffspring import generateOffspringModel
from Public.EfficientNonDominatedSort import efficientNonDominatedSort

def main(N, problem, m, max_evaluations):
    """Runs main framework of K-MOEA-UD"""
    wmax, mu = 20, 5
    
    parameters, evaluate = uploadTestProblem(problem)
    n, lb, ub = parameters(m)
    
    pc, nc = 1, 30
    pm, nm = 1/n, 20
    
    NI = 11*n-1
    A1 = latinHypercubeSampling(NI, n, m, lb, ub, evaluate)
    A2 = population(A1.dec, A1.obj)
    
    evaluations = len(A1.dec)
    
    zrange = np.ones(m)
    
    W = uniformWeightVectors(N, m)
    Wu = np.copy(W)
    
    if len(Wu) < N:
        Wd = randomWeightVectors(N-len(Wu), m)
    else:
        Wd = np.empty((0, m))
    
    Theta = 5*np.ones((m, n))
    Model = [None]*m
    
    while evaluations < max_evaluations:
        for i in range(m):
            dmodel = DACE(regr=regr_linear, corr=corr_gauss, theta=Theta[i,:], thetaL=1e-5*np.ones(n), thetaU=100*np.ones(n))
            dmodel.fit(A1.dec, A1.obj[:,i])
            Model[i] = dmodel
            Theta[i,:] = dmodel.model['theta']
        
        P = population(np.copy(A1.dec), np.zeros((len(A1.dec), m)))
        for i in range(m):
            P.obj[:,i] = Model[i].predict(P.dec)[:,0]
        zmin = np.min(np.vstack((A1.obj, P.obj)), axis=0)
        
        A = P.obj[efficientNonDominatedSort(P.obj, 1)[0] == 1]
        w = 0
        
        while w < wmax:
            M = matingSelection(P, N)
            Q = generateOffspringModel(M, N, m, lb, ub, pc, nc, pm, nm, Model)
            zmin = np.min(np.vstack((zmin, Q.obj)), axis=0)
            R = population(np.vstack((P.dec, Q.dec)), np.vstack((P.obj, Q.obj)))
            P, zmax = survivalSelection(R, Wu, Wd, N, zmin, zrange)
            w += 1
            
            A, Appf, Wactive = archiveMaintenance(A, Q, W, N, zmin, zmax)
            if np.floor(w % (0.1*wmax)) == 0:
                Wu, Wd = adaptReferenceSets(A, Appf, Wactive, W, N, zmin, zmax)
                zrange = zmax-zmin
                zrange[zrange == 0] = 1e-12
        
        mu = max_evaluations-evaluations if evaluations+mu > max_evaluations else mu
        
        S = selectEvaluate(A2, P, mu, evaluate)
        evaluations += len(S.dec)
        
        zmin_arch = np.min(np.vstack((A1.obj, S.obj)), axis=0)
        selected = subsetSelectionPPFs(S.obj, A1.obj, NI, zmin_arch, False)
        A1.dec = np.vstack((A1.dec[selected], S.dec))
        A1.obj = np.vstack((A1.obj[selected], S.obj))
        
        A2.dec = np.vstack((A2.dec, S.dec))
        A2.obj = np.vstack((A2.obj, S.obj))
    
    return A2

def selectEvaluate(A2, P, mu, evaluate):
    """Selects mu solutions from population to evaluate"""
    new = ~((np.around(P.dec, 6)[:, None] == np.around(A2.dec, 6)).all(axis=2).any(axis=1))
    P = population(P.dec[new], P.obj[new])
    FrontNo, MaxFNo = efficientNonDominatedSort(P.obj, mu)
    S, Fl = findCriticalFront(P, FrontNo, MaxFNo, mu)
    if len(S.dec) < mu:
        R = population(A2.dec, A2.obj) if len(S.dec) == 0 else population(np.vstack((A2.dec, S.dec)), np.vstack((A2.obj, S.obj)))
        zmin = np.min(np.vstack((R.obj, Fl.obj)), axis=0)
        selected = subsetSelectionPPFs(R.obj, Fl.obj, len(A2.dec)+mu, zmin, False)
        if len(S.dec) == 0:
            S.dec = Fl.dec[selected]
            S.obj = Fl.obj[selected]
        else:
            S.dec = np.vstack((S.dec, Fl.dec[selected]))
            S.obj = np.vstack((S.obj, Fl.obj[selected]))
    S.obj = evaluate(S.dec, np.shape(S.obj)[1])
    return S

def matingSelection(P, N):
    """Selects random parent population"""
    O = N+1 if N%2 == 1 else N
    if len(P.dec) > 1:
        indexes = np.array([np.random.choice(len(P.dec), 2, replace=False) for i in range(0, O//2)])
    else:
        indexes = np.zeros((O//2, 2), dtype=int)
    M = P.dec[np.hstack((indexes[:,0], indexes[:,1]))]
    return M

def survivalSelection(R, Wu, Wd, N, zmin, zrange):
    """Returns population with best individuals"""
    unique = np.sort(np.unique(np.around(R.obj, 6), return_index=True, axis=0)[1])
    R.dec = R.dec[unique]
    R.obj = R.obj[unique]
    FrontNo, MaxFNo = efficientNonDominatedSort(R.obj, N)
    zmax = np.max(R.obj[FrontNo == 1], axis=0)
    P, Fl = findCriticalFront(R, FrontNo, MaxFNo, N)
    if len(P.dec) < N:
        if len(P.dec) == 0:
            selected = nichingSelection(Fl.obj, Wu, zmin, zrange)[0]
            if len(Wd) > 0:
                candidates = np.setdiff1d(np.arange(0, len(Fl.obj)), selected)
                selected_d = nichingSelection(Fl.obj[candidates], Wd, zmin, zrange)[0]
                selected = np.hstack((selected, candidates[selected_d]))
            
            P = population(Fl.dec[selected], Fl.obj[selected])
            zmax = np.max(P.obj, axis=0)
            
            if len(P.dec) < N:
                candidates = np.setdiff1d(np.arange(0, len(Fl.dec)), selected)
                pruned = candidates[np.all(Fl.obj[candidates] <= zmax, axis=1)]
                if len(P.dec)+len(pruned) >= N and np.all(zmax-zmin > 1e-3):
                    C = population(Fl.dec[pruned], Fl.obj[pruned])
                    selected = subsetSelectionPPFs(P.obj, C.obj, N, zmin)
                    P.dec = np.vstack((P.dec, C.dec[selected]))
                    P.obj = np.vstack((P.obj, C.obj[selected]))
                else:
                    C = population(Fl.dec[candidates], Fl.obj[candidates])
                    selected = subsetSelectionPPFs(P.obj, C.obj, N, zmin)
                    P.dec = np.vstack((P.dec, C.dec[selected]))
                    P.obj = np.vstack((P.obj, C.obj[selected]))
                    zmax = np.max(P.obj, axis=0)
        else:
            selected = subsetSelectionPPFs(P.obj, Fl.obj, N, zmin)
            P.dec = np.vstack((P.dec, Fl.dec[selected]))
            P.obj = np.vstack((P.obj, Fl.obj[selected]))
    return P, zmax

def findCriticalFront(R, FrontNo, MaxFNo, N):
    """Returns population in best fronts and population in critical front"""
    P = population([], [])
    Fl = population([], [])
    for i in range(1, MaxFNo+1):
        if len(P.dec)+sum(FrontNo == i) > N:
            Fl.dec = R.dec[FrontNo==i]
            Fl.obj = R.obj[FrontNo==i]
            break
        else:
            P.dec = R.dec[FrontNo==i] if len(P.dec) == 0 else np.vstack((P.dec, R.dec[FrontNo==i]))
            P.obj = R.obj[FrontNo==i] if len(P.obj) == 0 else np.vstack((P.obj, R.obj[FrontNo==i]))
    return P, Fl

def nichingSelection(A, W, zmin, zrange):
    """Divides a given population into niches and returns best solution per niche and weight vectors representing each niche"""
    Aprime = (A-zmin)/zrange
    Dper = perpendicularDistance(Aprime, W)
    Daasf = augmentedAchievementScalarizingFunction(Aprime, W)
    pi = np.argmin(Dper, axis=1)
    d = Daasf[np.arange(len(A)),pi]
    selected = []
    J = np.unique(pi)
    for j in J:
        I = np.where(pi == j)[0]
        s = I[np.argmin(d[I])]
        selected.append(s)
    return selected, W[J]

def perpendicularDistance(A, W):
    """Returns fitness matrix using perpendicular distance"""
    U = np.tile(W, (len(A), 1))
    V = np.repeat(A, len(W), axis=0)
    Unorm = np.linalg.norm(U, axis=1)
    Proj_scalar = np.sum(V*U, axis=1)/Unorm
    Proj = Proj_scalar[:,None]*U/Unorm[:,None]
    return np.reshape(np.linalg.norm(Proj-V, axis=1), (len(A), len(W)))

def augmentedAchievementScalarizingFunction(A, W):
    """Returns fitness matrix using the augmented achievement scalarizing function"""
    Aext = np.repeat(A, len(W), axis=0)
    Wext = np.tile(W, (len(A), 1))
    Wext[Wext < 1e-6] = 1e-6
    return np.reshape(np.max(Aext/Wext, axis=1)+1e-4*np.sum(Aext/Wext, axis=1), (len(A), len(W)))

def archiveMaintenance(A, Q, W, N, zmin, zmax):
    """Updates archive based on niching and a given pair-potential energy function"""
    A = orderedNondominanceFilter(A, Q)
    unique = np.sort(np.unique(np.around(A, 6), return_index=True, axis=0)[1])
    A = A[unique]
    Appf = []
    Wactive = []
    if len(A) >= N:
        zrange = zmax-zmin
        zrange[zrange == 0] = 1e-12
        selected, Wactive = nichingSelection(A, W, zmin, zrange)
        Aniches = A[selected]
        if len(Aniches) == N:
            A = np.copy(Aniches)
        else:
            candidates = np.setdiff1d(np.arange(0, len(A)), selected)
            C = A[candidates][np.all(A[candidates] <= zmax, axis=1)]
            if len(Aniches)+len(C) >= N:
                selected = subsetSelectionPPFs(Aniches, C, N, zmin)
                Appf = C[selected]
                A = np.vstack((Aniches, Appf))
            else:
                A = np.vstack((Aniches, C))
    return A, Appf, Wactive

def orderedNondominanceFilter(A, Q):
    """Returns ordered non-dominated archive"""
    m = np.shape(A)[1]
    O = Q.obj[efficientNonDominatedSort(Q.obj, 1)[0] == 1]
    Asurviving = np.ones(len(A), dtype='bool')
    Osurviving = np.ones(len(O), dtype='bool')
    Oelite = np.zeros(len(O), dtype='bool')
    for i in range(0, len(O)):
        for j in range(0, len(A)):
            if Asurviving[j]:
                k = 0
                while k < m and A[j,k] == O[i,k]:
                    k += 1
                if k == m:
                    break
                if A[j,k] < O[i,k]:
                    while k < m and A[j,k] <= O[i,k]:
                        k += 1
                    if k == m:
                        Osurviving[i] = False
                        break
                else:
                    while k < m and O[i,k] <= A[j,k]:
                        k += 1
                    if k == m:
                        Asurviving[j] = False
                        Osurviving[i] = False
                        Oelite[i] = True
    return np.vstack((A[Asurviving], O[Oelite], O[Osurviving]))

def subsetSelectionPPFs(S, C, N, zmin, project=True):
    """Returns the selected subset using a given pair-potential function"""
    A = np.vstack((S, C))
    if len(A) <= N:
        selected = np.arange(0, len(C))
    else:
        zmax_arch = np.max(A, axis=0)
        denom = zmax_arch-zmin
        denom[denom == 0] = 1e-12
        Anorm = (A-zmin)/denom
        Afinal = projectionOnHyperplane(Anorm) if project else Anorm
        Diss = dissimilarityMatrix(Afinal)
        selected = np.arange(0, N)
        candidates = np.arange(N, len(A))
        Memo = np.sum(Diss[:,selected][selected,:], axis=1)
        for candidate in candidates:
            Memo = Memo+Diss[selected,candidate]
            Memo = np.append(Memo, np.sum(Diss[candidate,selected]))
            selected = np.append(selected, candidate)
            I = np.arange(len(S), len(Memo))
            worst = I[np.argmax(Memo[I])]
            Memo = Memo-Diss[selected,selected[worst]]
            Memo = np.delete(Memo, worst)
            selected = np.delete(selected, worst)
        selected = selected[len(S):]-len(S)
    return selected

def projectionOnHyperplane(A):
    """Projects the given approximation set into the hyperplane using normal-boundary intersection"""
    m = np.shape(A)[1]
    s = np.sum(A, axis=1, keepdims=True)
    return A+np.tile((1-s)/m, (1, m))

def dissimilarityMatrix(A):
    """Returns dissimilarity matrix using Riesz s-energy"""
    m = np.shape(A)[1]
    s = 0.417531*m+4.655076
    d = distance.pdist(A, 'euclidean')
    denom = d**s
    denom[denom == 0] = 1e-12
    d = 1/denom
    return distance.squareform(d)

def adaptReferenceSets(A, Appf, Wactive, W, N, zmin, zmax):
    """Returns adapted reference sets of weight vectors for uniformity and diversity"""
    zmax_arch = np.max(A, axis=0)
    if len(A) == N and np.all(zmax_arch-zmin > 1e-3):
        Wu = np.copy(Wactive)
        if len(Appf) > 0:
            denom = zmax-zmin
            denom[denom == 0] = 1e-12
            V = (Appf-zmin)/denom
            denom = np.sum(V, axis=1)
            denom[denom == 0] = 1e-12
            Wd = V/denom[:,np.newaxis]
            Wd[Wd<1e-6] = 1e-6
        else:
            m = np.shape(W)[1]
            Wd = np.empty((0, m))
    else:
        Wu = np.copy(W)
        m = np.shape(W)[1]
        if len(Wu) < N:
            Wd = randomWeightVectors(N-len(Wu), m)
        else:
            Wd = np.empty((0, m))
    return Wu, Wd
