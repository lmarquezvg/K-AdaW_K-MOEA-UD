"""
K-MOEA/D.
"""

import numpy as np
from scipy.spatial import distance
from pydacefit.dace import DACE, corr_gauss, regr_linear

from Public.Population import population
from Public.UploadTestProblem import uploadTestProblem
from Public.GenerateWeightVectors import uniformWeightVectors
from Public.RandomPopulation import latinHypercubeSampling
from Public.GenerateOffspring import generateOffspringModel
from Public.EfficientNonDominatedSort import efficientNonDominatedSort

def main(N, problem, m, max_evaluations):
    """Runs main framework of K-MOEA/D"""
    wmax, mu = 20, 5
    
    parameters, evaluate = uploadTestProblem(problem)
    n, lb, ub = parameters(m)
    
    pc, nc = 1, 30
    pm, nm = 1/n, 20
    
    NI = 11*n-1
    A1 = latinHypercubeSampling(NI, n, m, lb, ub, evaluate)
    A2 = population(A1.dec, A1.obj)
    
    evaluations = len(A1.dec)
    
    W = uniformWeightVectors(N, m)
    N = len(W)
    
    T = int(np.ceil(N/10))
    delta = 0.9
    nr = int(np.ceil(N/100))
    B = np.argsort(distance.cdist(W, W, 'euclidean'), axis=1)[:,:T]
    
    Wrange = np.copy(W)
    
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
        
        P = updateBest(P, W, N, zmin)
        
        w = 0
        
        while w < wmax:
            for i in range(0, N):
                if np.random.rand() < delta:
                    I = np.random.permutation(B[i])
                else:
                    I = np.random.permutation(N)
                M = P.dec[I[:2]]
                y = generateOffspringModel(M, 1, m, lb, ub, pc, nc, pm, nm, Model)
                zmin = np.minimum(zmin, y.obj)
                offspring = ASF(y.obj, Wrange[I], zmin)
                neighbors = ASF(P.obj[I], Wrange[I], zmin)
                replace = I[np.where(offspring <= neighbors)[0][:nr]]
                P.dec[replace] = y.dec
                P.obj[replace] = y.obj
            w += 1
            
            if np.floor(w % (0.1*wmax)) == 0:
                Wrange = adaptRanges(P, W, zmin)
            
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

def updateBest(P, W, N, zmin):
    """Updates best solution for each subproblem"""
    Pupdate = population([], [])
    for i in range(0, N):
        fitness = ASF(P.obj, W[i], zmin)
        I = np.arange(len(P.obj))
        np.random.shuffle(I)
        best = I[np.argmin(fitness[I])]
        Pupdate.dec = np.copy(P.dec[best]) if len(Pupdate.dec) == 0 else np.vstack((Pupdate.dec, P.dec[best]))
        Pupdate.obj = np.copy(P.obj[best]) if len(Pupdate.obj) == 0 else np.vstack((Pupdate.obj, P.obj[best]))
    return Pupdate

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

def ASF(P, W, zmin):
    """Evaluates a population using the achievement scalarizing function"""
    Weights = np.copy(W)
    Weights[Weights < 1e-6] = 1e-6
    return np.max(np.abs(P-zmin)/Weights, axis=1)

def adaptRanges(P, W, zmin):
    """Adapts the original reference set to the ranges of each objective function"""
    Fronts = efficientNonDominatedSort(P.obj, 1)[0]
    zmax = np.max(P.obj[Fronts == 1], axis=0)
    Wscale = W*(zmax-zmin)
    denom = np.sum(Wscale, axis=1)
    denom[denom == 0] = 1e-12
    return Wscale/denom[:,np.newaxis]
