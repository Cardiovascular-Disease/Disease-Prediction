import time

import numpy as np


def AOA(X, obj_func, lb, ub, T):
    """
    Arithmetic Optimization Algorithm (AOA)

    Parameters:
    obj_func : objective function
    dim      : number of variables
    lb       : lower bound (list or scalar)
    ub       : upper bound (list or scalar)
    N        : population size
    T        : max iterations
    alpha    : parameter (controls MOP)
    mu       : parameter (not heavily used but kept for extensibility)

    Returns:
    best_fit     : best fitness value
    best_sol     : best solution vector
    convergence  : convergence curve
    """
    alpha = 5
    mu = 0.5
    N, dim = X.shape[0], X.shape[1]
    # Convert bounds to arrays
    lb = np.array([lb] * dim) if np.isscalar(lb) else np.array(lb)
    ub = np.array([ub] * dim) if np.isscalar(ub) else np.array(ub)

    # Initialize population
    X = np.random.uniform(lb, ub, (N, dim))

    # Initialize best
    fitness = np.array([obj_func(ind) for ind in X])
    best_idx = np.argmin(fitness)
    best_sol = X[best_idx].copy()
    best_fit = fitness[best_idx]

    # Convergence tracking
    convergence = []

    # Constants for MOA
    Min = 0.2
    Max = 1
    ct = time.time()
    # Main loop
    for t in range(T):

        # Update MOA and MOP
        MOA = Min + t * ((Max - Min) / T)
        MOP = 1 - ((t ** (1 / alpha)) / (T ** (1 / alpha)))

        for i in range(N):
            r1 = np.random.rand()
            r2 = np.random.rand()
            r3 = np.random.rand()

            if r1 > MOA:
                # Exploration phase
                if r2 < 0.5:
                    # Division
                    X[i] = best_sol / (MOP + 1e-10) * ((ub - lb) * mu + lb)
                else:
                    # Multiplication
                    X[i] = best_sol * MOP * ((ub - lb) * mu + lb)
            else:
                # Exploitation phase
                if r3 < 0.5:
                    # Subtraction
                    X[i] = best_sol - MOP * ((ub - lb) * mu + lb)
                else:
                    # Addition
                    X[i] = best_sol + MOP * ((ub - lb) * mu + lb)

            # Boundary check
            X[i] = np.clip(X[i], lb, ub)

        # Evaluate fitness
        fitness = np.array([obj_func(ind) for ind in X])

        # Update best
        current_best_idx = np.argmin(fitness)
        if fitness[current_best_idx] < best_fit:
            best_fit = fitness[current_best_idx]
            best_sol = X[current_best_idx].copy()

        convergence.append(best_fit)
    ct = time.time() - ct
    return best_fit, convergence, best_sol, ct
