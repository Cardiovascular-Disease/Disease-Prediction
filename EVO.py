import time

import numpy as np


def EVO(X, obj_func, lb, ub,  T):
    """
    Energy Valley Optimizer (EVO)

    Parameters:
    obj_func : objective function
    dim      : number of variables
    lb       : lower bound (scalar or list)
    ub       : upper bound (scalar or list)
    N        : population size
    T        : max iterations

    Returns:
    best_fit     : best fitness value
    best_sol     : best solution
    convergence  : convergence curve
    """
    N, dim = X.shape[0], X.shape[1]
    # Convert bounds
    lb = np.array([lb] * dim) if np.isscalar(lb) else np.array(lb)
    ub = np.array([ub] * dim) if np.isscalar(ub) else np.array(ub)


    # Evaluate fitness
    fitness = np.array([obj_func(ind) for ind in X])

    # Best solution
    best_idx = np.argmin(fitness)
    best_sol = X[best_idx].copy()
    best_fit = fitness[best_idx]

    convergence = []
    ct = time.time()
    # Main loop
    for t in range(T):

        # Adaptive control parameter (Energy factor)
        E = 2 * (1 - (t / T))   # decreases over time

        for i in range(N):

            # Random individuals
            rand_idx = np.random.randint(N)
            X_rand = X[rand_idx]

            # Random coefficients
            r1 = np.random.rand()
            r2 = np.random.rand()
            r3 = np.random.rand()

            # Distance to best
            D = np.abs(best_sol - X[i])

            if r1 < 0.5:
                # Exploration phase (valley searching)
                X_new = X_rand - r2 * np.abs(X_rand - 2 * r3 * X[i])
            else:
                # Exploitation phase (moving toward best valley)
                X_new = best_sol - E * D * np.sign(r3 - 0.5)

            # Boundary handling
            X_new = np.clip(X_new, lb, ub)

            # Greedy selection
            new_fit = obj_func(X_new)
            if new_fit < fitness[i]:
                X[i] = X_new
                fitness[i] = new_fit

                # Update global best
                if new_fit < best_fit:
                    best_fit = new_fit
                    best_sol = X_new.copy()

        convergence.append(best_fit)
    ct = time.time() - ct
    return best_fit, convergence, best_sol, ct


