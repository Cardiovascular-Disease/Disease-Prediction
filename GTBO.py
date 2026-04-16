import time

import numpy as np


def GTBO(X, obj_func, lb, ub, T):
    """
    Golden Tortoise Beetle Optimizer (GTBO)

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
    # Golden ratio (important in GTBO behavior modeling)
    phi = (1 + np.sqrt(5)) / 2

    # Main loop
    for t in range(T):

        # Adaptive shrinking factor (like shell contraction)
        a = 2 * (1 - t / T)

        for i in range(N):

            r1 = np.random.rand()
            r2 = np.random.rand()
            r3 = np.random.rand()

            # Random peer
            rand_idx = np.random.randint(N)
            X_rand = X[rand_idx]

            # Distance to best
            D = np.abs(best_sol - X[i])

            if r1 < 0.5:
                # Exploration phase (random roaming like beetle searching)
                X_new = X_rand + r2 * (X_rand - X[i]) * phi
            else:
                # Exploitation phase (moving toward best with contraction)
                X_new = best_sol - a * D * (phi * r3)

            # Defense/reflection mechanism (escape local minima)
            if r2 < 0.3:
                X_new = X_new + r3 * (ub - lb) * np.random.randn(dim)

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
