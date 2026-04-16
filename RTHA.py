import time

import numpy as np


def RTHA(X, obj_func, lb, ub, T):
    """
    Red-Tailed Hawk Algorithm (RTHA)

    Parameters:
    obj_func : objective function
    dim      : number of variables
    lb       : lower bound
    ub       : upper bound
    N        : population size
    T        : max iterations

    Returns:
    best_fit     : best fitness
    best_sol     : best solution
    convergence  : convergence curve
    """
    N, dim = X.shape[0], X.shape[1]
    # Convert bounds
    lb = np.array([lb] * dim) if np.isscalar(lb) else np.array(lb)
    ub = np.array([ub] * dim) if np.isscalar(ub) else np.array(ub)

    # Fitness
    fitness = np.array([obj_func(ind) for ind in X])

    # Best solution
    best_idx = np.argmin(fitness)
    best_sol = X[best_idx].copy()
    best_fit = fitness[best_idx]

    convergence = []
    ct = time.time()
    # Main loop
    for t in range(T):

        E = 2 * (1 - t / T)  # Energy decreases over time

        for i in range(N):

            r1 = np.random.rand()
            r2 = np.random.rand()
            r3 = np.random.rand()
            r4 = np.random.rand()

            # Random hawk
            rand_idx = np.random.randint(N)
            X_rand = X[rand_idx]

            # Distance Equation
            D = np.abs(best_sol - X[i])

            # Phase Selection
            if abs(E) >= 1:
                # EXPLORATION (Searching / Soaring)

                # Equation 1: Random soaring movement
                X_new = X_rand - r1 * np.abs(X_rand - 2 * r2 * X[i])

            else:
                # EXPLOITATION (Attacking prey)

                if r3 >= 0.5:
                    # Soft attack (encircling prey)
                    X_new = best_sol - E * D

                else:
                    # Hard attack (rapid dive)
                    jump_strength = 2 * (1 - r4)

                    # Equation: dive with jump strength
                    X_new = best_sol - E * np.abs(jump_strength * best_sol - X[i])

            # Levy Flight (escape/local refinement)
            if r2 < 0.3:
                beta = 1.5
                sigma = (np.math.gamma(1 + beta) * np.sin(np.pi * beta / 2) /
                         (np.math.gamma((1 + beta) / 2) * beta * 2 ** ((beta - 1) / 2))) ** (1 / beta)

                u = np.random.randn(dim) * sigma
                v = np.random.randn(dim)
                levy = u / (np.abs(v) ** (1 / beta))

                X_new = X_new + 0.01 * levy * (X_new - best_sol)

            # Boundary Check
            X_new = np.clip(X_new, lb, ub)

            # Fitness Evaluation
            new_fit = obj_func(X_new)

            # Greedy selection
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
