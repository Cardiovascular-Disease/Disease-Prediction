import time
import numpy as np


def PROPOSED(X, obj_func, lb, ub, T):

    N, dim = X.shape

    # Bounds
    lb = np.array([lb] * dim) if np.isscalar(lb) else np.array(lb)
    ub = np.array([ub] * dim) if np.isscalar(ub) else np.array(ub)

    # Fitness
    fitness = np.array([obj_func(ind) for ind in X])

    # Best & Worst
    best_idx = np.argmin(fitness)
    worst_idx = np.argmax(fitness)

    best_sol = X[best_idx].copy()
    best_fit = fitness[best_idx]
    worst_fit = fitness[worst_idx]

    convergence = []

    start_time = time.time()

    for t in range(T):

        # Energy
        E = 2 * (1 - t / T)

        # Update best & worst each iteration
        best_idx = np.argmin(fitness)
        worst_idx = np.argmax(fitness)

        best_sol = X[best_idx].copy()
        best_fit = fitness[best_idx]
        worst_fit = fitness[worst_idx]

        # RRTHA REFINEMENT FACTOR
        # Avoid division by zero
        if worst_fit == 0:
            r_factor = 1
        else:
            r_factor = (best_fit ** 1.5) / (worst_fit ** 1.5 + 1e-10)  # PROPOSED Updation

        for i in range(N):

            r1, r2, r3, r4 = np.random.rand(4)

            rand_idx = np.random.randint(N)
            X_rand = X[rand_idx]

            # Distance
            D = np.abs(best_sol - X[i])

            # UPDATED MOVEMENTS (WITH r_factor)

            if abs(E) >= 1:
                # Exploration (Refined)
                X_new = X_rand - r_factor * r1 * np.abs(X_rand - 2 * r2 * X[i])

            else:
                # Exploitation
                if r3 >= 0.5:
                    # Soft attack
                    X_new = best_sol - r_factor * E * D
                else:
                    # Hard attack
                    jump_strength = 2 * (1 - r4)
                    X_new = best_sol - r_factor * E * np.abs(jump_strength * best_sol - X[i])

            # Levy Flight (Refined)
            if r2 < 0.3:
                beta = 1.5
                sigma = (np.math.gamma(1 + beta) * np.sin(np.pi * beta / 2) /
                         (np.math.gamma((1 + beta) / 2) * beta * 2 ** ((beta - 1) / 2))) ** (1 / beta)

                u = np.random.randn(dim) * sigma
                v = np.random.randn(dim)
                levy = u / (np.abs(v) ** (1 / beta))

                X_new = X_new + r_factor * 0.01 * levy * (X_new - best_sol)

            # Boundary
            X_new = np.clip(X_new, lb, ub)

            # Fitness
            new_fit = obj_func(X_new)

            # Greedy selection
            if new_fit < fitness[i]:
                X[i] = X_new
                fitness[i] = new_fit

        convergence.append(best_fit)

    total_time = time.time() - start_time

    return best_fit, convergence, best_sol, total_time
