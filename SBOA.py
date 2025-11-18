import time
import numpy as np


def SBOA(X, fitness , lb, ub, T):
    N, dim =  X.shape[0], X.shape[1]

    fit = np.zeros(N)
    for i in range(N):
        M = X[i, :]
        fit[i] = fitness(M)

    ct = time.time()
    # main loop
    best_so_far = np.zeros(T)
    for t in range(T):
        CF = (1 - t / T) ** (2 * t / T)

        # update the global best (fbest)
        best, location, worst = np.min(fit), np.argmin(fit), np.max(fit)
        if t == 0:
            Bast_P = X[location, :]  # Optimal location
            fbest = best  # The optimization objective function
        elif best < fbest:
            fbest = best
            Bast_P = X[location, :]


        # The secretary bird's predation strategy
        for i in range(N):
            if t < T / 3:  # Secretary bird search prey stage
                Rn = X.shape[0]
                X_random_1 = np.random.randint(0, Rn)
                X_random_2 = np.random.randint(0, Rn)
                R1 = np.random.rand(dim)
                X1 = X[i, :] + (X[X_random_1, :] - X[X_random_2, :]) * R1
                X1 = np.maximum(X1, lb)
                X1 = np.minimum(X1, ub)
            elif T / 3 <= t < 2 * T / 3:  # Secretary bird approaching prey stage
                RB = np.random.randn(dim)
                X1 = Bast_P + np.exp((t / T) ** 4) * (RB - 0.5) * (Bast_P - X[i, :])
                X1 = np.maximum(X1, lb)
                X1 = np.minimum(X1, ub)
            else:  # Secretary bird attacks prey stage
                RL = 0.5 * Levy(dim)
                X1 = Bast_P + CF * X[i, :] * RL
                X1 = np.maximum(X1, lb)
                X1 = np.minimum(X1, ub)

            f_newP1 = fitness(X1)
            if f_newP1[i, 0] <= fit[i]:
                X[i, :] = X1[i, :]
                fit[i] = f_newP1[i, 0]

        # Secretary Bird's escape strategy
        r = np.random.rand()
        k = np.random.permutation(N)[0]
        Xrandom = X[k, :]
        for i in range(N):
            if r < 0.5:
                # C1: Secretary birds use their environment to hide from predators
                RB = np.random.rand(dim)
                X2 = Bast_P + (1 - t / T) * (1 - t / T) * (2 * RB - 1) * X[i, :]  # Eq.(5) S1
                X2 = np.maximum(X2, lb)
                X2 = np.minimum(X2, ub)
            else:
                # C2: Secretary birds fly or run away from the predator
                K = round(1 + np.random.rand())
                R2 = np.random.rand(dim)
                X2 = X[i, :] + R2 * (Xrandom - K * X[i, :])  # Eq(5) S2
                X2 = np.maximum(X2, lb)
                X2 = np.minimum(X2, ub)

            f_newP2 = fitness(X2)  # Eq (6)
            if f_newP2[i, 0] <= fit[i]:
                X[i, :] = X2[i, :]
                fit[i] = f_newP2[i, 0]

        best_so_far[t] = fbest
        average = np.mean(fit)

    Best_score = fbest
    Best_pos = Bast_P
    SBOA_curve = best_so_far

    ct = time.time() - ct
    return Best_score, Best_pos, SBOA_curve, ct


# Levy flight function
def Levy(d):
    beta = 1.5
    sigma = np.random.rand(d)
    u = np.random.randn(d) * sigma
    v = np.random.randn(d)
    step = u / np.abs(v) ** (1 / beta)
    return step