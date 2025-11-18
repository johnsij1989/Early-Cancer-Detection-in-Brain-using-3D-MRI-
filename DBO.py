import time
import numpy as np
# from math import tan, pi, abs, rand

def DBO(x,fobj, lb, ub, M):
    pop, dim = x.shape[0], x.shape[1]
    P_percent = 0.2  # The population size of producers accounts for "P_percent" percent of the total population size

    # Initialization
    pNum = round(pop * P_percent)  # The population size of the producers

    fit = np.zeros(pop)
    for i in range(pop):
        x[i, :] = lb[i, :] + (ub[i, :] - lb[i, :]) * np.random.rand(1, dim)
        fit[i] = fobj(x)[i, :]

    pFit = fit.copy()
    pX = x.copy()
    XX = pX.copy()

    fMin, bestI = np.min(fit), np.argmin(fit)
    bestX = x[bestI, :]

    Convergence_curve = np.zeros(M)
    ct = time.time()
    # Start updating the solutions
    for t in range(M):
        fmax, B = np.max(fit), np.argmax(fit)
        worse = x[B, :]
        r2 = np.random.rand(1)

        for i in range(pNum):
            if r2 < 0.9:
                r1 = np.random.rand(1)
                a = 1 if r1 > 0.1 else -1
                x[i, :] = pX[i, :] + 0.3 * abs(pX[i, :] - worse) + a * 0.1 * (XX[i, :])  # Equation (1)
            else:
                aaa = np.random.randint(0, 180, 1)[0]
                if aaa == 0 or aaa == 90 or aaa == 180:
                    x[i, :] = pX[i, :]
                theta = aaa * np.pi / 180
                x[i, :] = pX[i, :] + np.tan(theta) * abs(pX[i, :] - XX[i, :])  # Equation (2)

            x[i, :] = np.clip(x[i, :], lb[i, :], ub[i, :])
            fit[i] = fobj(x)[i, :]

        fMMin, bestII = np.min(fit), np.argmin(fit)
        bestXX = x[bestII, :]
        R = 1 - t / M

        # Equation (3)
        Xnew1 = bestXX * (1 - R)
        Xnew2 = bestXX * (1 + R)
        Xnew1 = np.clip(Xnew1, lb, ub)
        Xnew2 = np.clip(Xnew2, lb, ub)

        # Equation (5)
        Xnew11 = bestX * (1 - R)
        Xnew22 = bestX * (1 + R)
        Xnew11 = np.clip(Xnew11, lb, ub)
        Xnew22 = np.clip(Xnew22, lb, ub)

        # Equation (4)
        for i in range(pNum + 1, 5):
            x[i, :] = bestXX + (
                        (np.random.rand(1, dim)) * (pX[i, :] - Xnew1[i, :]) + (np.random.rand(1, dim)) * (pX[i, :] - Xnew2[i, :]))
            x[i, :] = np.clip(x[i, :], Xnew1[i, :], Xnew2[i, :])
            fit[i] = fobj(x)[i, :]

        # Equation (6)
        for i in range(5, 10):
            x[i, :] = pX[i, :] + (
                        (np.random.randn(1)) * (pX[i, :] - Xnew11[i,:]) + (np.random.rand(1, dim)) * (pX[i, :] - Xnew22[i,:]))
            x[i, :] = np.clip(x[i, :], lb[i, :], ub[i, :])
            fit[i] = fobj(x)[i, :]

        # Equation (7)
        for j in range(10, pop):
            x[j, :] = bestX + np.random.randn(1, dim) * ((abs(pX[j, :] - bestXX)) + (abs(pX[j, :] - bestX))) / 2
            x[j, :] = np.clip(x[j, :], lb, ub)
            fit[j] = fobj(x)[i, :]

        # Update the individual's best fitness value and the global best fitness value
        XX = pX.copy()
        for i in range(pop):
            if fit[i] < pFit[i]:
                pFit[i] = fit[i]
                pX[i, :] = x[i, :]

            if pFit[i] < fMin:
                fMin = pFit[i]
                bestX = pX[i, :]

        Convergence_curve[t] = fMin
    ct = time.time() - ct
    return fMin, bestX, Convergence_curve, ct

