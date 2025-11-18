import time
import numpy as np


def RSO(Positions, objective, Lower_bound, Upper_bound,  Max_iterations):
    Search_Agents, dimension = Positions.shape[0], Positions.shape[1]
    Position = np.zeros(dimension)
    Score = float('inf')
    Convergence = np.zeros(Max_iterations)
    l = 0
    x = 1
    y = 5
    R = np.floor((y - x) * np.random.rand(1) + x).astype(int)[0]
    ct = time.time()
    while l < Max_iterations:
        for i in range(Positions.shape[0]):
            Flag4Upper_bound = Positions[i, :] > Upper_bound
            Flag4Lower_bound = Positions[i, :] < Lower_bound
            Positions[i, :] = (Positions[i, :] * ~(
                        Flag4Upper_bound | Flag4Lower_bound)) + Upper_bound * Flag4Upper_bound + Lower_bound * Flag4Lower_bound

            fitness = objective(Positions[i, :])

            if fitness < Score:
                Score = fitness
                Position = Positions[i, :]

        A = R - l * (R / Max_iterations)

        for i in range(Positions.shape[0]):
            for j in range(Positions.shape[1]):
                C = 2 * np.random.rand()
                P_vec = A * Positions[i, j] + abs(C * (Position[j] - Positions[i, j]))
                P_final = Position[j] - P_vec
                Positions[i, j] = P_final

        l += 1
        Convergence[l] = Score
    ct = time.time() - ct
    return Score,  Convergence, Position, ct