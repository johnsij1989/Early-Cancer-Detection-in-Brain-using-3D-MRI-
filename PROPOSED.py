import time
import numpy as np


# Wave Search Algorithm
def PROPOSED(population, objective_function, lb, ub, iterations):
    pop_size, dim = population.shape[0], population.shape[1]
    best_solution = None
    best_fitness = float("inf")
    # Evaluate fitness of the current solution
    fitness = objective_function(population)
    worstfit = np.max(fitness)
    meanfit = np.argmin(fitness)
    Convergence = np.zeros(iterations)
    ct = time.time()
    # Iterate through generations (waves)
    for iter in range(iterations):
        new_population = []
        for i in range(pop_size):
            # Evaluate fitness of the current solution
            fitness = objective_function(population[i])

            # Update the best solution if the current one is better
            if fitness[0] < best_fitness:
                best_fitness = fitness[0]
                best_solution = population[i].copy()

            # Generate a wave of new solutions based on the current solution
            r = fitness / (worstfit + (meanfit * fitness) + fitness)

            wave = population[i] + r * (ub - lb) / (iter + 1)

            # Ensure wave stays within bounds
            wave = np.clip(wave, lb, ub)
            new_population.append(wave)

        # Update the population for the next iteration
        population = np.array(new_population)
        Convergence[iter] = best_fitness
        print(f"Iteration {iter + 1}/{iterations}, Best Fitness: {best_fitness}")

    ct = time.time() - ct
    return best_fitness, Convergence, best_solution, ct


