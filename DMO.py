import numpy as np
import time


# Dwarf Mongoose Optimization (DMO)

def DMO(dwarfs, objective_function, lower_bound, upper_bound, num_iterations):
    [num_dwarfs, search_space_dim] = dwarfs.shape

    best_solution = None
    best_fitness = float('inf')
    convergence = np.zeros(num_iterations)
    ct = time.time()
    for iteration in range(num_iterations):
        for i in range(num_dwarfs):
            fitness = objective_function(dwarfs[i])
            if fitness < best_fitness:
                best_fitness = fitness
                best_solution = dwarfs[i]

        # Update positions of dwarfs
        for i in range(num_dwarfs):
            r1 = np.random.random(search_space_dim)
            r2 = np.random.random(search_space_dim)
            c = 2 * np.random.random()  # Chaotic factor

            dwarfs[i] = best_solution - c * r1 * abs(best_solution - dwarfs[i]) + c * r2 * (upper_bound[i,:] - lower_bound[i,:])

            # Ensure dwarfs stay within the search space
            dwarfs[i] = np.clip(dwarfs[i], lower_bound[i,:], upper_bound[i,:])
        convergence[iteration] = min(best_solution)
    ct -= time.time()
    return best_fitness, convergence, best_solution, ct
