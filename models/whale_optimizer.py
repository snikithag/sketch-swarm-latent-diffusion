import numpy as np

class WhaleOptimizer:
    def __init__(self, objective_function, bounds, whales=5, iterations=5):
        self.objective = objective_function
        self.lower, self.upper = bounds
        self.whales = whales
        self.iterations = iterations

    def optimize(self):
        # Initialize whale positions
        positions = np.random.uniform(self.lower, self.upper, self.whales)

        best_position = positions[0]
        best_score = self.objective(best_position)

        for _ in range(self.iterations):
            for i in range(self.whales):
                score = self.objective(positions[i])

                if score < best_score:
                    best_score = score
                    best_position = positions[i]

                # Whale encircling behavior
                A = 2 * np.random.rand() - 1
                C = 2 * np.random.rand()
                D = abs(C * best_position - positions[i])
                positions[i] = best_position - A * D

                # Keep within bounds
                positions[i] = np.clip(positions[i], self.lower, self.upper)

        return best_position, best_score