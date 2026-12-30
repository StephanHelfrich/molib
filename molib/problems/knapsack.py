"""Knapsack problem with exact and approximate weighted sum algorithms."""
from molib.core.guarantees import Guarantee
from molib.core.image import Image
from molib.core.problem import Problem
from molib.core.solve import ScalarizationResult, implements
from molib.scalarizations import WeightedSum
import numpy as np
import ast


class Knapsack(Problem):
    def __init__(self, profits: np.ndarray, weights: np.ndarray, capacity: int):
        '''
        profits: ndarray of shape nr_items x nr_obj
        weights: ndarray of shape nr_items,
        capacity: integer
        '''
        super().__init__("max",profits.shape[1])

        self.items = [ (i,weights[i],profits[i,:]) for i in range(len(weights)) ]
        self.capacity = capacity

        self.LB = np.min(profits[profits > 0])
        self.UB = len(self.items) * np.max(profits[profits > 0])


class KnapsackExact(Knapsack):
    """Exact weighted sum algorithm by dynamic programming over the capacity.

    Among all optimal solutions of the weighted sum scalarization, a solution whose image is
    lexicographically maximal is returned, so the image is nondominated also for weights with a
    zero entry. Requires integer item weights and capacity. Running time O(n * capacity * nr_obj).
    """

    def __init__(self, profits: np.ndarray, weights: np.ndarray, capacity: int):
        super().__init__(profits, weights, capacity)

        self._weights = np.asarray(weights)
        if not np.all(np.equal(np.mod(self._weights, 1), 0)) or int(capacity) != capacity:
            raise ValueError("KnapsackExact requires integer item weights and capacity")
        self._weights = self._weights.astype(int)
        self._profits = np.asarray(profits, dtype=float)

    @implements(WeightedSum)
    def _solve_weighted_sum(self, s: WeightedSum) -> Image:
        weights = s.weights
        n, C = len(self.items), int(self.capacity)
        values = self._profits @ weights

        # best[k, c]: lexicographically maximal (weighted value, f_1, ..., f_p) with capacity c,
        # k = 0 is the weighted value and k = 1, ..., p are the objectives
        keys = np.vstack([values[:, None].T, self._profits.T])          # (p + 1, n)
        best = np.zeros((keys.shape[0], C + 1))
        take = np.zeros((n, C + 1), dtype=bool)
        tol = 1e-9 * max(1.0, float(np.abs(values).sum()))

        for i in range(n):
            w = self._weights[i]
            if w > C:
                continue
            candidate = best[:, :C + 1 - w] + keys[:, i:i + 1]             # states c = w, ..., C
            current = best[:, w:]
            better = self._lex_greater(candidate, current, tol)
            take[i, w:] = better
            current[:, better] = candidate[:, better]

        # reconstruct the solution
        solution, c = [], C
        for i in range(n - 1, -1, -1):
            if take[i, c]:
                solution.append(i)
                c -= self._weights[i]
        image = self._profits[solution].sum(axis=0) if solution else np.zeros(self.nr_obj)
        return Image(image, solution=sorted(solution))

    @staticmethod
    def _lex_greater(a: np.ndarray, b: np.ndarray, tol: float) -> np.ndarray:
        """Columnwise lexicographic comparison a > b (first row with tolerance)."""
        greater = a[0] > b[0] + tol
        undecided = np.abs(a[0] - b[0]) <= tol
        for k in range(1, a.shape[0]):
            greater |= undecided & (a[k] > b[k])
            undecided &= a[k] == b[k]
        return greater


class KnapsackGreedy(Knapsack):
    """2-approximate weighted sum algorithm: better one of the greedy solution and the best single item.

    The upper bound on the optimal value is the optimal value of the linear relaxation (Dantzig), which is
    usually much closer to the value of the solution than the factor 2.
    """

    @implements(WeightedSum, guarantee=Guarantee.multiplicative(2))
    def _solve_weighted_sum(self, s: WeightedSum) -> ScalarizationResult:
        weights = s.weights.tolist()

        # sort items in decreasing efficiency (item_profit * weights) / item_weight, lexicographic: efficiency, then profit vector
        items = sorted((item for item in self.items if item[1] <= self.capacity), key = lambda item: (sum(item[2][dim] * weights[dim] for dim in range(self.nr_obj)) / item[1] , item[2].tolist()), reverse = True)

        if not items:
            return Image(np.zeros(self.nr_obj), solution=[])

        # linear relaxation: items in this order, the first one that does not fit is split
        upper, remaining_capacity = 0.0, self.capacity
        for item in items:
            fraction = min(1.0, remaining_capacity / item[1])
            upper += fraction * float(item[2] @ s.weights)
            remaining_capacity -= fraction * item[1]
            if fraction < 1:
                break

        # add items according to order until capacity is exhausted
        opt_sol = []
        image = [0 for _ in range(self.nr_obj)]
        current_capacity = 0
        for item in items:
            if current_capacity + item[1] <= self.capacity:
                opt_sol.append(item[0])
                for dim in range(self.nr_obj):
                    image[dim] += item[2][dim]
                current_capacity += item[1]

        ## check if a single item has higher profit
        # get best item
        best_item = items[0]
        for item in items[0:]:
            if sum(best_item[2][dim] * weights[dim] for dim in range(self.nr_obj) ) < sum(item[2][dim] * weights[dim] for dim in range(self.nr_obj) ):
                best_item = item

        #check if best item is better than greedy solution
        if sum(best_item[2][dim] * weights[dim] for dim in range(self.nr_obj) ) > sum(image[dim] * weights[dim] for dim in range(self.nr_obj) ):
            opt_sol = [best_item[0]]
            image = best_item[2]

        return ScalarizationResult(Image(np.array(image), solution=sorted(opt_sol)), upper=upper)

def get_knapsack_instance(nr_items: int, nr_obj:int, bounds = (0,1000), seed = None, method = 'uniform'):
    '''
    generates a random knapsack instance with nr_items items and nr_obj objectives.

    method: 'uniform':     independent profits, drawn from {bounds[0], ..., bounds[1]}
            'conflicting': negatively correlated profits for three objectives. With M = bounds[1], f_1 is drawn from
                           {bounds[0], ..., M}, f_2 from {0, ..., M - f_1}, and f_3 from
                           {max(0.9 M - f_1 - f_2, 0), ..., min(1.1 M - f_1 - f_2, M - f_1)}.

    The weights are drawn from {max(bounds[0], 1), ..., bounds[1]}, and the capacity is half of the total weight,
    rounded up. See Bazgan, Hugot and Vanderpooten (2009), "Implementing an Efficient FPTAS for the 0-1
    Multi-objective Knapsack Problem", EJOR 198(1), pp. 47-56.

    returns profits as np.ndarray of shape nr_items x nr_obj, weights as np.ndarray of shape nr_items, and the capacity
    '''
    if method not in ('uniform', 'conflicting'):
        raise ValueError(f"method must be 'uniform' or 'conflicting', got {method!r}")
    if method == 'conflicting' and nr_obj != 3:
        raise ValueError(f"method 'conflicting' requires three objectives, got {nr_obj}")

    rng = np.random.RandomState(seed)
    M = bounds[1]

    if method == 'uniform':
        profits = rng.randint(bounds[0], M + 1, size=[nr_items, nr_obj])
    else:
        profit1 = rng.randint(bounds[0], M + 1, size=nr_items)
        profit2 = rng.randint(0, M - profit1 + 1)
        total = profit1 + profit2
        lb = np.maximum(9 * M // 10 - total, 0)
        ub = np.minimum(11 * M // 10 - total, M - profit1)
        profit3 = rng.randint(lb, ub + 1)
        profits = np.column_stack([profit1, profit2, profit3])

    weights = rng.randint(max(bounds[0], 1), M + 1, size=nr_items)
    capacity = (int(np.sum(weights)) + 1) // 2
    return profits, weights, capacity


def read_knapsack_instance(path: str):
    profits = ""
    with open(path) as file:
        lines = file.readlines()
        capacity = int(lines[2])
        weights = np.array(ast.literal_eval(lines[-1]))

        for line in lines[3:-1]:
            profits = profits + line
        profits = np.asarray(ast.literal_eval(profits))
        return profits.T, weights, capacity

def write_knapsack_instance(profits, weights, capacity, path:str):
    with open(path,'w') as file:
        file.writelines( [str(profits.shape[1]),'\n',
                            str(profits.shape[0]),'\n',
                            str(capacity),'\n',
                            np.array2string(profits.T, separator=',',suppress_small=True,precision = 0,max_line_width = 40000000000000000000).strip(),'\n',
                            np.array2string(weights.T, separator=',',suppress_small=True,precision = 0,max_line_width = 40000000000000000000).strip(),
                            ])
