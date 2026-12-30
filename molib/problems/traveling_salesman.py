"""Symmetric metric traveling salesman problem with approximate weighted sum algorithms."""
from molib.core import Guarantee, Image, Problem, ScalarizationResult, implements
from molib.scalarizations import WeightedSum
import numpy as np
import itertools
import networkx as nx
from collections import deque,defaultdict

def _minimum_spanning_tree(A: np.ndarray) -> list:
    """Edges (i, j) with i < j of a minimum spanning tree for the symmetric cost matrix A, sorted by
    increasing costs (algorithm of Kruskal)."""
    n = len(A)
    edges = sorted(itertools.combinations(range(n), 2), key=lambda edge: A[edge])
    parent = list(range(n))         # union-find structure

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    tree = []
    for i, j in edges:
        root_i, root_j = find(i), find(j)
        if root_i != root_j:
            parent[root_i] = root_j
            tree.append((i, j))
            if len(tree) == n - 1:
                break
    return tree


def _tour_lower_bound(A: np.ndarray, tree: list) -> float:
    """Lower bound on the costs of all tours, given a minimum spanning tree for the cost matrix A.

    A tour without its most expensive edge is a spanning tree, and this edge costs at least the n-th
    part of the tour. Hence, a tour costs at least n / (n - 1) times the minimum spanning tree.
    """
    n = len(A)
    return float(sum(A[edge] for edge in tree)) * n / (n - 1)


class TravelingSalesman(Problem):
    def __init__(self, C: np.ndarray):
        '''
        C : ndarray of shape nr_cities x nr_cities x nr_obj specifying the distance matrices
        '''
        super().__init__("min", C.shape[2])

        self.C = C
        self.LB = np.min(self.C[self.C > 0])
        self.UB = C.shape[0] * np.max(self.C[self.C > 0])


class TravelingSalesmanDoubleTree(TravelingSalesman):
    @implements(WeightedSum, guarantee=Guarantee.multiplicative(2))
    def _solve_weighted_sum(self, s: WeightedSum) -> ScalarizationResult:
        weights = s.weights

        A = np.matmul(self.C, weights)

        # minimum spanning tree
        T = _minimum_spanning_tree(A)
        lower = _tour_lower_bound(A, T)

        # adjacency lists of the tree
        adjacency = defaultdict(list)
        for [u,v] in T:
            adjacency[u].append(v)
            adjacency[v].append(u)

        # depth-first search
        T = [0]
        image = np.zeros(self.C.shape[2])

        Q = deque(adjacency[0])
        adjacency.pop(0)
        while not len(Q) == 0:
            u = Q.pop()
            if u in adjacency:
                image = image + self.C[T[-1],u,:]

                T.append(u)

                Q.extend(adjacency[u])
                adjacency.pop(u)

        # close the tour
        image = image + self.C[T[-1],0,:]
        T.append(0)

        return ScalarizationResult(Image(image, solution = T), lower=lower)


class TravelingSalesmanRefinedDoubleTree(TravelingSalesman):
    @implements(WeightedSum, guarantee=Guarantee.multiplicative(2))
    def _solve_weighted_sum(self, s: WeightedSum) -> ScalarizationResult:
        weights = s.weights

        A = np.matmul(self.C, weights)

        # minimum spanning tree
        T = _minimum_spanning_tree(A)
        lower = _tour_lower_bound(A, T)

        # adjacency lists of the tree
        adjacency = defaultdict(list)
        for [u,v] in T:
            adjacency[u].append(v)
            adjacency[v].append(u)

        # the edges of T are sorted by increasing costs, so every list adjacency[u] is sorted by the costs of (u, v)

        # depth-first search; from every city except the first one, the nearest neighbor is visited first
        T = [0]
        image = np.zeros(self.C.shape[2])

        Q = deque(sorted(adjacency[0], key = lambda v:A[0,v]))

        adjacency.pop(0)
        while not len(Q) == 0:
            u = Q.pop()
            if u in adjacency:
                # add u to the tour and push its neighbors, the nearest one last
                image = image + self.C[T[-1],u,:]

                adjacency[u].reverse()
                Q.extend(adjacency[u])
                T.append(u)
                # remove u from dict to mark that u is already visited
                adjacency.pop(u)

        # close the tour
        image = image + self.C[T[-1],0,:]
        T.append(0)

        return ScalarizationResult(Image(image, solution = T), lower=lower)


class TravelingSalesmanChristofides(TravelingSalesman):
    def __init__(self, C):
        super().__init__(C)

        self.G = nx.Graph()


        for i,j in itertools.combinations(range(self.C.shape[0]),2):
            self.G.add_edge(i,j,costs = C[i,j,:])


    @implements(WeightedSum, guarantee=Guarantee.multiplicative(1.5))
    def _solve_weighted_sum(self, s: WeightedSum) -> ScalarizationResult:
        weights = s.weights
        for i,j in self.G.edges:
            self.G[i][j]['weight'] = np.matmul(self.G[i][j]['costs'],weights)


        tour = nx.algorithms.approximation.christofides(self.G)

        image = [0 for _ in range(self.nr_obj)]
        for i in range(len(tour) -1) :
            for dim in range(self.nr_obj):
                image[dim] += self.C[tour[i],tour[i+1],dim]

        # the better one of the bounds given by the minimum spanning tree and by the factor 1.5
        A = np.matmul(self.C, weights)
        lower = max(_tour_lower_bound(A, _minimum_spanning_tree(A)), float(np.dot(image, weights)) / 1.5)
        return ScalarizationResult(Image(image, solution = tour), lower=lower)

class TravelingSalesmanSpanningTree(TravelingSalesman):
    """Minimum spanning trees instead of tours; its images are lower bounds for the images of tours."""

    @implements(WeightedSum)
    def _solve_weighted_sum(self, s: WeightedSum) -> Image:
        weights = s.weights

        A = np.matmul(self.C, weights)

        # minimum spanning tree
        T = _minimum_spanning_tree(A)


        # image of the tree
        image = [0 for _ in range(self.nr_obj)]
        for i,j in T:
            for dim in range(self.nr_obj):
                image[dim] += self.C[i,j,dim]

        image = Image(image, solution = T)
        return image


def get_traveling_salesman_instance(nr_cities: int, nr_obj:int, bounds = (0,3163), seed = None) -> np.ndarray:
    '''
    generates an instance of a traveling salesman problem with nr_cities cities and nr_obj objectives.
    This is done by drawing randomly p locations in the rectangle bounds x bounds of the cities, and taking the Euclidean distances between two cities as cost vectors.
    Hence, this method yields an instance that satisfies objective-wise the triangle inequality.

    returns distance matrix as np.ndarray of shape nr_cities x nr_cities x nr_obj
            locations as np.ndarray of shape nr_cities x 2
    '''

    rng = np.random.RandomState(seed)
    locations = rng.randint(bounds[0],bounds[1] + 1, size = [nr_cities,2,nr_obj])
    C = np.zeros([nr_cities,nr_cities,nr_obj])

    for i,j in itertools.combinations(range(nr_cities),2):
        #calculate eucl_dist
        eucl_dist = np.sqrt(np.sum(np.square(locations[i][:][:]-locations[j][:][:]),0))

        # store in matrix C
        C[i,j,:] = eucl_dist
        C[j,i,:] = eucl_dist

    return C,locations[:,:,0]

def write_traveling_salesman_instance(path:str, C):
    with open(path,"w") as file:
        for i,j in itertools.combinations(range(C.shape[0]),2):
            file.write(str(i) + " " + str(j) + " ")
            file.write(np.array2string(C[i,j,:])[1:-1])
            file.write('\n')


def read_traveling_salesman_instance(path:str):
    dist = {}
    n = 0
    with open(path) as file:
        lines = file.readlines()
        for line in lines:
            line = line.replace('[','').replace(']','').replace(',','').replace('\n','')
            line = line.split()
            array = [ float(nr) for nr in line[2:] ]
            nr_obj = len(array)
            dist[int(line[0]),int(line[1])] = np.array(array)

            if int(line[0]) > n:
                n = int(line[0])


    n = n + 2

    C = np.zeros([n,n,nr_obj])

    for key, value in dist.items():
        C[key[0],key[1],:] = value
        C[key[1],key[0],:] = value
    return C
