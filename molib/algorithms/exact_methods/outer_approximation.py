# -*- coding: utf-8 -*-
r"""
==========================================================================================
General Exact Methods to obtain all optimal image sets for the weighted sum scalarization.
==========================================================================================

Implementation of Outer Approximation Algorithms to compute optimal image sets for the weighted sum scalarization. More precisely,
Given a multiobjective optimization problem, these methods seek to find a set of images that contain, for each possible weight vecotrs 
$w \in \R^d_\geq$, an image $y^*$ such that$ w^\top y^* = min_{y \in Y} w^\top y.

For further information, see
H. P. Benson. "An outer approximation algorithm for generating all efficient extreme points in the outcome set of a multiple objective linear programming
problem." Journal of Global Optimization, 13(1):1-24, 1998

and 

F. Bokler and P. Mutzel. "Output-sensitive algorithms for enumerating the extreme nondominated points of multiobjective combinatorial optimization problems." 
In: Algorithms - ESA 2015, pp 288-299, 2015.

and 

M. Ehrgott, A. L ohne, and L. Shao. "A dual variant of Benson's outer approx-
imation algorithm for multiple objective linear programming."
Journal of Global Optimization, 52(4):757-778, 2012.
"""
import numpy as np
from scipy.spatial import ConvexHull
from typing import Set

from molib.core.image import Image
from molib.core.problem import Problem
from molib.core.solve import solve, warn_if_not_exact
from molib.scalarizations import WeightedSum
from molib.core.linear_programming import max_last_coordinate_in_hull


from molib.algorithms._weight_set_polyhedron import image_halfspace, initial_outer_approximation
from molib.core.kdTree import make_kd_tree,get_nearest,add_point


TOL = 1e-6

def dual_outer_approximation(problem:Problem) -> Set[Image]:
    r"""dual varaint of Benson's Outer Approximation Algorithm

    Obtain an optimal solution set by the dual variant of Benson's Outer Approxiamtion Algorithm presented in Bökler et al. [1]_. 
    
    It is assumed that the image set of the multiobjective optimziation problem is contained in the positive orthant. If weighted sum algorithm returns solution that is optimal for lexicographic variant lexmin \lambda^T F(x), F_1(x), \dots, F_k(X), the algorithm
    returns extreme supported nondominated images, only.

    Parameters
    ----------
    problem : Problem
        The instance of a mo problem for which the optimal solution set for the weighted sum scalarization should be calculated. It is required that the problem provides an exact solver 
        for ``WeightedSum``; otherwise, an InexactSolverWarning is issued and the result need not be optimal.


    Returns
    -------
    set
        Set of images (with solutions) that constitutes an optimal image set for the weighted sum scalarization. In Particular, this set contains all extreme supported nondominated images.


    Raises
    ------

    
    References
    ----------
    .. [1] F. Bokler and P. Mutzel. "Output-sensitive algorithms for enumerating the extreme nondominated points of multiobjective combinatorial optimization problems." In: Algorithms - ESA 2015, pp 288-299, 2015.
    """

    def tcheb(a, b):
            value = max([abs(a[i] - b[i]) for i in range(len(a))])
            return value

    def already_checked(next_vertex,L):
        # get nearest weights in L with respect to weighted Tchebycheff distance. If tcheb_dist <= TOL, skip vertex
        distance, _ = get_nearest(L, next_vertex[:-1], len(next_vertex)-1, lambda a,b: tcheb(a,b))

        if distance <= problem.nr_obj * TOL:
            return True
        else:
            return False

    # compute important constants

    p = problem.nr_obj
    warn_if_not_exact(problem, WeightedSum([1 for _ in range(p)]), "dual_outer_approximation")

    supported_images = set()

    y = solve(problem, WeightedSum([1 for _ in range(p)])).image
    supported_images.add(y)

    ''' initialize outer approximation with initial solution'''
    oa, v_max = initial_outer_approximation(problem, y)

    ''' main loop ''' 
    vertices = oa.intersections.tolist()

    # initialize list of investigated weights as kdTree with dimension number_criteria - 1
    L = make_kd_tree([[1/p for i in range(0, p -1)]],p-1)

    while len(vertices) > 0:
        next_vertex = vertices.pop() 
        # print(len(supported_images), next_vertex)
        
        # if next_vertex[-1] == float('inf') or next_vertex[-1] == -float('inf'):
        #     # print('skip vertex because y <= -inf')
        #     continue
        # if next_vertex[-1] >=  float('inf') and problem.type == "max":
        #     #'skip vertex because y >= inf'
        #     continue
        if next_vertex[-1] <= TOL and problem.type == "min":
            #skip vertex because it is vertex on lower boundary
            continue
        if next_vertex[-1] >= v_max - TOL and problem.type == "max":
            # skip vertex becaues it is vertex aon upper boundary
            # print('skip vertex because its upper boundary vertex')
            continue

        # correct vertice
        for i in range(len(next_vertex)-1):
            if next_vertex[i] < 0 +  TOL:
                next_vertex[i] = 0
            elif next_vertex[i] > 1 - TOL:
                next_vertex[i] = 1

        if already_checked(next_vertex,L):
            # print('skip vertex because its already checked')
            continue

        # solve weighted sum
        # print('solve weighted sum')
                # last weight; clip to zero to avoid negative weights due to rounding
        last_entry = 1 - sum(i for i in next_vertex[:-1])
        if last_entry < TOL:
            last_entry = 0
        obj_values = solve(problem, WeightedSum(next_vertex[:-1] + [last_entry])).image
        supported_images.add(obj_values)
        add_point(L,next_vertex[:-1],p-1)
        # L.append(next_vertex[:-1])

        
        if abs( sum( obj_values[i]*next_vertex[i] for i in range(len(obj_values)-1)) + (1 - sum(j for j in next_vertex[:-1])) * obj_values[-1] - next_vertex[-1]) < TOL:
            # print('weighted sum has same objective than current vertice, skip')
            continue
        
        # add halfspace to outer approximation
        oa.add_halfspaces(np.array([image_halfspace(problem, obj_values)]))
        vertices = oa.intersections.tolist() # better routine needed to avoid redundant tests!!!

    oa.close()
    return supported_images


def dual_outer_approximation_double_description(problem:Problem) -> Set[Image]:
    r"""double description variant of dual varaint of Benson's Outer Approximation Algorithm

    Obtain an optimal solution set by the dual variant of Benson's Outer Approxiamtion Algorithm presented in Bökler et al. [1]_. 
    
    It is assumed that the image set of the multiobjective optimziation problem is contained in the positive orthant. If weighted sum algorithm returns solution that is optimal for lexicographic variant lexmin \lambda^T F(x), F_1(x), \dots, F_k(X), the algorithm
    returns extreme supported nondominated images, only.

    Parameters
    ----------
    problem : Problem
        The instance of a mo problem for which the optimal solution set for the weighted sum scalarization should be calculated. It is required that the problem provides an exact solver 
        for ``WeightedSum``; otherwise, an InexactSolverWarning is issued and the result need not be optimal.


    Returns
    -------
    set
        Set of images (with solutions) that constitutes an optimal image set for the weighted sum scalarization. In Particular, this set contains all extreme supported nondominated images.


    Raises
    ------

    
    References
    ----------
    .. [1] F. Bokler and P. Mutzel. "Output-sensitive algorithms for enumerating the extreme nondominated points of multiobjective combinatorial optimization problems." In: Algorithms - ESA 2015, pp 288-299, 2015.
    """
    
    def tcheb(a, b):
            value = max([abs(a[i] - b[i]) for i in range(len(a))])
            return value

    def already_checked(next_vertex,L):
        # get nearest weights in L with respect to weighted Tchebycheff distance. If tcheb_dist <= TOL, skip vertex
        distance, _ = get_nearest(L, next_vertex[:-1], len(next_vertex)-1, lambda a,b: tcheb(a,b))

        if distance <= problem.nr_obj * TOL:
            return True
        else:
            return False
        
    def distanzConvexHull(points, point):
        # points: np.array of dimension (nr_point, nr_criteria)
        # point: np.array of dimension [nr_criteria,]
        # output: maximum (minimum for maximization problems) of the last coordinate over
        # conv(points) with the remaining coordinates fixed to point[:-1], or None if there is no
        # such point (linear program, scipy/HiGHS)
        prefix = np.asarray(point, dtype=float)[:-1]
        if problem.type == "min":
            return max_last_coordinate_in_hull(points, prefix)
        value = max_last_coordinate_in_hull(np.c_[points[:, :-1], -points[:, -1]], prefix)
        return None if value is None else -value

    # compute important constants

    p = problem.nr_obj
    warn_if_not_exact(problem, WeightedSum([1 for _ in range(p)]), "dual_outer_approximation_double_description")

    supported_images = set()

    y = solve(problem, WeightedSum([1 for _ in range(p)])).image
    supported_images.add(y)

    ''' initialize outer approximation with initial solution'''
    outer_approximation, v_max = initial_outer_approximation(problem, y)

    ''' initalize inner approximation with initial solution -> syipy.spatial class ConvexHull to reduce number of points given to lp solver'''

    if problem.type == "min":
        # add extreme points of weight set
        I = [ [0 for _ in range(p)] ]
        for i in range(p -1):
            I.append( [0 for _ in range(i)] + [1] + [0 for _ in range(i+1, p-1)] + [0] )
        
    elif problem.type == "max":
        I = [ [0 for _ in range(p - 1)] + [v_max] ]
        for i in range(p -1):
            I.append( [0 for _ in range(i)] + [1] + [0 for _ in range(i+1, p-1)] + [v_max] )

    # add point implied by found image y
    I.append([  1/p for _ in range(p -1) ] +  [sum(i for i in y)/( p)] )
    
    inner_approximation = ConvexHull(I, incremental=True)


    ''' main loop ''' 
    # get extreme points of outer_approximation as list
    vertices = outer_approximation.intersections.tolist()

    # initialize list of investigated weights as kdTree with dimension number_criteria - 1
    L = make_kd_tree([[1/p for i in range(0, p -1)]],p-1)

    while len(vertices) > 0: 
        next_vertex = vertices.pop()

        if next_vertex[-1] < TOL and problem.type == "min":
            continue
        if next_vertex[-1] > v_max - TOL and problem.type == "max":
            continue
        
        # correct vertice
        for i in range(len(next_vertex)-1):
            if next_vertex[i] < 0:
                next_vertex[i] = 0
            elif next_vertex[i] > 1:
                next_vertex[i] = 1

        if already_checked(next_vertex,L):
            continue

        # check distance to inner approximation
        distance = distanzConvexHull(inner_approximation.points[inner_approximation.vertices] ,  np.array(next_vertex))
        
        if distance is not None and abs(distance - next_vertex[-1]) < TOL:
            #approximation error is alrady achive a vertice -> go to next vertice
            continue

        #solve routine and update outer and inner approximation
        # get new objectives
        # last weight; clip to zero to avoid negative weights due to rounding
        last_entry = 1 - sum(i for i in next_vertex[:-1])
        if last_entry < TOL:
            last_entry = 0
        obj_values = solve(problem, WeightedSum(next_vertex[:-1] + [last_entry])).image

        add_point(L,next_vertex[:-1],p-1)

        supported_images.add(obj_values)

        if abs( sum( obj_values[i] *next_vertex[i] for i in range(len(obj_values)-1)) + (1 - sum(j for j in next_vertex[:-1])) * obj_values[-1] - next_vertex[-1]) < TOL:
            continue
        
        # build halfspace and add it to outer_approximation
        outer_approximation.add_halfspaces(np.array([image_halfspace(problem, obj_values)]))
        vertices = outer_approximation.intersections.tolist() # better routine needed to avoid redundant tests!!!

        # update inner_approximation
        inner_approximation.add_points(   [[ i for i in next_vertex[:-1]] + [  sum(next_vertex[i]*obj_values[i] for i in range(len(obj_values)-1)) + (1 - sum(i for i in next_vertex[:-1]))*obj_values[-1]   ] ])

    outer_approximation.close()
    inner_approximation.close()
    return supported_images
