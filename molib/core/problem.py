# -*- coding: utf-8 -*-
import numpy as np
from .image import *

class Problem:
    """Base class of all multiobjective optimization problems.

    A problem class holds the data of an instance and the bounds ``LB`` and ``UB`` on the entries of its
    images. Solvers for scalarizations are methods that are registered with the decorator
    ``molib.core.solve.implements``. The base class provides no solvers.
    """
    def __init__(self, type, nr_obj):
        '''
        Parameters
        ----------
        type:   str
            "min" or "max: it is assumed that all objectives are of the same type
        nr_obj:  int
            number of objectives
        '''
        self.type = type
        self.nr_obj = nr_obj

        self._ideal_point, self._nadir_point = None, None # np.array(), np.array()

        
    def print(self):
        print() 

    def get_bounds(self):
        """Return (LB, UB) as vectors of length nr_obj, or raise if they are not set."""
        LB = getattr(self, "LB", None)
        UB = getattr(self, "UB", None)
        if LB is None or UB is None:
            raise AttributeError("The problem does not provide the attributes LB and UB")
        LB = np.broadcast_to(np.asarray(LB, dtype=float), (self.nr_obj,)).copy()
        UB = np.broadcast_to(np.asarray(UB, dtype=float), (self.nr_obj,)).copy()
        return LB, UB

    def get_positive_bounds(self):
        """Return (min_i LB_i, max_i UB_i) as floats, or raise a ValueError if the lower bound is not
        positive. Multiplicative approximation algorithms require positive images."""
        LB, UB = self.get_bounds()
        LB, UB = float(np.min(LB)), float(np.max(UB))
        if LB <= 0:
            raise ValueError(f"a positive lower bound LB on all entries of the images is required, got {LB}")
        return LB, UB
