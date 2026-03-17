# -*- coding: utf-8 -*-
from __future__ import absolute_import
from __future__ import division
from __future__ import print_function
from __future__ import unicode_literals

range = getattr(__builtins__, 'xrange', range)
# end of py2 compatability boilerplate

import sys
import numpy as np

def discords(mp, ex_zone, k=3):
    """
    Computes the top k discords from a matrix profile

    Parameters
    ----------
    mp: matrix profile numpy array
    k: the number of discords to discover
    ex_zone: the number of samples to exclude and set to Inf on either side of a found discord

    Returns a list of indexes represent the discord starting locations. MaxInt indicates there
    were no more discords that could be found due to too many exclusions or profile being too
    small. Discord start indices are sorted by highest matrix profile value.
    """
    # Make a copy to avoid modifying the original matrix profile
    mp_copy = mp.copy().astype(float)
    
    n = len(mp_copy)
    result = []
    
    for _ in range(k):
        # Find the index of the maximum value
        max_idx = np.argmax(mp_copy)
        max_val = mp_copy[max_idx]
        
        # Check if we have a valid discord (not -inf or inf)
        if np.isinf(max_val) or max_val == -np.inf:
            # No more valid discords, add MaxInt
            result.append(sys.maxsize)
        else:
            result.append(int(max_idx))
            
            # Set the exclusion zone to -inf on either side of the found discord
            start = max(0, max_idx - ex_zone)
            end = min(n, max_idx + ex_zone + 1)
            mp_copy[start:end] = -np.inf
    
    return result
