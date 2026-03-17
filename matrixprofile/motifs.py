# -*- coding: utf-8 -*-
from __future__ import absolute_import
from __future__ import division
from __future__ import print_function
from __future__ import unicode_literals

range = getattr(__builtins__, 'xrange', range)
# end of py2 compatability boilerplate

from . import distanceProfile
import numpy as np


def motifs(ts, mp, max_motifs=3, radius=2, n_neighbors=None, ex_zone=None):
    """
    Computes the top k motifs from a matrix profile

    Parameters
    ----------
    ts: time series to used to calculate mp
    mp: tuple, (matrix profile numpy array, matrix profile indices)
    max_motifs: the maximum number of motifs to discover
    ex_zone: the number of samples to exclude and set to Inf on either side of a found motifs
        defaults to m/2

    Returns tuple (motifs, distances)
    motifs: a list of lists of indexes representing the motif starting locations.
    distances: list of minimum distances for each motif
    """
    matrix_profile, profile_indices = mp
    
    # Calculate subsequence length m
    # matrix_profile length = ts length - m + 1, so m = ts length - matrix_profile length + 1
    m = len(ts) - len(matrix_profile) + 1
    
    # Default ex_zone to m/2 if not provided
    if ex_zone is None:
        ex_zone = m // 2
    
    # Create a copy of the matrix profile to modify (so we don't affect the original)
    prof = matrix_profile.copy()
    
    motifs_list = []
    distances_list = []
    
    for i in range(max_motifs):
        # Find the index of the minimum value in the current matrix profile
        min_idx = np.argmin(prof)
        min_dist = prof[min_idx]
        
        # If the minimum is infinity, we can't find more motifs
        if np.isinf(min_dist):
            break
        
        # Get the neighbor index from the matrix profile indices
        neighbor_idx = profile_indices[min_idx]
        
        # Add the motif pair to our results
        motifs_list.append([min_idx, neighbor_idx])
        distances_list.append(min_dist)
        
        # Apply exclusion zone around both indices to prevent overlapping motifs
        _applyExclusionZone(prof, min_idx, ex_zone)
        _applyExclusionZone(prof, neighbor_idx, ex_zone)
    
    return motifs_list, distances_list


def _applyExclusionZone(prof, idx, zone):
    start = int(max(0, idx - zone))
    end = int(idx + zone + 1)
    prof[start:end] = np.inf
