# -*- coding: utf-8 -*-
from __future__ import absolute_import
from __future__ import division
from __future__ import print_function
from __future__ import unicode_literals

range = getattr(__builtins__, 'xrange', range)
# end of py2 compatability boilerplate

from .utils import *
import numpy as np

def naiveDistanceProfile(tsA,idx,m,tsB = None):
    """
    Returns the distance profile of a query within tsA against the time series tsB using the naive all-pairs comparison.

    Parameters
    ----------
    tsA: Time series containing the query for which to calculate the distance profile.
    idx: Starting location of the query within tsA
    m: Length of query.
    tsB: Time series to compare the query against. Note that, if no value is provided, tsB = tsA by default.
    """

    selfJoin = False
    if tsB is None:
        selfJoin = True
        tsB = tsA

    query = tsA[idx: (idx+m)]
    distanceProfile = []
    n = len(tsB)

    for i in range(n-m+1):
        distanceProfile.append(zNormalizeEuclidian(query,tsB[i:i+m]))

    dp = np.array(distanceProfile)

    if selfJoin:
        trivialMatchRange = (int(max(0,idx - np.round(m/2,0))),int(min(idx + np.round(m/2+1,0),n)))

        dp[trivialMatchRange[0]: trivialMatchRange[1]] = np.inf

    return (dp,np.full(n-m+1,idx,dtype=float))


def massDistanceProfile(tsA,idx,m,tsB = None):
    """
    Returns the distance profile of a query within tsA against the time series tsB using the more efficient MASS comparison.

    Parameters
    ----------
    tsA: Time series containing the query for which to calculate the distance profile.
    idx: Starting location of the query within tsA
    m: Length of query.
    tsB: Time series to compare the query against. Note that, if no value is provided, tsB = tsA by default.
    """

    selfJoin = False
    if tsB is None:
        selfJoin = True
        tsB = tsA

    query = tsA[idx:(idx+m)]
    n = len(tsB)
    distanceProfile = np.real(np.sqrt(mass(query,tsB).astype(complex)))
    if selfJoin:
        trivialMatchRange = (int(max(0,idx - np.round(m/2,0))),int(min(idx + np.round(m/2+1,0),n)))
        distanceProfile[trivialMatchRange[0]:trivialMatchRange[1]] = np.inf

    #Both the distance profile and corresponding matrix profile index (which should just have the current index)
    return (distanceProfile,np.full(n-m+1,idx,dtype=float))

def mass_distance_profile_parallel(indices, tsA=None, tsB=None, m=None):
    """
    Computes distance profiles for the given indices either via self join or similarity search.

    Parameters
    ----------
    indices: Array of indices to compute distance profile for.
    tsA: Time series containing the query for which to calculate the distance profile.
    tsB: Time series to compare the query against. Note that, for the time being, only tsB = tsA is allowed
    m: Length of query.
    """
    distance_profiles = []

    for index in indices:
        distance_profiles.append(massDistanceProfile(tsA, index, m, tsB=tsB))

    return distance_profiles


def STOMPDistanceProfile(tsA, idx, m, tsB, dot_first, dp, mean, std):
    """
    Returns the distance profile of a query within tsA against the time series tsB using the even more efficient iterative STOMP calculation. Note that the method requires a pre-calculated 'initial' sliding dot product.

    Parameters
    ----------
    tsA: Time series containing the query for which to calculate the distance profile.
    idx: Starting location of the query within tsA
    m: Length of query.
    tsB: Time series to compare the query against. Note that, for the time being, only tsB = tsA is allowed
    dot_first: The 'initial' sliding dot product, or QT(1,1) in Zhu et.al
    dp: The dot product between tsA and the query starting at index m-1
    mean: Array containing the mean of every subsequence of length m in tsA (moving window)
    std: Array containing the mean of every subsequence of length m in tsA (moving window)
    """
    n = len(tsB)
    query = tsA[idx:idx+m]
    mean_query = mean[idx]
    std_query = std[idx]
    
    # Compute the distance profile
    distanceProfile = np.zeros(n - m + 1)
    
    # Initial dot product for idx
    dot_product = dot_first[idx]
    
    for j in range(n - m + 1):
        # Compute normalized distance
        if std_query > 0 and std[j] > 0:
            # Normalized dot product
            norm_dot = (dot_product - m * mean_query * mean[j]) / (m * std_query * std[j])
            # Clamp to avoid numerical issues with arccos
            norm_dot = min(1.0, max(-1.0, norm_dot))
            distanceProfile[j] = np.sqrt(2 * m * (1 - norm_dot))
        else:
            distanceProfile[j] = np.inf
        
        # Update dot product for next position using STOMP recurrence
        if j < n - m:
            dot_product = dp[j] - tsA[idx + m - 1] * tsB[j + m - 1] + tsA[idx + m - 1] * tsB[j]
    
    # Handle self-join: exclude trivial matches
    if tsB is tsA:
        trivialMatchRange = (int(max(0, idx - np.round(m / 2, 0))), int(min(idx + np.round(m / 2 + 1, 0), n)))
        distanceProfile[trivialMatchRange[0]:trivialMatchRange[1]] = np.inf
    
    return (distanceProfile, np.full(n - m + 1, idx, dtype=float))

if __name__ == "__main__":
    import doctest
    doctest.method()
