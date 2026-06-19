import numpy as np
from scipy.special import comb
import torch

def bernstein_poly(i, n, t):
    """ The Bernstein polynomial of n, i as a function of t """
    return comb(n, i) * (t**(n-i)) * (1-t)**i

def fit_bezier(points, n_points=4):
    """
    Fits a Bezier curve to a set of points.
    points: [N, 2] array of polygon edge coordinates
    """
    N = len(points)
    t = np.linspace(0, 1, N)
    
    # Polynomial matrix
    A = np.zeros((N, n_points))
    for i in range(n_points):
        A[:, i] = bernstein_poly(i, n_points-1, t)
    
    # Solve for control points using least squares
    control_points, _, _, _ = np.linalg.lstsq(A, points, rcond=None)
    return control_points

def polygon_to_bezier(polygon):
    """
    Splits a polygon into top and bottom halves and fits Bezier curves.
    polygon: List of (x, y) coordinates
    """
    # 1. Sort points by X-coordinate to find the flow
    polygon = np.array(polygon)
    # Split polygon into top and bottom (assuming points are ordered around the edge)
    half = len(polygon) // 2
    top_half = polygon[:half]
    bottom_half = polygon[half:][::-1] # Reverse to align direction with top
    
    p_top = fit_bezier(top_half)
    p_bottom = fit_bezier(bottom_half)
    
    # Combine into the 8-point format [8, 2]
    return np.concatenate([p_top, p_bottom], axis=0)

# Example usage with your LMDB data
# poly_points = [(10, 20), (50, 25), (100, 20), (100, 50), (50, 55), (10, 50)]
# bezier_8 = polygon_to_bezier(poly_points)