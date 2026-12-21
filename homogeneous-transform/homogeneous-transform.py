import numpy as np

def apply_homogeneous_transform(T: list, points: list) -> np.ndarray:
    """
    Returns transformed points with shape (3,) or (N, 3).
    """
    T, points = np.array(T), np.array(points)

    is_1d = points.ndim == 1
    if is_1d:
        points = points[np.newaxis, :]

    ones = np.ones((points.shape[0], 1))
    points = np.hstack([points, ones])

    points = (points @ T.T)[:, :3]

    return points[0] if is_1d else points
    
    pass