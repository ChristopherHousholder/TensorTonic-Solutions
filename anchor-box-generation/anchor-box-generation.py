import numpy as np

def generate_anchors(feature_size: int, image_size: float, scales: list[float], aspect_ratios: list[float]) -> list[list[float]]:
    """
    Returns a list of [x1, y1, x2, y2] anchor boxes.
    """

    stride = image_size/feature_size
    
    cx, cy = [], []
    anchors = []

    for i in range(0,feature_size):
        for j in range(0,feature_size):
            cx = (j + 0.5) * stride
            cy = (i + 0.5) * stride

            for _ in scales:
                for __ in aspect_ratios:
                    w = _*(__)**(1/2)
                    h = _/((__)**(1/2))

                    
                    anchors.append([cx - w/2, cy - h/2, cx + w/2, cy + h/2])

    return anchors
    
    pass