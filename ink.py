import cv2
import numpy as np


def flatten_background(gray: np.ndarray) -> np.ndarray:
    """
    Grayscale board image with the background flattened to ~255, so ink and shadows can be
    thresholded relative to local paper brightness. Handles chalk-on-dark boards by inverting them.
    """
    if np.median(gray) < 110:
        gray = 255 - gray

    # Divide by a heavily blurred copy to flatten the background. The blur is done on a quarter-size
    # copy: it looks the same at this strength and is many times faster
    h, w = gray.shape
    small = cv2.resize(gray, (max(1, w // 4), max(1, h // 4)), interpolation=cv2.INTER_AREA)
    blurred = cv2.GaussianBlur(small, (0, 0), sigmaX=max(gray.shape) / 120)
    background = cv2.resize(blurred, (w, h), interpolation=cv2.INTER_LINEAR)
    return cv2.divide(gray, background, scale=255)


def ink_mask(gray: np.ndarray, threshold: int = 170) -> np.ndarray:
    """
    Binary mask (255 = ink), robust to uneven lighting, exposure flicker and chalk-on-dark boards.
    A pixel counts as ink if it is darker than `threshold` (0-255) relative to its local background.
    """
    return np.where(flatten_background(gray) < threshold, 255, 0).astype(np.uint8)
