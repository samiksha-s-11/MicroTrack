"""Constant-velocity box filter. Positions in pixels, time in seconds."""

import numpy as np


def measurement(box):
    x1, y1, x2, y2 = box
    if not np.isfinite(box).all() or x2 <= x1 or y2 <= y1:
        raise ValueError("Expected a finite positive-area xyxy box")
    return np.array([(x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1])


class KalmanFilter:
    # Detections measure centre and dimensions, never velocity directly.
    H = np.eye(6)[[0, 1, 4, 5]]
    R = np.diag([3., 3., 5., 5.]) ** 2

    def __init__(self, box):
        cx, cy, width, height = measurement(box)
        self.x = np.array([cx, cy, 0., 0., width, height])
        # Broad initial velocity uncertainty lets the second hit establish motion.
        self.P = np.diag([3., 3., 150., 150., 5., 5.]) ** 2

    @property
    def xyxy(self):
        x, y, _, _, w, h = self.x
        return (x - w / 2, y - h / 2, x + w / 2, y + h / 2)

    def predict(self, dt):
        if not np.isfinite(dt) or dt <= 0:
            raise ValueError("Time step must be finite and positive")
        F = np.eye(6)
        F[0, 2] = F[1, 3] = dt
        # Independent acceleration disturbances (120 px/s²) per interval.
        G = np.zeros((6, 2))
        G[0, 0] = G[1, 1] = dt ** 2 / 2
        G[2, 0] = G[3, 1] = dt
        Q = 120. ** 2 * (G @ G.T)
        Q[4, 4] = Q[5, 5] = 90 * dt  # size random walk under perspective
        self.x = F @ self.x
        self.P = F @ self.P @ F.T + Q

    def update(self, box):
        residual = measurement(box) - self.H @ self.x
        S = self.H @ self.P @ self.H.T + self.R
        K = np.linalg.solve(S, self.H @ self.P).T
        self.x += K @ residual
        # Joseph form limits roundoff error in the posterior covariance.
        A = np.eye(6) - K @ self.H
        self.P = A @ self.P @ A.T + K @ self.R @ K.T
