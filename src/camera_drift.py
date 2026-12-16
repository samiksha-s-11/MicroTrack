"""Estimate small translations relative to the first frame of this fixed view."""

import cv2
import numpy as np


# Reference rectangles in the supplied 1280x720 clip: sign, facade, lamp post.
LANDMARKS = ((35, 190, 175, 265), (310, 15, 405, 88), (1150, 175, 1230, 265))


class CameraDrift:
    def __init__(self, reference, landmarks=LANDMARKS, radius=12, min_score=.75):
        self.shape = reference.shape
        self.radius = radius
        self.min_score = min_score
        self.templates = []
        height, width = self.shape[:2]
        if radius < 1 or len(landmarks) < 2 or not 0 < min_score <= 1:
            raise ValueError("Need two or more landmarks, positive radius and valid correlation")
        gray = cv2.cvtColor(reference, cv2.COLOR_BGR2GRAY)
        for x, y, right, bottom in landmarks:
            if not (radius <= x < right <= width-radius and radius <= y < bottom <= height-radius):
                raise ValueError("Landmark search extends outside the reference frame")
            patch = gray[y:bottom, x:right]
            if patch.std() < 3:
                raise ValueError("Landmark lacks texture")
            self.templates.append(((x, y, right, bottom), patch.copy()))

    def offsets(self, frame):
        """Return reliable per-landmark offsets in pixels, for diagnostics."""
        if frame.shape != self.shape:
            raise ValueError("Reference and frame shapes differ")
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        r = self.radius
        shifts = []
        for (x, y, right, bottom), patch in self.templates:
            search = gray[y-r:bottom+r, x-r:right+r]
            response = cv2.matchTemplate(search, patch, cv2.TM_CCOEFF_NORMED)
            _, score, _, (u, v) = cv2.minMaxLoc(response)
            # Reject boundary peaks because the true translation may be larger.
            if score >= self.min_score and 0 < u < 2*r and 0 < v < 2*r:
                shifts.append((u-r, v-r))
        return shifts

    def estimate(self, frame):
        """Current minus reference translation, or None without consensus."""
        shifts = self.offsets(frame)
        required = len(self.templates) // 2 + 1
        if len(shifts) < required:
            return None
        centre = np.median(shifts, axis=0)
        close = np.max(np.abs(np.asarray(shifts) - centre), axis=1) <= 2
        if close.sum() < required:
            return None
        return np.median(np.asarray(shifts)[close], axis=0)
