"""Per-ID state. History contains measurements only, never extrapolations."""

from collections import deque
from enum import Enum

from .kalman_filter import KalmanFilter


class State(str, Enum):
    TENTATIVE = "tentative"
    CONFIRMED = "confirmed"
    LOST = "lost"
    DELETED = "deleted"


class Track:
    def __init__(self, track_id, detection, now, config):
        self.id = track_id
        self.config = config
        self.filter = KalmanFilter(detection.xyxy)
        self.predicted_box = self.filter.xyxy
        self.age = 1
        self.hits = self.misses = self.streak = 0
        self.state = State.TENTATIVE
        self.history = deque(maxlen=64)
        self.observe(detection, now)

    @property
    def xyxy(self):
        return self.filter.xyxy

    def predict(self, dt):
        self.filter.predict(dt)
        self.predicted_box = self.filter.xyxy
        self.age += 1

    def observe(self, detection, now):
        if self.hits:
            self.filter.update(detection.xyxy)
        self.last = detection
        self.last_seen = now
        self.history.append((now, detection))
        self.hits += 1
        self.streak += 1
        self.misses = 0
        if self.state == State.LOST or self.streak >= self.config.confirm_hits:
            self.state = State.CONFIRMED

    def miss(self):
        self.misses += 1
        self.streak = 0
        if self.state == State.TENTATIVE:
            if self.misses > self.config.tentative_misses:
                self.state = State.DELETED
        elif self.misses > self.config.max_misses:
            self.state = State.DELETED
        else:
            self.state = State.LOST
