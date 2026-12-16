"""Classify observed tracks without modifying association or track lifetime."""

from dataclasses import dataclass
from enum import Enum

import numpy as np

from .track import State


class Motion(str, Enum):
    UNCERTAIN = "uncertain"
    STATIONARY = "stationary"
    MOVING = "moving"
    PAUSED = "paused"


@dataclass(frozen=True)
class MotionConfig:
    min_confidence: float = .25
    min_samples: int = 6
    min_duration: float = .5
    short_window: float = 1.
    long_window: float = 5.
    displacement: float = 6.
    crawl_displacement: float = 3.
    crawl_duration: float = 4.
    jitter_radius: float = 3.
    stationary_duration: float = 4.5
    stop_grace: float = 1.5
    max_gap: float = 1.

    def __post_init__(self):
        if (not all(np.isfinite(v) for v in vars(self).values())
                or type(self.min_samples) is not int or self.min_samples < 6
                or not 0 <= self.min_confidence <= 1
                or not 0 < self.min_duration <= self.short_window <= self.long_window
                or not self.min_duration <= self.stationary_duration <= self.long_window
                or not 0 < self.crawl_displacement <= self.displacement
                or not self.min_duration <= self.crawl_duration <= self.long_window
                or not 0 <= self.jitter_radius < self.displacement
                or self.stop_grace < 0 or self.max_gap <= 0):
            raise ValueError("Invalid movement thresholds or observation windows")


class MotionVerifier:
    """Use one instance per tracker. Update after every tracker step, even on misses."""

    def __init__(self, config=MotionConfig()):
        self.cfg = config
        self._offsets = {}
        self._last_motion = {}
        self._time = None

    def update(self, tracks, now, offset):
        """Pass tracker.tracks, timestamp in seconds, and current reference shift.

        None means unknown camera shift. Use (0, 0) only for stabilized input.
        Return decisions for confirmed, currently observed tracks only.
        """
        if not np.isfinite(now) or (self._time is not None and now <= self._time):
            raise ValueError("Expected increasing timestamps in seconds")
        if offset is not None:
            offset = np.array(offset, dtype=float)
            if offset.shape != (2,) or not np.isfinite(offset).all():
                raise ValueError("Expected a finite (dx, dy) offset or None")
        self._time = now
        self._offsets[now] = offset
        cutoff = now - self.cfg.long_window - 1e-9
        self._offsets = {t: d for t, d in self._offsets.items() if t >= cutoff}
        alive = {t.id for t in tracks if t.state != State.DELETED}
        self._last_motion = {i: ts for i, ts in self._last_motion.items() if i in alive}
        return {t.id: self._classify(t, now) for t in tracks
                if t.state == State.CONFIRMED and t.last_seen == now}

    def _classify(self, track, now):
        cfg = self.cfg
        samples = []
        # Never infer motion from the Kalman extrapolation during a gap.
        for ts, detection in reversed(track.history):
            shift = self._offsets.get(ts)
            if shift is None or not cfg.min_confidence <= detection.confidence <= 1:
                continue
            if samples and samples[-1][0] - ts > cfg.max_gap + 1e-9:
                break
            x1, y1, x2, y2 = detection.xyxy
            samples.append((ts, np.array([(x1+x2)/2, (y1+y2)/2]) - shift))
        if (len(samples) < cfg.min_samples or samples[0][0] != now
                or now - samples[-1][0] < cfg.min_duration - 1e-9):
            return Motion.UNCERTAIN

        samples.reverse()
        recent = [s for s in samples if now - s[0] <= cfg.short_window + 1e-9]
        if (self._progress(recent) or self._crawl(samples)
                or (len(samples) > len(recent) and self._progress(samples, slow=True))):
            self._last_motion[track.id] = now
            return Motion.MOVING
        if now - self._last_motion.get(track.id, -np.inf) <= cfg.stop_grace:
            return Motion.PAUSED
        points = np.array([p for _, p in samples])
        radius = np.linalg.norm(points - np.median(points, axis=0), axis=1)
        if (now - samples[0][0] >= cfg.stationary_duration - 1e-9
                and np.percentile(radius, 80) <= cfg.jitter_radius):
            return Motion.STATIONARY
        return Motion.UNCERTAIN

    def _crawl(self, samples):
        """Allow a smaller displacement only for sustained, smooth progression."""
        if len(samples) < 20 or samples[-1][0] - samples[0][0] < self.cfg.crawl_duration:
            return False
        groups = np.array_split(np.array([p for _, p in samples]), 5)
        centres = np.array([np.median(g, axis=0) for g in groups])
        step = centres[-1] - centres[0]
        length = np.linalg.norm(step)
        if length < self.cfg.crawl_displacement:
            return False
        tail = np.array([p for ts, p in samples if samples[-1][0] - ts <= self.cfg.short_window])
        if len(tail) < 4:
            return False
        first, last = np.array_split(tail, 2)
        if (np.median(last, axis=0) - np.median(first, axis=0)) @ (step / length) < .25:
            return False
        increments = np.diff(centres, axis=0)
        forward = increments @ (step / length)
        return bool(np.all(forward >= .1 * length)
                    and np.all(forward >= .8 * np.linalg.norm(increments, axis=1)))

    def _progress(self, samples, slow=False):
        if (len(samples) < self.cfg.min_samples
                or samples[-1][0] - samples[0][0] < self.cfg.min_duration - 1e-9):
            return False
        # Three chronological groups require progress over two intervals.
        points = np.array([p for _, p in samples])
        groups = np.array_split(points, 3)
        a, b, c = [np.median(g, axis=0) for g in groups]
        step = c - a
        length = np.linalg.norm(step)
        if length < self.cfg.displacement:
            return False
        projected = (points - a) @ (step / length)
        if projected[-1] - projected[0] - np.diff(projected).max() < .2 * length:
            return False  # a single jump cannot account for the whole trend
        if slow:
            # Older evidence alone should not renew movement through a stop.
            tail = projected[[samples[-1][0] - ts <= self.cfg.short_window + 1e-9
                              for ts, _ in samples]]
            if len(tail) < 4:
                return False
            first, last = np.array_split(tail, 2)
            if np.median(last) - np.median(first) < .5:
                return False
        fraction = (b - a) @ step / length**2
        # Reject one-off jumps and large sideways excursions.
        deviation = np.linalg.norm(b - (a + fraction * step))
        return .2 <= fraction <= .8 and deviation <= max(self.cfg.jitter_radius, .3 * length)
