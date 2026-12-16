"""Draw only current, verified observations on the original image."""

import colorsys

import cv2

from .motion_filter import Motion
from .track import State


def color(track_id):
    rgb = colorsys.hsv_to_rgb((track_id * .618034) % 1, .69, 1.)
    return tuple(round(255 * c) for c in reversed(rgb))


def annotate(frame, tracks, decisions, index):
    """Draw in place and return the actual ID/box pairs for verification."""
    height, width = frame.shape[:2]
    drawn = {}
    occupied = []
    dark = (18, 18, 18)
    for t in tracks:
        if (t.state != State.CONFIRMED or t.misses or t.last.frame_index != index
                or decisions.get(t.id) != Motion.MOVING):
            continue
        x, y, right, bottom = map(round, t.last.xyxy)
        x, y = max(0, x), max(0, y)
        right, bottom = min(width-1, right), min(height-1, bottom)
        if right <= x or bottom <= y:
            continue
        ink = color(t.id)
        cv2.rectangle(frame, (x, y), (right, bottom), dark, 4)
        cv2.rectangle(frame, (x, y), (right, bottom), ink, 2)
        text = f"ID {t.id}"
        font = cv2.FONT_HERSHEY_SIMPLEX
        (tw, th), base = cv2.getTextSize(text, font, .52, 1)
        w, h = tw + 10, th + base + 7
        left = max(0, min(x, width-w))
        # Prefer above the vehicle, then below or beside crowded boxes.
        choices = [(left, y-h-1), (left, bottom+1), (right+2, y), (x-w-2, y)]
        for u, v in choices:
            if (0 <= u <= width-w and 0 <= v <= height-h
                    and all(u+w < a or u > c or v+h < b or v > d
                            for a, b, c, d in occupied)):
                break
        else:
            u, v = left, max(0, y-h-1)
        occupied.append((u, v, u+w, v+h))
        cv2.rectangle(frame, (u, v), (u+w, v+h), dark, -1)
        cv2.rectangle(frame, (u, v), (u+3, v+h), ink, -1)
        cv2.putText(frame, text, (u+6, v+th+3), font, .52, (255, 255, 255), 1, cv2.LINE_AA)
        drawn[t.id] = [x, y, right, bottom]
    return drawn
