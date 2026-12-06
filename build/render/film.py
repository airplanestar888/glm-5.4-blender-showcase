"""Frame dispatcher: render(frame_index) -> RGB uint8 image for any frame of the film.

Scenes are contiguous in time (see timeline.json). A frame belongs to the last scene whose start
is <= its time, so every frame has exactly one owner and there are no gaps or double-draws.
"""
import json
import os

from .engine import Canvas, smooth, seg
from .common import scene_header, film_progress, provider_mark
from .hero import Hero
from . import scene1, scene2, scene3, scene4, scene5

_HERE = os.path.dirname(os.path.abspath(__file__))
with open(os.path.join(os.path.dirname(_HERE), "timeline.json"), encoding="utf-8") as _f:
    TL = json.load(_f)

FPS = TL["fps"]
DURATION = TL["duration"]
N_FRAMES = TL["frames"]

# (scene start time, callable) in order
_DISPATCH = (
    (TL["scenes"]["s1"]["start"], scene1.scene1),
    (TL["scenes"]["s2"]["start"], scene2.scene2),
    (TL["scenes"]["s3"]["start"], scene3.scene3),
    (TL["scenes"]["s4"]["start"], scene4.scene4),
    (TL["scenes"]["s5"]["start"], scene5.scene5),
)

# chapter marker shown top-left in each scene (index, name)
_CHAPTERS = {
    "s1": (1, "Introduction"),
    "s2": (2, "Specifications"),
    "s3": (3, "Core capabilities"),
    "s4": (4, "Why GLM-5.4"),
    "s5": (5, "GLM-5.4"),
}

_hero = None


def hero():
    global _hero
    if _hero is None:
        _hero = Hero()
    return _hero


def scene_for(t):
    fn = _DISPATCH[0][1]
    for start, f in _DISPATCH:
        if t >= start - 1e-9:
            fn = f
    return fn


def render(frame, w, h):
    """One frame. Pure function of (frame index, output size)."""
    t = frame / float(FPS)
    c = Canvas(w, h)
    scene_key = "s1"
    for key, sc in TL["scenes"].items():
        if t >= sc["start"] - 1e-9:
            scene_key = key
    sc = TL["scenes"][scene_key]
    scene_for(t)(c, t, hero())
    # Chapter marker and progress line are drawn last so a hard cut always lands on a composed frame.
    # They fade with the closing fade to black instead of sitting on top of it.
    end_fade = 1.0 - smooth(seg(t, DURATION - 0.5, DURATION))
    idx, name = _CHAPTERS[scene_key]
    scene_header(c, t, sc["start"], idx, name, end_fade)
    film_progress(c, t, DURATION, end_fade)
    # The provider mark (top-right) runs for the whole film and fades with them.
    provider_mark(c, end_fade)
    return c.composite(grain=2, frame=frame)
