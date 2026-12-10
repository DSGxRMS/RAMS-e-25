"""Procedural Formula-Student-style closed tracks with ground-truth cone maps.

A Track holds an arc-length parametrised centreline and a cone list with unique ids and classes.
Cone classes follow the perception contract: 0 blue (left), 1 yellow (right), 2 small orange,
3 large orange. Ids are for evaluation only and must never reach the estimator.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.interpolate import splev, splprep

BLUE, YELLOW, SMALL_ORANGE, LARGE_ORANGE = 0, 1, 2, 3


@dataclass
class Track:
    name: str
    centre: np.ndarray          # (M,2) dense centreline samples, closed (last != first)
    s: np.ndarray               # (M,) arc length at each sample
    length: float
    half_width: np.ndarray      # (M,) half track width
    cones_xy: np.ndarray        # (N,2) world
    cones_class: np.ndarray     # (N,)
    cones_id: np.ndarray        # (N,)
    meta: dict = field(default_factory=dict)

    def point(self, sd):
        sd = np.asarray(sd) % self.length
        return np.column_stack([np.interp(sd, self.s, self.centre[:, 0], period=self.length),
                                np.interp(sd, self.s, self.centre[:, 1], period=self.length)])

    def heading(self, sd, ds=0.25):
        a, b = self.point(np.asarray(sd) - ds), self.point(np.asarray(sd) + ds)
        return np.arctan2(b[:, 1] - a[:, 1], b[:, 0] - a[:, 0])

    def curvature(self, sd, ds=1.0):
        h0, h1 = self.heading(np.asarray(sd) - ds), self.heading(np.asarray(sd) + ds)
        return ((h1 - h0 + np.pi) % (2 * np.pi) - np.pi) / (2 * ds)


# ----------------------------------------------------------------------------- centrelines
def _resample_closed(pts: np.ndarray, step: float = 0.25):
    """Fit a periodic spline through control points and resample by arc length."""
    tck, _ = splprep([pts[:, 0], pts[:, 1]], s=0.0, per=1)
    u = np.linspace(0, 1, 6000, endpoint=False)
    x, y = splev(u, tck)
    dense = np.column_stack([x, y])
    seg = np.linalg.norm(np.diff(np.vstack([dense, dense[:1]]), axis=0), axis=1)
    s = np.concatenate([[0.0], np.cumsum(seg)[:-1]])
    L = float(seg.sum())
    sd = np.arange(0.0, L, step)
    out = np.column_stack([np.interp(sd, s, dense[:, 0]), np.interp(sd, s, dense[:, 1])])
    return out, sd, L


def _self_intersects(c: np.ndarray, min_sep: float) -> bool:
    """True if two non-adjacent parts of the centreline come closer than min_sep."""
    from scipy.spatial import cKDTree
    n = len(c)
    tree = cKDTree(c)
    pairs = tree.query_pairs(min_sep, output_type="ndarray")
    if len(pairs) == 0:
        return False
    gap = np.abs(pairs[:, 0] - pairs[:, 1])
    gap = np.minimum(gap, n - gap)
    step = np.linalg.norm(c[1] - c[0])
    return bool(np.any(gap * step > 3.0 * min_sep))


def _polar_controls(rng, n_ctrl, r_mean, roughness, aspect=1.0):
    th = np.sort(rng.uniform(0, 2 * np.pi, n_ctrl))
    th = np.linspace(0, 2 * np.pi, n_ctrl, endpoint=False) + rng.uniform(-0.25, 0.25, n_ctrl) * (2 * np.pi / n_ctrl)
    r = r_mean * (1.0 + roughness * rng.uniform(-1, 1, n_ctrl))
    return np.column_stack([aspect * r * np.cos(th), r * np.sin(th)])


def centreline(family: str, rng: np.random.Generator):
    """Return control points for a closed centreline of the given family."""
    if family == "oval":
        th = np.linspace(0, 2 * np.pi, 24, endpoint=False)
        return np.column_stack([40 * np.cos(th), 25 * np.sin(th)])
    if family == "gentle":
        return _polar_controls(rng, rng.integers(8, 12), rng.uniform(35, 50), 0.18, rng.uniform(1.0, 1.6))
    if family == "technical":
        return _polar_controls(rng, rng.integers(14, 20), rng.uniform(35, 45), 0.38, rng.uniform(1.0, 1.4))
    if family == "repetitive":
        # long stadium whose straights carry identical periodic chicanes (deliberately ambiguous)
        L, R, amp, per = rng.uniform(70, 110), rng.uniform(14, 20), rng.uniform(1.5, 2.5), rng.uniform(18, 24)
        xs = np.arange(-L / 2, L / 2, per / 4)
        top = np.column_stack([xs, R + amp * np.sin(2 * np.pi * xs / per)])
        bot = np.column_stack([xs[::-1], -R + amp * np.sin(2 * np.pi * xs[::-1] / per)])
        arc1 = np.column_stack([L / 2 + R * np.sin(np.linspace(0.3, np.pi - 0.3, 5)), R * np.cos(np.linspace(0.3, np.pi - 0.3, 5))])
        arc2 = np.column_stack([-L / 2 - R * np.sin(np.linspace(0.3, np.pi - 0.3, 5)), -R * np.cos(np.linspace(0.3, np.pi - 0.3, 5))])
        return np.vstack([top, arc1, bot, arc2])
    if family == "periodic":
        # long-straight stadium; cones are placed exactly periodically (see make_track), so position along
        # a straight is unobservable modulo the cone spacing: the canonical FS ambiguity
        L, R = rng.uniform(120, 160), rng.uniform(12, 16)
        xs = np.linspace(-L / 2, L / 2, 9)
        top = np.column_stack([xs, np.full_like(xs, R)])
        bot = np.column_stack([xs[::-1], np.full_like(xs, -R)])
        a1 = np.linspace(np.pi / 2, -np.pi / 2, 9)[1:-1]
        a2 = np.linspace(-np.pi / 2, -3 * np.pi / 2, 9)[1:-1]
        return np.vstack([top, np.column_stack([L / 2 + R * np.cos(a1), R * np.sin(a1)]),
                          bot, np.column_stack([-L / 2 + R * np.cos(a2), R * np.sin(a2)])])
    if family == "adjacent":
        # stadium whose outgoing and return straights run side by side (centrelines 11.5-14 m apart)
        L, gap = rng.uniform(70, 100), rng.uniform(11.5, 14.0)
        R = gap / 2
        xs = np.linspace(-L / 2, L / 2, 9)[1:-1]
        jit = np.concatenate([[0.0], rng.uniform(-0.5, 0.5, xs.size - 2), [0.0]])
        top = np.column_stack([xs, R + jit])
        bot = np.column_stack([xs[::-1], -R - jit[::-1]])
        a1 = np.linspace(np.pi / 2, -np.pi / 2, 9)[1:-1]
        arc1 = np.column_stack([L / 2 + R * np.cos(a1), R * np.sin(a1)])
        a2 = np.linspace(-np.pi / 2, -3 * np.pi / 2, 9)[1:-1]
        arc2 = np.column_stack([-L / 2 + R * np.cos(a2), R * np.sin(a2)])
        return np.vstack([np.array([[-L / 2, R]]), top, np.array([[L / 2, R]]), arc1,
                          np.array([[L / 2, -R]]), bot, np.array([[-L / 2, -R]]), arc2])
    raise ValueError(f"unknown track family {family!r}")


# ----------------------------------------------------------------------------- cones
def place_cones(centre, sd, L, rng, half_width, spacing_straight=4.5, spacing_corner=2.5, jitter=0.25):
    """Cones on both boundaries; tighter spacing in corners; irregular jitter along the track."""
    tmp = Track("tmp", centre, sd, L, half_width, np.empty((0, 2)), np.empty(0, int), np.empty(0, int))
    xy, cls = [], []
    for side, colour in ((+1, BLUE), (-1, YELLOW)):
        s = rng.uniform(0, 1.0) if jitter > 0 else 0.5
        while s < L - 1.0:
            k = abs(float(tmp.curvature(s)[0]))
            spacing = spacing_corner if k > 1 / 25 else spacing_straight
            p = tmp.point(s)[0]
            h = tmp.heading(s)[0]
            n = np.array([-np.sin(h), np.cos(h)])
            w = float(np.interp(s, sd, half_width))
            xy.append(p + side * w * n + (rng.normal(0, 0.05, 2) if jitter > 0 else 0.0))
            cls.append(colour)
            s += spacing * rng.uniform(1 - jitter, 1 + jitter)
    # start line: big orange cones each side
    p, h = tmp.point(0.0)[0], tmp.heading(0.0)[0]
    n = np.array([-np.sin(h), np.cos(h)])
    t = np.array([np.cos(h), np.sin(h)])
    w0 = float(half_width[0])
    for d in (-0.4, 0.4):
        for side in (+1, -1):
            xy.append(p + side * (w0 + 0.3) * n + d * t)
            cls.append(LARGE_ORANGE)
    return np.asarray(xy), np.asarray(cls, int)


def make_track(family: str, seed: int, width_range=(3.0, 5.0), max_tries=200) -> Track:
    """Generate a valid track (min turn radius >= 4.5 m centreline, no self-approach)."""
    rng = np.random.default_rng(seed)
    for _ in range(max_tries):
        ctrl = centreline(family, rng)
        try:
            c, sd, L = _resample_closed(ctrl)
        except Exception:
            continue
        hw = 0.5 * np.interp(sd, np.linspace(0, L, 9), rng.uniform(*width_range, 9), period=L)
        tmp = Track(family, c, sd, L, hw, np.empty((0, 2)), np.empty(0, int), np.empty(0, int))
        kmax = float(np.max(np.abs(tmp.curvature(sd[::4]))))
        if kmax > 1 / 4.5 and family != "oval":
            continue
        sep = 2 * float(hw.max()) + (1.0 if family == "adjacent" else 2.0)
        if _self_intersects(c, sep):
            continue
        if family == "periodic":
            hw = np.full(len(sd), 1.75)
            xy, cls = place_cones(c, sd, L, rng, hw, spacing_straight=4.0, spacing_corner=4.0, jitter=0.0)
        else:
            xy, cls = place_cones(c, sd, L, rng, hw)
        return Track(f"{family}-{seed}", c, sd, L, hw, xy, cls, np.arange(len(xy)),
                     meta={"family": family, "seed": seed, "max_curvature": kmax})
    raise RuntimeError(f"could not generate a valid {family} track for seed {seed}")


def legacy_oval() -> Track:
    """The exact oval used by test_esekf_sim.py (a=40, b=25, cones every 3 m, 1.7 m half width)."""
    a, b = 40.0, 25.0
    th = np.linspace(0, 2 * np.pi, 4000)
    cx, cy = a * np.cos(th), b * np.sin(th)
    seg = np.hypot(np.diff(cx), np.diff(cy))
    s = np.concatenate([[0], np.cumsum(seg)])
    L = float(s[-1])
    centre = np.column_stack([cx[:-1], cy[:-1]])
    sd = s[:-1]

    def cen(x):
        x = x % L
        return np.array([np.interp(x, s, cx), np.interp(x, s, cy)])
    cones = []
    for d in np.arange(0, L, 3.0):
        p, q = cen(d), cen(d + 0.3)
        tv = (q - p) / np.linalg.norm(q - p)
        nv = np.array([-tv[1], tv[0]])
        cones += [p + 1.7 * nv, p - 1.7 * nv]
    xy = np.asarray(cones)
    cls = np.tile([BLUE, YELLOW], len(xy) // 2)
    return Track("legacy-oval", centre, sd, L, np.full(len(sd), 1.7), xy, cls, np.arange(len(xy)),
                 meta={"family": "legacy_oval"})
