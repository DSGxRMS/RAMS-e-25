"""SGMH + planner + controls debug viewer for tools/fsds/run_fsds.py runs.

Shows, per perception frame:
  1. Bird's-eye (map frame): ground-truth cones (faint), SLAM map cones (filled), current detections placed with the
     SLAM pose (x), true / SLAM / dead-reckoning trails, the 5+ hypotheses (accepted = green, rejected = red, chosen =
     star), the correction (prior -> measurement arrow), the planner path (orange), car poses (truth green, SLAM red).
  2. Car view: detections in the car frame (what the car sees now), the planned path in the car frame, the steering
     command (arrow).
  3. Time series: SLAM vs dead-reckoning position error and the filter's own 2-sigma; speed, throttle, brake, steer.
  4. Status: frame result (measurement / no valid hypothesis / ...), accepted or rejected, map size, counters.

Usage:
  live (while run_fsds.py runs):  python tools/fsds/debug_view.py tools/fsds/runs/<run> live=1
  replay:                         python tools/fsds/debug_view.py tools/fsds/runs/<run>      (space = play/pause, <- -> step)
  one frame to PNG:               python tools/fsds/debug_view.py tools/fsds/runs/<run> png=<frame index or -1>
"""
from __future__ import annotations

import json
import math
import os
import sys

import numpy as np

RUN = sys.argv[1] if len(sys.argv) > 1 else None
OPTS = dict(a.split("=", 1) for a in sys.argv[2:] if "=" in a)
import matplotlib  # noqa: E402
if "png" in OPTS:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.widgets import Slider  # noqa: E402

COL = {1: "#1f5fd1", 0: "#e0b000", 2: "#ff8c1a", 3: "#d4500f", -1: "#888888"}   # perception ids: 1 blue, 0 yellow


def load(run):
    recs = []
    with open(os.path.join(run, "debug.jsonl")) as fh:
        for line in fh:
            line = line.strip()
            if line:
                try:
                    recs.append(json.loads(line))
                except json.JSONDecodeError:
                    break                                     # partial last line while live
    track = json.load(open(os.path.join(run, "track.json")))
    return recs, np.asarray(track["cones"], float).reshape(-1, 2), np.asarray(track["cls"], int)


def rot(th):
    c, s = math.cos(th), math.sin(th)
    return np.array([[c, -s], [s, c]])


def car_patch(ax, pose, color, size=1.2):
    x, y, th = pose
    ax.annotate("", xy=(x + size * math.cos(th), y + size * math.sin(th)), xytext=(x, y),
                arrowprops=dict(arrowstyle="-|>", color=color, lw=2))


class Viewer:
    def __init__(self, run, live=False):
        self.run, self.live = run, live
        self.recs, self.cones, self.cls = load(run)
        self.fig = plt.figure(figsize=(16, 9))
        gs = self.fig.add_gridspec(3, 3, height_ratios=[1, 1, 0.06])
        self.ax_map = self.fig.add_subplot(gs[0:2, 0:2])
        self.ax_car = self.fig.add_subplot(gs[0, 2])
        self.ax_ts = self.fig.add_subplot(gs[1, 2])
        self.ax_ts2 = self.ax_ts.twinx()
        self.idx = len(self.recs) - 1 if live else 0
        self.playing = live
        if not live and "png" not in OPTS:
            sax = self.fig.add_subplot(gs[2, :])
            self.slider = Slider(sax, "frame", 0, max(len(self.recs) - 1, 1), valinit=0, valstep=1)
            self.slider.on_changed(lambda v: self.show(int(v)))
            self.fig.canvas.mpl_connect("key_press_event", self.on_key)
        self.fig.tight_layout()

    def on_key(self, ev):
        if ev.key == " ":
            self.playing = not self.playing
        elif ev.key == "right":
            self.slider.set_val(min(self.idx + 1, len(self.recs) - 1))
        elif ev.key == "left":
            self.slider.set_val(max(self.idx - 1, 0))

    def show(self, i):
        if not self.recs:
            return
        i = int(np.clip(i, 0, len(self.recs) - 1))
        self.idx = i
        r = self.recs[i]
        upto = self.recs[: i + 1]
        est, gt, dr = np.array(r["est"]), np.array(r["gt"]), np.array(r["dr"])
        # ---------------- 1. bird's-eye
        ax = self.ax_map
        ax.clear()
        for c in np.unique(self.cls):
            m = self.cls == c
            ax.scatter(*self.cones[m].T, s=14, c=COL.get(int(c), "#888"), alpha=0.18, lw=0)
        if r["map"]:
            mp, mc = np.asarray(r["map"]), np.asarray(r["map_cls"])
            for c in np.unique(mc):
                m = mc == c
                ax.scatter(*mp[m].T, s=34, c=COL.get(int(c), "#888"), edgecolors="k", linewidths=0.5,
                           label="SLAM map" if c == mc[0] else None)
        if r["obs"]:
            ob = np.asarray(r["obs"]) @ rot(est[2]).T + est[:2]
            ax.scatter(*ob.T, s=50, marker="x", c="k", lw=1.2, label="seen now (placed with SLAM pose)")
        for key, colr, lab in (("gt", "g", "truth"), ("est", "r", "SLAM"), ("dr", "m", "dead reckoning")):
            tr = np.array([u[key] for u in upto])
            ax.plot(tr[:, 0], tr[:, 1], color=colr, lw=1.2 if key != "dr" else 0.8, ls="-" if key != "dr" else "--", label=lab)
        if r.get("hyp"):
            H = np.asarray(r["hyp"])
            ok = np.asarray(r.get("ok") or [True] * len(H))[: len(H)]
            ax.scatter(H[ok, 0], H[ok, 1], s=22, c="limegreen", edgecolors="k", lw=0.4, zorder=5, label="hypotheses (accepted)")
            ax.scatter(H[~ok, 0], H[~ok, 1], s=22, c="red", edgecolors="k", lw=0.4, zorder=5, label="hypotheses (rejected)")
        if r.get("z"):
            pr, z = np.array(r["prior"]), np.array(r["z"])
            ax.annotate("", xy=z[:2], xytext=pr[:2], arrowprops=dict(arrowstyle="->", color="purple", lw=2))
            ax.scatter(*z[:2], marker="*", s=180, c="purple", zorder=6, label="measurement (chosen)")
        if r["path_world"]:
            pw = np.asarray(r["path_world"])
            ax.plot(pw[:, 0], pw[:, 1], color="#ff7f0e", lw=2.2, label="planned path")
        car_patch(ax, gt, "g"); car_patch(ax, est, "r")
        ax.set_xlim(est[0] - 22, est[0] + 22); ax.set_ylim(est[1] - 16, est[1] + 16)
        ax.set_aspect("equal"); ax.grid(alpha=0.25)
        ax.legend(loc="upper left", fontsize=7, ncol=2)
        c = r["counters"]
        status = (f"t={r['t']:.1f}s  frame {i + 1}/{len(self.recs)}  result: {r['reason']}"
                  f"{'' if r['accepted'] is None else ('  ESEKF: ACCEPTED' if r['accepted'] else '  ESEKF: REJECTED')}"
                  f"  mode={r.get('mode')}  level={r.get('level')}\n"
                  f"err SLAM {np.hypot(*(est[:2] - gt[:2])):.2f} m | DR {np.hypot(*(dr[:2] - gt[:2])):.2f} m | "
                  f"2sigma {2 * math.hypot(r['P'][0], r['P'][1]):.2f} m | map {len(r['map'])} cones | seen {len(r['obs'])} | "
                  f"acc {c['accepted']} rej {c['rejected']} no-valid {c['no_valid']} prov {c['provisional']} | "
                  f"gyro bias {r['bias']:+.4f} scale {r['scale']:+.4f}")
        ax.set_title(status, fontsize=8, loc="left")
        # ---------------- 2. car view
        ax = self.ax_car
        ax.clear()
        if r["obs"]:
            ob, oc = np.asarray(r["obs"]), np.asarray(r["obs_cls"])
            for cc in np.unique(oc):
                m = oc == cc
                ax.scatter(ob[m, 1] * -1, ob[m, 0], s=40, c=COL.get(int(cc), "#888"), edgecolors="k", lw=0.5)
        if r["path_world"]:
            pl = (np.asarray(r["path_world"]) - est[:2]) @ rot(est[2])
            pl = pl[(pl[:, 0] > -2) & (pl[:, 0] < 25)]
            ax.plot(-pl[:, 1], pl[:, 0], color="#ff7f0e", lw=2.2)
        st = r["steer"]                      # FSDS steering: +1 = right
        ax.annotate("", xy=(4 * math.sin(st * 0.42), 4 * math.cos(st * 0.42)), xytext=(0, 0),
                    arrowprops=dict(arrowstyle="-|>", color="r", lw=2.5))
        ax.add_patch(plt.Rectangle((-8, 0.2), 16, 14.8, fill=False, ls=":", color="gray"))
        ax.set_xlim(-10, 10); ax.set_ylim(-2, 18); ax.set_aspect("equal"); ax.grid(alpha=0.25)
        ax.set_title(f"car view (right = +x): seen {len(r['obs'])}, steer {st:+.2f}, thr {r['throttle']:.2f}, brk {r['brake']:.2f}",
                     fontsize=8)
        # ---------------- 3. time series
        ax, ax2 = self.ax_ts, self.ax_ts2
        ax.clear(); ax2.clear()
        T = np.array([u["t"] for u in upto])
        eS = np.array([np.hypot(u["est"][0] - u["gt"][0], u["est"][1] - u["gt"][1]) for u in upto])
        eD = np.array([np.hypot(u["dr"][0] - u["gt"][0], u["dr"][1] - u["gt"][1]) for u in upto])
        s2 = np.array([2 * math.hypot(u["P"][0], u["P"][1]) for u in upto])
        ax.plot(T, eS, "r", label="SLAM err"); ax.plot(T, eD, "m--", lw=0.8, label="DR err")
        ax.plot(T, s2, "k:", lw=0.8, label="SLAM 2σ (claimed)")
        acc = np.array([u["accepted"] is True for u in upto])
        ax.scatter(T[acc], np.zeros(acc.sum()), s=3, c="g", label="accepted corr.")
        ax.set_ylabel("position error [m]"); ax.set_yscale("symlog", linthresh=0.5); ax.legend(fontsize=7, loc="upper left")
        ax2.plot(T, [u["v"] for u in upto], "b", lw=0.8, label="v [m/s]")
        ax2.plot(T, [u["steer"] for u in upto], "c", lw=0.6, label="steer")
        ax2.plot(T, [u["throttle"] for u in upto], "y", lw=0.6, label="throttle")
        ax2.plot(T, [-u["brake"] for u in upto], "k", lw=0.6, label="-brake")
        ax2.legend(fontsize=7, loc="upper right")
        self.fig.canvas.draw_idle()

    def tick(self):
        if self.live:
            self.recs, _, _ = load(self.run)
            self.show(len(self.recs) - 1)
        elif self.playing and self.idx < len(self.recs) - 1:
            self.slider.set_val(self.idx + 1)


def main():
    if RUN is None:
        print(__doc__); return
    live = OPTS.get("live") == "1"
    v = Viewer(RUN, live=live)
    if "png" in OPTS:
        i = int(OPTS["png"]); i = len(v.recs) - 1 if i < 0 else i
        v.show(i)
        outp = os.path.join(RUN, f"debug_frame_{i:05d}.png")
        v.fig.savefig(outp, dpi=95); print("wrote", outp); return
    v.show(v.idx)
    timer = v.fig.canvas.new_timer(interval=200 if live else 100)
    timer.add_callback(v.tick); timer.start()
    plt.show()


if __name__ == "__main__":
    main()
