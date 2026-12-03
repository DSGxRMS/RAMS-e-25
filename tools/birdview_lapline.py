#!/usr/bin/env python3
"""
birdview_lapline.py  -  the bird view for the merged planner pp_lapline

    python3 tools/birdview_lapline.py          (with stack_lapline.launch.py running)

Everything tools/birdview.py shows (cones, car, trail, /path_points, controller halo, MPPI
rollouts, steering indicator, status panel), with the parts that differ in pp_lapline:

    FOV              the planner's real FOV from /pp/mode: origin 3 m ahead, along the centreline
                     (it turns into a bend), 11 m, 60 deg; white sector
    shadow           the 40 deg extension on a side with <= 1 cone: magenta sector(s)
    shadow cones     cones found in the shadow (treated as real): magenta rings
    remembered cones the 1-2 remembered cones added before the first visible cone of each wall: white x
    planner memory   white dot on every cone the planner has remembered (only cones that were inside
                     its FOV / shadow); cones without a dot are in the SLAM map but not used
    walls            traced walls in the cone colour (as in birdview.py)
    predicted cones  magenta diamonds; virtual cones white circles (as in birdview.py)
    midpoints        coloured by weight: green 1.0 (real-real), yellow 0.8 (one predicted),
                     orange 0.6 (one virtual), red 0.3 (virtual-virtual)
    centreline       this frame's centreline before it goes into the lapline: thin green dashes
    lapline          every remembered centreline point, coloured by weight like the midpoints
                     (small dots); key `l` hides / shows it
    panel            LAPLINE block: FOV axis source (lapline / heading), cones per side in the
                     FOV, shadow bands, track width, safety check, lapline points by weight,
                     points added / replaced this tick

Keys as in the bird view, plus `l` lapline on / off.
"""
import math
import os
import sys
import threading
import time

import numpy as np
from matplotlib.patches import Wedge

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import birdview as bv                                   # noqa: E402

W_COL = {"10": "#3dff6e", "08": "#ffd400", "06": "#ff8c1a", "03": "#ff3030"}


class LaplineView(bv.BirdView):
    def __init__(self, node):
        super().__init__(node)
        self.fig.canvas.manager.set_window_title("RAMS bird view - lapline")
        ax = self.ax
        self.fov.set_visible(False)                          # the fixed wedge of birdview.py
        self.fov_nom = Wedge((0, 0), 11.0, 0, 1, facecolor="#ffffff", alpha=0.06, edgecolor="#ffffff", lw=1.0, zorder=0.5)
        ax.add_patch(self.fov_nom)
        self.fov_sh = [Wedge((0, 0), 11.0, 0, 1, facecolor="#ff4dff", alpha=0.08, edgecolor="#ff4dff", lw=1.0,
                             ls="--", zorder=0.5) for _ in range(2)]
        for w in self.fov_sh:
            ax.add_patch(w)
        self.lap = {k: ax.plot([], [], ".", color=c, ms=2.2, alpha=0.75, zorder=2)[0] for k, c in W_COL.items()}
        self.lap["10"].set_label("lapline (colour = weight)")
        self.mid = {k: ax.plot([], [], "o", color=c, ms=4.5, mec="black", mew=0.4, zorder=6)[0] for k, c in W_COL.items()}
        self.mid["10"].set_label("midpoints 1.0 / 0.8 / 0.6 / 0.3")
        self.pp_mids.set_visible(False)                      # replaced by the weighted midpoints
        self.pp_mids.set_label("_nolegend_")
        self.txt.set_fontsize(8.6)                           # room for the LAPLINE block above the gauge
        self.cl, = ax.plot([], [], "--", color="#3dff6e", lw=1.0, alpha=0.9, zorder=5, label="centreline this tick")
        self.prev, = ax.plot([], [], "x", color="#ffffff", ms=8, mew=2.0, zorder=7, label="remembered cones (walls)")
        self.shc, = ax.plot([], [], "o", ms=12, mfc="none", mec="#ff4dff", mew=1.6, zorder=7, label="shadow cones")
        self.memc, = ax.plot([], [], ".", color="#ffffff", ms=4, zorder=6.5, label="cones the planner remembers (seen in FOV)")
        self.show_lap = True
        leg = ax.legend(loc="lower left", fontsize=7, facecolor="#262826", edgecolor="#555555", labelcolor="#dddddd")
        leg.set_zorder(20)

    def on_key(self, e):
        if e.key == "l":
            self.show_lap = not self.show_lap
            return
        super().on_key(e)

    def update(self):
        super().update()
        s = self.node.snapshot()
        D = s["pp"] if self.show_pp else {}
        M = s["pp_mode"] or {}
        lap_on = M.get("planner") == "LAPLINE"

        def xy(name):
            a = D.get(name)
            return (a[:, 0], a[:, 1]) if a is not None and len(a) else ([], [])
        for k, line in self.lap.items():
            line.set_data(*(xy("lapline_" + k) if self.show_lap else ([], [])))
        for k, line in self.mid.items():
            line.set_data(*xy("mid_" + k))
        self.cl.set_data(*xy("centreline"))
        self.prev.set_data(*xy("prev_cones"))
        self.shc.set_data(*xy("shadow_cones"))
        mb, my = D.get("mem_blue"), D.get("mem_yellow")
        mem = [a for a in (mb, my) if a is not None and len(a)]
        self.memc.set_data(*(np.vstack(mem).T if mem else ([], [])))
        F = M.get("fov") if lap_on else None
        if F:
            o, a = F["origin"], F["axis"]
            th = math.degrees(math.atan2(a[1], a[0]))
            half = F.get("angle", 60.0) / 2
            self.fov_nom.set_visible(True)
            self.fov_nom.set_center(o); self.fov_nom.set_radius(F.get("radius", 11.0))
            self.fov_nom.set_theta1(th - half); self.fov_nom.set_theta2(th + half)
            bands = F.get("bands", [])
            for w, b in zip(self.fov_sh, bands + [None] * (2 - len(bands))):
                if b is None:
                    w.set_visible(False)
                    continue
                w.set_visible(True)
                w.set_center(o); w.set_radius(F.get("radius", 11.0))
                w.set_theta1(th + b[0]); w.set_theta2(th + b[1])
        else:
            self.fov_nom.set_visible(False)
            for w in self.fov_sh:
                w.set_visible(False)
        # panel: LAPLINE block after the "planner mode" line
        if lap_on:
            lw = M.get("lapline_w", {})
            bands = M.get("shadow_bands") or []
            side = ("both" if len(bands) == 2 else ("left" if bands and bands[0][0] > 0 else "right")) if bands else "off"
            add = [f"FOV {M.get('axis')}  L {M.get('fov_left')} R {M.get('fov_right')}  w {M.get('width')} m",
                   f"shadow {side} ({M.get('shadow_cones')} cones)  safety {M.get('safety')}",
                   f"lapline {M.get('lapline_points')}: 1.0 {lw.get('1.0', 0)} .8 {lw.get('0.8', 0)} "
                   f".6 {lw.get('0.6', 0)} .3 {lw.get('0.3', 0)}",
                   f"  +{M.get('lapline_added')} new {M.get('lapline_replaced')} replaced  cones {M.get('cones')}"]
            L = self.txt.get_text().split("\n")
            i = next((k for k, l in enumerate(L) if l.startswith("planner mode")), None)
            if i is not None:
                L = L[:i + 1] + add + L[i + 1:]
            # shorter key help (the LAPLINE block needs the room above the gauge)
            L = [l for l in L if not l.startswith(("keys:", "      r rollouts", "      w steering", "      t clear", "      s screenshot"))]
            k = next((j for j, l in enumerate(L) if l.startswith("view:")), len(L))
            L[k:k] = ["keys f r w p t s q, l lapline"]
            self.txt.set_text("\n".join(L))


def main():
    if bv.matplotlib.get_backend().lower() == "agg":
        try:
            bv.matplotlib.use("TkAgg")
        except Exception:
            pass
    bv.rclpy.init()
    node = bv.BirdViewNode()
    threading.Thread(target=bv.rclpy.spin, args=(node,), daemon=True).start()
    view = LaplineView(node)
    bv.plt.show(block=False)
    period = 1.0 / bv.REDRAW_HZ
    try:
        while view.running and bv.plt.fignum_exists(view.fig.number):
            t0 = time.monotonic()
            view.update()
            view.fig.canvas.draw_idle()
            bv.plt.pause(max(0.001, period - (time.monotonic() - t0)))
    except KeyboardInterrupt:
        pass
    finally:
        bv.plt.close("all")
        node.destroy_node()
        if bv.rclpy.ok():
            bv.rclpy.shutdown()


if __name__ == "__main__":
    main()
