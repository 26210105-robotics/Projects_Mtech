"""Simulated batches of the pen cap assembly: python3 sim/run_sims.py [--batches 10] [--modes ds turns events]

Every batch: one recorded tray layout (24 December 2026) with each part moved and turned a little, up to 7 assemblies, run
by the real cycle code (fast.py, ds_sync.py) with simulated joints. Then
  collision  smallest distance between the two arms, every 40 ms, every 10 ms where they are close
  capped     MuJoCo contact simulation of each push (insertion.py) with the travel HEAL was commanded, and a random sideways
             offset between nib and cap. Its scatter (2.2 mm per axis) is FITTED to the one inspected real batch (6 of 7
             capped). A push the program notices as blocked ends the batch, as on the robots.
Both modes of a batch get the same layout and the same offsets. Results: sim/results/.

--obstacles: with a bar across Franka's way and one across HEAL's. The ways around them come from the CPU stand-in
(curobo_server/standin.py), NOT from cuRobo: this tests everything around cuRobo, not its paths or planning times.
With --server they come from the server that is running (config: curobo.host, port), so from cuRobo itself; use --jobs 1."""
import argparse
import csv
import glob
import json
import logging
import os
import sys
import time
from multiprocessing import get_context
from types import SimpleNamespace as NS

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(v, "1")
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "..", "src", "pen_ds_assemble")]
SIGMA, D = 0.0022, np.array([-1.0, 0.0, 0.0])
OUT = os.path.join(HERE, "results")
BARS = [dict(name="bar", size=[.03, .30, .03], xyz=[-.69, .36, .46]), dict(name="low", size=[.03, .20, .04], xyz=[-.09, .36, .43])]


def jitter(res, rng, mm=3.0, deg=4.0):
    from scipy.spatial.transform import Rotation as Rot
    parts = []
    for p in res["parts"]:
        p = json.loads(json.dumps(p))
        a, d = np.radians(rng.uniform(-deg, deg)), np.r_[rng.uniform(-mm, mm, 2) / 1000, 0.0]
        R, c = Rot.from_euler("z", a), np.array(p["center_base_m"])
        for o, k in [(p, "center_base_m"), (p, "assembly_end_base_m"), (p, "other_end_base_m"), (p.get("grasp") or {}, "position_base_m")]:
            if o.get(k) is not None:
                o[k] = (c + R.apply(np.array(o[k]) - c) + d).tolist()
        for o, k, qk in [(p, "R_base_part", "quat_base_part_xyzw"), (p.get("grasp") or {}, "R_base_grasp", "quat_base_grasp_xyzw")]:
            if o.get(k) is not None:
                M = R.as_matrix() @ np.array(o[k])
                o[k], o[qk] = M.tolist(), Rot.from_matrix(M).as_quat().tolist()
        parts.append(p)
    return dict(res, parts=parts)


def distances(r, cyc, arms):
    """Smallest arm-arm distance of a run: per assembly (distance m, pair, time)."""
    from collision import nearest, prepare
    A = r["arms"]
    t0 = {w: A[w].t0 for w in A}
    R = {w: np.array(A[w].rows) for w in A}
    n = min(len(R["franka"]), len(R["heal"]))
    push = r["times"].get("pushing", {})
    grip = {w: sorted(A[w].events) for w in A}

    def state(w, t):
        is_open, i = False, -1
        for te, what, c in grip[w]:
            if te <= t:
                is_open, i = what == "open", c
        return is_open, i
    best, k = {}, 0
    while k < n:
        t = R["franka"][k, 0] + t0["franka"]
        B = {}
        for w in A:
            o, i = state(w, t)
            part = None
            if not o and i >= 0:
                c = cyc[i]
                part = ((c.franka_info["nib_in_tcp_m"], c.franka_info["axis_in_tcp"], 0.134) if w == "franka" else
                        (c.heal_info["open_end_in_ee_m"], c.heal_info["axis_in_ee"], 0.0415))
            B[w] = prepare(arms.bodies(w, R[w][k, 2:], o, part))
        i = int(R["franka"][k, 1])
        j = int(R["heal"][k, 1])
        # the pen belongs between HEAL's jaws and in the cap from the push until Franka has pulled it out again
        mated = any(t >= push.get(c, 1e9) for c in {i, j}) and (i == j or i == j - 1)
        d, pair = nearest(B["franka"], B["heal"], {("pen", "cap"), ("pen", "jaw")} if mated else {("pen", "cap")})
        c = max(i, 0)
        old = best.get(c, (9.0, "", 0.0, 9.0))
        early = old[3]                                                      # pen to cap before the gate / push
        if not mated:
            P, C = [x for x in B["franka"] if x[0] == "pen"], [x for x in B["heal"] if x[0] == "cap"]
            early = min(early, nearest(P, C)[0]) if P and C else early
        best[c] = (float(d), pair, float(t), early) if d < old[0] else (*old[:3], early)
        k += 1 if d < 0.05 else 4
    return best


def to_obstacles(r, cyc, g):
    """Smallest distance of the simulated arms to the obstacles over a whole run (m, what)."""
    from pen_ds_assemble.scene import nearest
    best, B = (9.0, ""), g.boxes(g.obstacles)
    for w, A in r["arms"].items():
        R, ev = np.array(A.rows), sorted(A.events)
        for k in range(0, len(R), 2):
            o, i = False, -1
            for te, what, c in ev:
                if te <= R[k, 0] + A.t0:
                    o, i = what == "open", c
            c = cyc[i] if not o and i >= 0 else None
            capped = R[k, 0] + A.t0 >= r["times"].get("pushing", {}).get(i, 1e9)
            part = None if c is None else g.part(c, w, "drop" if capped else "meet")
            best = min(best, nearest(g.bodies(w, R[k, 2:], part), B))
    return best


def batch(job):
    from insertion import run as insert
    from collision import Arms
    from pen_ds_assemble import fast, simdrive
    from pen_ds_assemble.common import Calibration, load_config
    from pen_ds_assemble.pick_assemble import Runner
    from pen_ds_assemble.vision_io import PenDetector, pick_convenient, without
    b, mode, stamp, want, obstacles = job
    logging.disable(logging.CRITICAL)
    w0 = time.time()
    rng = np.random.default_rng(1000 + b)
    cfg = load_config(os.path.join(HERE, "..", "src", "pen_ds_assemble", "config", "pick_assemble.yaml"))
    cfg["fast"].update(dict(turns=True) if mode == "turns" else dict(sync=mode))
    folder = os.path.join(OUT, stamp, f"batch{b + 1:02d}_{mode}")
    cfg["vision"]["data_dir"] = folder
    layouts = sorted(glob.glob(os.path.join(HERE, "layouts", "*.json")))
    layout = layouts[b % len(layouts)]
    res = jitter(json.load(open(layout)), rng)
    offs = rng.normal(size=(8, 2)) * SIGMA
    contact = [(rng.uniform(1000, 10000), rng.uniform(.2, .4), rng.uniform(.015, .023), rng.uniform(40, 100)) for _ in range(8)]
    grip = rng.normal(size=4) * 0.05
    urdf = simdrive.urdfs()
    cfg["curobo"]["obstacles"] = BARS if obstacles else []
    k = simdrive.kins(cfg, urdf)
    cal, guard = Calibration(cfg), None
    if obstacles:
        sys.path.insert(0, os.path.join(HERE, "..", "curobo_server"))
        from pen_ds_assemble import detour
        cl = detour.Client(cfg["curobo"])
        if obstacles == "server":
            print("   planner:", cl.ask(op="hello"), flush=True)
        else:
            import server
            import standin
            en = standin.Engine()
            cl._ask = lambda m: server.answer(en, json.dumps(m))
        guard = detour.Guard.make(cfg, urdf, cal.franka_base_in_world(), None, cl)
    pl = fast.Planner(cfg, cal, PenDetector(cfg).va_cfg, k["franka"], k["heal"], 1.0, 0.5, guard)
    z = {w: Runner.transit_z(NS(cfg=cfg), w) for w in k}
    at, cyc = pl.start(pl.home["franka"], pl.home["heal"], z["franka"], z["heal"]), []
    for i in range(want):
        try:
            c, at = pl.next_cycle(without(res, [p["id"] for c in cyc for p in (c.pen, c.cap)]), at, i, pick_convenient)
        except RuntimeError:
            break
        cyc.append(c)
    home, n = pl.go_home(at), len(cyc)
    r = simdrive.simulate(pl, cyc[0], n, lambda i: cyc[i] if i < n else home, 0.5, urdf=urdf,
                          grip_s=dict(franka=(1.34 + grip[0], 1.40 + grip[1]), heal=(2.2 + grip[2], 2.2 + grip[3])))
    drops = [r["times"].get("dropped", {}).get(i) for i in range(n)]
    dist = distances(r, cyc, Arms(cfg, k, urdf, pl.calib.franka_base_in_world()))
    table = list(csv.DictReader(open(os.path.join(folder, "pushes", "pushes.csv"))))
    rows, alive = [], not r["errors"]
    for i in range(n):
        d = dist.get(i, (np.nan, "", 0, np.nan))
        row = dict(batch=b + 1, mode=mode, layout=os.path.basename(layout)[:-5], cycle=i + 1, min_dist_mm=round(1000 * d[0], 1),
                   pair=d[1], pen_cap_before_push_mm=round(1000 * d[3], 1), offset_mm=round(1000 * float(np.hypot(*offs[i])), 2), outcome="not_attempted", dropped_s=drops[i])
        if alive and i < len(table):
            P = np.loadtxt(os.path.join(folder, "pushes", table[i]["file"]), delimiter=",", skiprows=2)
            ref = P[:, 1] / 1000
            ref = np.r_[np.arange(0, max(ref[0], 0), 0.0003), ref]                 # DS: recorded from 'near' on; before that free
            o = insert(ref, float(np.hypot(*offs[i])), *contact[i])
            row.update(outcome="capped" if o["capped"] and o["program"] == "completed" else "blocked" if o["program"] == "blocked"
                       else "missed", depth_mm=round(o["depth"], 1), travel_mm=round(o["travel"], 1))
            alive = o["program"] != "blocked"
        rows.append(row)
    if guard is not None:
        d = to_obstacles(r, cyc, guard)
        for row in rows:
            row.update(obstacle_mm=round(1000 * d[0], 1), obstacle_pair=d[1], detours=sum(
                "(detour)" in t.name for t in [*cyc[row["cycle"] - 1].franka.values(), *cyc[row["cycle"] - 1].heal.values()]))
    return dict(rows=rows, errors=r["errors"], planned=n, wall=time.time() - w0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--batches", type=int, default=10)
    ap.add_argument("--first", type=int, default=0)
    ap.add_argument("--cycles", type=int, default=7)
    ap.add_argument("--modes", nargs="+", default=["ds", "turns"])
    ap.add_argument("--obstacles", action="store_true")
    ap.add_argument("--server", action="store_true", help="with --obstacles: ask the running cuRobo server")
    ap.add_argument("--jobs", type=int, default=6)
    a = ap.parse_args()
    stamp = time.strftime("%Y%m%d_%H%M%S")
    jobs = [(b, m, stamp, a.cycles, "server" if a.server else a.obstacles) for b in range(a.first, a.first + a.batches) for m in a.modes]
    rows, bad = [], []
    if not jobs:
        return
    with get_context("spawn").Pool(a.jobs) as p:
        for job, r in zip(jobs, p.imap(batch, jobs)):
            rows += r["rows"]
            bad += [(job[0] + 1, job[1], e) for e in r["errors"]]
            R = r["rows"]
            print(f"batch {job[0] + 1:2d} {job[1]:6s} planned {r['planned']}  capped {sum(x['outcome'] == 'capped' for x in R)}  "
                  f"missed {sum(x['outcome'] == 'missed' for x in R)}  blocked {sum(x['outcome'] == 'blocked' for x in R)}  "
                  f"not attempted {sum(x['outcome'] == 'not_attempted' for x in R)}  closest "
                  f"{min((x['min_dist_mm'], x['pair']) for x in R)}  ({r['wall']:.0f} s)", flush=True)
    keys = sorted({k for r in rows for k in r}, key=lambda k: list(rows[0]).index(k) if k in rows[0] else 99)
    with open(os.path.join(OUT, stamp, "results.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, keys)
        w.writeheader()
        w.writerows(rows)
    print("\nprogram errors:", bad or "none")
    for m in a.modes:
        R = [r for r in rows if r["mode"] == m]
        iv = []
        for b in {r["batch"] for r in R}:
            iv += np.diff([r["dropped_s"] for r in R if r["batch"] == b and r["dropped_s"]]).tolist()
        n = {k: sum(r["outcome"] == k for r in R) for k in ("capped", "missed", "blocked", "not_attempted")}
        hit = {r["batch"] for r in R if r["min_dist_mm"] <= 0}
        print(f"{m:6s} {len(R)} assemblies: {n}; batches with all capped {sum(all(r['outcome'] == 'capped' for r in R if r['batch'] == b) for b in {r['batch'] for r in R})}"
              f"; batches with arms colliding {len(hit)}; closest {min((r['min_dist_mm'], r['pair']) for r in R)} mm; pen to cap before the push >= {min(r['pen_cap_before_push_mm'] for r in R)} mm; "
              f"cycle {np.mean(iv):.2f} +- {np.std(iv, ddof=1):.2f} s (n={len(iv)})")
        if a.obstacles or a.server:
            print(f"       closest to an obstacle {min((r['obstacle_mm'], r['obstacle_pair']) for r in R)} mm; paths changed "
                  f"{sum(r['detours'] for r in R)}")
    print("results:", os.path.join(OUT, stamp))


if __name__ == "__main__":
    main()
