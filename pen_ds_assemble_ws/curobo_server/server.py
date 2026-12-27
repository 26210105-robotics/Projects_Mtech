"""cuRobo planner server for pen_ds_assemble. Needs a CUDA GPU. Runs in cuRobo's own Python, without ROS:

  third_party/curobo_env/bin/python -s curobo_server/server.py [--host 127.0.0.1] [--port 5599] [--test]

It moves nothing: it is asked for a way between two joint positions around boxes and answers with a joint path, which
detour.py checks again with the exact shapes. One JSON line per connection:
  {"op": "hello"}                                                     -> {"ok", "engine", "version", "gpu"}
  {"op": "plan", "robot": "franka"|"heal", "start": [rad], "goal": [rad],
   "boxes": [{"name", "dims": [m], "xyz": [m], "xyzw": [quaternion]}]}      boxes in the robot's own base frame
                                                                      -> {"ok", "path": [[rad]], "ms"} or {"ok": false, "why"}
There is no password: anyone who can reach the port can ask. Keep it on 127.0.0.1 or a robot network of your own."""
import argparse
import json
import math
import os
import select
import socket
import socketserver
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
MAX_BOXES, SEEDS, DT = 320, 2, 0.025


def robot_dict(w, folder=os.path.join(HERE, "robots")):
    """cuRobo's robot description from the files of make_robots.py. The base link carries no spheres: it does not move, and
    it stands next to things it may touch; detour.py checks the arm against its own base."""
    d = json.load(open(os.path.join(folder, w + ".json")))
    links = [n for n in d["links"] if n != d["base"] and d["spheres"][n]]
    n = len(d["joints"])
    return dict(robot_cfg=dict(kinematics=dict(
        format_version=2.0, urdf_path=os.path.join(folder, w + ".urdf"), asset_root_path=folder, base_link=d["base"],
        tool_frames=[d["tool"]], collision_link_names=links,
        collision_spheres={k: [dict(center=c[:3], radius=c[3]) for c in d["spheres"][k]] for k in links},
        collision_sphere_buffer=0.0, self_collision_buffer={k: float(d["self_buffer"].get(k, 0.0)) for k in links},
        self_collision_ignore={a: [b for b in v if b in links] for a, v in d["ignore"].items() if a in links},
        cspace=dict(joint_names=list(d["joints"]), default_joint_position=list(d["home"]), max_acceleration=d["joint_acc"] * 1.0,
                    max_jerk=100.0, null_space_weight=[1.0] * n, cspace_distance_weight=[1.0] * n)))), list(d["joints"])


class Arm:
    def __init__(self, w):
        from curobo.motion_planner import MotionPlanner, MotionPlannerCfg
        robot, self.want = robot_dict(w)
        # enable_timeopt off: it needs true link masses, and only the way is used here, not its timing
        self.p = MotionPlanner(MotionPlannerCfg.create(
            robot=robot, collision_cache={"cuboid": MAX_BOXES}, num_ik_seeds=2, num_trajopt_seeds=SEEDS, max_batch_size=1,
            max_goalset=1, interpolation_dt=DT, graph_planner_algorithm="rrt", enable_timeopt=False))
        self.names = list(self.p.joint_names)
        if sorted(self.names) != sorted(self.want):
            raise RuntimeError(f"{w}: cuRobo sees joints {self.names}, expected {self.want}")
        s = self.p.default_joint_state.clone()
        s = s.unsqueeze(0) if s.position.ndim == 1 else s
        g = s.clone()
        g.position[..., 0] += 0.2
        self.p.graph_planner.warmup(num_warmup_iterations=3, max_batch_size=SEEDS)
        ok = []
        for graph_from in (99, 0):                              # compile and record both ways of planning now
            for _ in range(2):
                r = self.p.plan_cspace(goal_state=g, current_state=s, max_attempts=2, enable_graph_attempt=graph_from)
                ok.append(r is not None and bool(r.success.any()))
        self.p.reset_seed()
        if not any(ok):                                         # cuRobo's own warm-up passes with an unusable model, too
            raise RuntimeError(f"{w}: cuRobo cannot even turn the first joint from the home pose: robot model wrong?")
        far = dict(name="far", dims=[0.1, 0.1, 0.1], xyz=[0.0, 0.0, 3.0], xyzw=[0, 0, 0, 1])
        a = json.load(open(os.path.join(HERE, "robots", w + ".json")))["home"]
        for boxes in ([far], []):                               # the whole way of a real question, boxes included
            r = self.plan(a, [a[0] + 0.2, *a[1:]], boxes)
            if not r["ok"]:
                raise RuntimeError(f"{w}: test question failed: {r['why']}")

    def state(self, q):
        import torch
        from curobo.types import DeviceCfg, JointState
        d = DeviceCfg()
        at = dict(zip(self.want, q))
        t = torch.tensor([[float(at[n]) for n in self.names]], device=d.device, dtype=d.dtype)
        return JointState.from_position(t, joint_names=list(self.names))

    def plan(self, start, goal, boxes):
        import torch
        from curobo.scene import Cuboid, Scene
        if len(boxes) > MAX_BOXES:
            return dict(ok=False, why=f"{len(boxes)} boxes, at most {MAX_BOXES}")
        cub = []
        for i, b in enumerate(boxes):
            x, y, z, w = (float(v) for v in b["xyzw"])
            n = math.sqrt(x * x + y * y + z * z + w * w)
            cub.append(Cuboid(name=f"b{i}", dims=[float(v) for v in b["dims"]],
                              pose=[float(v) for v in b["xyz"]] + [w / n, x / n, y / n, z / n]))      # cuRobo: w first
        self.p.update_world(Scene(cuboid=cub))
        s, g = self.state(start), self.state(goal)
        gp = self.p.graph_planner
        check = getattr(gp, "check_samples_feasibility", None) or gp.resources.check_samples_feasibility
        ok = check(torch.cat([s.position, g.position], 0)).reshape(-1).tolist()
        if not all(ok):
            return dict(ok=False, why=f"{'goal' if ok[0] else 'start'} in collision or outside the joint limits")
        r = self.p.plan_cspace(goal_state=g, current_state=s, max_attempts=4, enable_graph_attempt=1)
        if r is None or not bool(r.success.any()):
            why = {} if r is None else {k: bool(v.all()) for k, v in (r.debug_info or {}).get("validation", {}).items()}
            return dict(ok=False, why=f"no path found {why or ''}".strip())
        n = int(r.interpolated_last_tstep[0, 0].item())
        t = r.interpolated_trajectory
        cols = [t.joint_names.index(j) for j in self.want]
        P = t.position[0, 0, :n].detach().cpu().numpy()[:, cols]             # copied: the next plan overwrites it
        return dict(ok=True, path=P.astype(float).tolist())


class Engine:
    name = "cuRobo"

    def __init__(self):
        import torch
        if torch.version.cuda is None:
            sys.exit("This Python has a CPU-only torch: install cuRobo with [cu13-torch] or [cu12-torch], see README, 'cuRobo'.")
        try:
            import cuda.core  # noqa: F401
        except ImportError as e:
            sys.exit(f"cuda-core is missing ({e}): install cuRobo with [cu13] or [cu12], see README, 'cuRobo'.")
        if not torch.cuda.is_available():
            sys.exit("cuRobo needs a CUDA GPU and none is usable here (nvidia-smi, kernel module?). See README, 'cuRobo'.")
        import curobo
        self.version, self.gpu = curobo.__version__, torch.cuda.get_device_name(0)
        self.arms = {}
        for w in ("franka", "heal"):
            t = time.time()
            self.arms[w] = Arm(w)
            print(f"{w}: ready ({time.time() - t:.0f} s)", flush=True)

        self.tick = torch.zeros(1000, device="cuda:0")

    def keep_awake(self):
        """Waking a sleeping GPU holds up a CPU core for about 1 ms on the real-time kernel: too long next to a 1 kHz robot."""
        self.tick.add_(1.0).sum().item()

    def plan(self, r):
        return self.arms[r["robot"]].plan(r["start"], r["goal"], r["boxes"])


def valid(r):
    """None, or what is wrong with a question."""
    n = {"franka": 7, "heal": 6}.get(r.get("robot"))
    good = lambda v, k: isinstance(v, list) and len(v) == k and all(  # noqa: E731
        isinstance(x, (int, float)) and math.isfinite(x) for x in v)
    if n is None or not good(r.get("start"), n) or not good(r.get("goal"), n) or not isinstance(r.get("boxes"), list):
        return "robot, start, goal or boxes are wrong"
    for b in r["boxes"]:
        if not (good(b.get("dims"), 3) and min(b["dims"]) > 0 and good(b.get("xyz"), 3) and good(b.get("xyzw"), 4)
                and sum(v * v for v in b["xyzw"]) > 0.5):
            return f"box {b.get('name')} is wrong"
    return None


def answer(engine, line):
    t = time.time()
    try:
        r = json.loads(line)
        if r.get("op") == "hello":
            out = dict(ok=True, version=getattr(engine, "version", ""), gpu=getattr(engine, "gpu", "none"))
        elif r.get("op") == "plan":
            bad = valid(r)
            out = dict(ok=False, why=bad) if bad else engine.plan(r)
        else:
            out = dict(ok=False, why="op must be hello or plan")
    except Exception as e:  # noqa: BLE001
        out = dict(ok=False, why=f"{type(e).__name__}: {e}")
    return dict(out, engine=engine.name, ms=1000 * (time.time() - t))


class Server(socketserver.TCPServer):               # one question after the other: the planners are not made for threads
    allow_reuse_address = True


def serve(engine, host, port):
    class Handler(socketserver.StreamRequestHandler):
        timeout = 5.0

        def handle(self):
            try:
                line = self.rfile.readline(4_000_000)
                if select.select([self.connection], [], [], 0)[0] and not self.connection.recv(1, socket.MSG_PEEK):
                    return                                                   # gave up waiting: do not keep the next one waiting
                out = answer(engine, line)
                self.wfile.write((json.dumps(out) + "\n").encode())
                if b'"plan"' in line:
                    print(f"{time.strftime('%H:%M:%S')} {'path' if out['ok'] else out['why']} ({out['ms']:.0f} ms)", flush=True)
            except OSError as e:                                             # the other side has gone
                print(f"connection lost: {e}", flush=True)
    s = Server((host, port), Handler)
    if hasattr(engine, "keep_awake"):
        s.service_actions = engine.keep_awake                                # called every 0.5 s and after each question
    return s


def test(engine):
    """Plans both arms around a box and reports times and memory. Moves nothing."""
    ok = True
    for w in ("franka", "heal"):
        d = json.load(open(os.path.join(HERE, "robots", w + ".json")))
        a, b = list(d["home"]), list(d["home"])
        a[0], b[0] = a[0] - 0.6, b[0] + 0.6
        post = dict(name="post", xyzw=[0, 0, 0, 1], **(dict(dims=[0.05, 0.05, 0.3], xyz=[0.45, 0.0, 0.45]) if w == "franka"
                                                       else dict(dims=[0.05, 0.05, 0.1], xyz=[0.0, 0.42, 0.10])))
        for name, boxes in (("free", []), ("post", [post]), ("post", [post]), ("free", [])):
            r = answer(engine, json.dumps(dict(op="plan", robot=w, start=a, goal=b, boxes=boxes)))
            ok &= bool(r["ok"])
            print(f"{w:6s} {name}: {'path with %d points' % len(r['path']) if r['ok'] else 'FAILED: ' + r['why']}, {r['ms']:.0f} ms")
    if engine.name == "cuRobo":
        import torch
        free, total = torch.cuda.mem_get_info()
        print(f"GPU memory used {(total - free) / 1e9:.1f} of {total / 1e9:.1f} GB")
    print("ALL OK" if ok else "SOMETHING FAILED")
    return 0 if ok else 1


def main(make=Engine):
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=5599)
    ap.add_argument("--test", action="store_true", help="plan a few paths, print times, end")
    a = ap.parse_args()
    engine = make()
    if a.test:
        sys.exit(test(engine))
    with serve(engine, a.host, a.port) as s:
        print(f"{engine.name} listens on {a.host}:{a.port}. Ctrl-C ends it.", flush=True)
        try:
            s.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
