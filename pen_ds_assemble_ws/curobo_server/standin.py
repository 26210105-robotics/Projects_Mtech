"""NOT cuRobo. A slow random-tree planner on the CPU that answers like server.py, with the same robot files. For tests and
simulations on a computer without a CUDA GPU; pick_assemble refuses it (its 'hello' says engine: stand-in)."""
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))


class Model:
    def __init__(self, w):
        import xml.etree.ElementTree as ET
        from scipy.spatial.transform import Rotation as Rot
        d = json.load(open(os.path.join(HERE, "robots", w + ".json")))
        self.d, self.J = d, []
        for j in ET.parse(os.path.join(HERE, "robots", w + ".urdf")).getroot().findall("joint"):
            o, T = j.find("origin"), np.eye(4)
            T[:3, :3] = Rot.from_euler("xyz", [float(v) for v in o.get("rpy").split()]).as_matrix()
            T[:3, 3] = [float(v) for v in o.get("xyz").split()]
            l = j.find("limit")
            self.J.append((T, None if l is None else (float(l.get("lower")), float(l.get("upper")))))
        self.lim = np.array([l for _, l in self.J if l])
        S = [np.array(d["spheres"][n], float).reshape(-1, 4) for n in d["links"]]
        self.S, self.of = S, np.repeat(np.arange(len(S)), [len(s) for s in S])
        self.r = np.concatenate([s[:, 3] for s in S])
        self.rs = self.r + np.array([d["self_buffer"].get(d["links"][k], 0.0) for k in self.of])
        ig = {frozenset((a, b)) for a, v in d["ignore"].items() for b in v}
        n = d["links"]
        self.pairs = np.array([(a, b) for a in range(len(self.of)) for b in range(a) if self.of[a] != self.of[b]
                               and frozenset((n[self.of[a]], n[self.of[b]])) not in ig])

    def fk(self, q):
        T, out, k = np.eye(4), [np.eye(4)], 0
        for A, l in self.J:
            T = T @ A
            if l is not None:
                c, s = np.cos(q[k]), np.sin(q[k])
                T = T @ np.array([[c, -s, 0, 0], [s, c, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1.0]])
                k += 1
            out.append(T)
        return out

    def spheres(self, q):
        return np.vstack([s[:, :3] @ T[:3, :3].T + T[:3, 3] for s, T in zip(self.S, self.fk(q))])

    def gap(self, q, B, own=True):
        """Smallest distance of the spheres (not the base's) to the boxes, and to each other."""
        C = self.spheres(q)
        d = 9.0
        if own:
            a, b = self.pairs.T
            d = float((np.linalg.norm(C[a] - C[b], axis=1) - self.rs[a] - self.rs[b]).min())
        if B is not None:
            m = self.of > 0
            L = np.abs(np.einsum("bji,bsj->bsi", B[1], C[None, m] - B[2][:, None])) - B[0][:, None]
            e = np.linalg.norm(np.maximum(L, 0), axis=2) + np.minimum(L.max(2), 0) - self.r[m]
            d = min(d, float(e.min()))
        return d


def boxes(items):
    from scipy.spatial.transform import Rotation as Rot
    if not items:
        return None
    return (np.array([b["dims"] for b in items]) / 2, Rot.from_quat([b["xyzw"] for b in items]).as_matrix(),
            np.array([b["xyz"] for b in items]))


def plan(m, q0, q1, B, seconds=25.0, seed=0):
    rng, t0 = np.random.default_rng(seed), time.time()
    ok = lambda q: m.gap(q, B) > 0  # noqa: E731

    def free(a, b):
        n = max(int(np.ceil(np.abs(b - a).max() / 0.02)), 1)
        return all(ok(a + (b - a) * u) for u in np.arange(1, n + 1) / n)
    for n, q in (("start", q0), ("goal", q1)):
        if not ok(q):
            return None, f"{n} in collision ({1000 * m.gap(q, B):.0f} mm)"
    lo, hi = np.maximum(m.lim[:, 0], np.minimum(q0, q1) - 0.9), np.minimum(m.lim[:, 1], np.maximum(q0, q1) + 0.9)
    trees = [([q0], [-1]), ([q1], [-1])]
    P = [q0, q1] if free(q0, q1) else None
    while P is None:
        if time.time() - t0 > seconds:
            return None, "no path in time"
        x = rng.uniform(lo, hi)
        hit = []
        for V, par in trees:
            k = int(np.argmin(np.abs(np.array(V) - x).max(1)))
            d = x - V[k]
            y = V[k] + d * min(1.0, 0.25 / max(np.abs(d).max(), 1e-9))
            if not free(V[k], y):
                break
            V.append(y)
            par.append(k)
            x = y
            hit.append(len(V) - 1)
        if len(hit) == 2 and free(trees[0][0][hit[0]], trees[1][0][hit[1]]):
            way = []
            for (V, par), k in zip(trees, hit):
                w = []
                while k >= 0:
                    w.append(V[k])
                    k = par[k]
                way.append(w)
            a, b = way
            P = (a[::-1] + b) if np.allclose(a[-1], q0) else (b[::-1] + a)
        trees.reverse()
    for _ in range(150):                                            # shorten
        L = np.r_[0, np.cumsum([np.linalg.norm(P[i + 1] - P[i]) for i in range(len(P) - 1)])]
        a, b = np.sort(rng.uniform(0, L[-1], 2))
        i, j = np.searchsorted(L, a, "right") - 1, np.searchsorted(L, b, "right") - 1
        if i >= j or j >= len(P) - 1:
            continue
        A = P[i] + (P[i + 1] - P[i]) * (a - L[i]) / (L[i + 1] - L[i])
        C = P[j] + (P[j + 1] - P[j]) * (b - L[j]) / (L[j + 1] - L[j])
        if free(A, C):
            P = P[:i + 1] + [A, C] + P[j + 1:]
    D = np.vstack([np.linspace(P[i], P[i + 1], max(int(np.abs(P[i + 1] - P[i]).max() / 0.02), 1), endpoint=False)
                   for i in range(len(P) - 1)] + [P[-1][None]])
    for _ in range(60):                                             # round the corners where there is room
        N = D.copy()
        N[1:-1] = (D[:-2] + 2 * D[1:-1] + D[2:]) / 4
        if not all(ok(q) for q in N[::3]):
            break
        D = N
    return D, ""


class Engine:
    name = "stand-in"

    def __init__(self):
        self.m = {w: Model(w) for w in ("franka", "heal")}

    def plan(self, r):
        m = self.m[r["robot"]]
        P, why = plan(m, np.array(r["start"], float), np.array(r["goal"], float), boxes(r["boxes"]))
        return dict(ok=P is not None, why=why, path=None if P is None else P.tolist())


if __name__ == "__main__":
    sys.path.insert(0, HERE)
    from server import main
    main(Engine)
