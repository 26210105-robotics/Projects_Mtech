"""MuJoCo contact simulation of the push (copied from pen_pick_assemble_ws/paper_air2027/sim, push profile now an
argument): does the 5 mm / 45 mm position criterion notice a missed cap?
Measured: pen 8.36 mm, cap bore 8.55 / outside 10.22 / length 41.51 mm, planned push (push_profile.csv), HEAL's tracking law,
lag and stop rule. Taper about 19 mm from the camera image. ASSUMED and therefore swept: lateral stiffness of cap and
gripper, friction, taper length, largest push force. The pen is held rigidly. Clip and snap-fit are not modelled."""
import itertools, json, os, sys
os.environ.setdefault("OMP_NUM_THREADS", "1")
import mujoco, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
RO, RI, RP, LC, GAP = 5.11e-3, 4.275e-3, 4.18e-3, 41.51e-3, 30.3e-3               # GAP: cap opening to pen tip at the start (taught poses)
DT = float(os.environ.get("SIM_DT", 0.00025))
LAG, KP, STOP, SEAT = 0.07, 3.0, 5e-3, 45e-3

def model(off, k, mu, taper):
    n = 16; a = np.linspace(0, 2 * np.pi, 48, endpoint=False)
    ring = lambda x, r: " ".join(f"{x:.6f} {r*np.cos(t):.6f} {r*np.sin(t):.6f}" for t in a)
    pen = " ".join([ring(0, 0.5e-3), ring(taper, RP), ring(0.10, RP)])
    w, rm = (RO - RI) / 2, (RO + RI) / 2; hw = RO * np.tan(np.pi / n)
    wall = "".join(f'<geom type="box" size="{(LC-2e-3)/2:.6f} {w:.6f} {hw:.6f}" pos="{(LC+2e-3)/2:.6f} {rm*np.cos(t):.6f} {rm*np.sin(t):.6f}" euler="{t:.6f} 0 0" contype="1" conaffinity="2"/>'
                   for t in 2 * np.pi * (np.arange(n) + .5) / n)
    d = 2 * np.sqrt(k * 0.3)
    return f'''<mujoco><compiler angle="radian"/><option gravity="0 0 0" timestep="{DT}" integrator="implicitfast" cone="elliptic" iterations="50"/>
<default><geom friction="{mu} 0.001 0.0001" solref="0.002 1" solimp="0.95 0.99 0.0002" condim="3" margin="0"/></default>
<asset><mesh name="pen" vertex="{pen}"/></asset><worldbody>
<geom type="mesh" mesh="pen" contype="2" conaffinity="1"/>
<body name="arm" pos="{-GAP-LC:.6f} 0 0"><inertial pos="0 0 0" mass="3" diaginertia=".01 .01 .01"/><joint name="x" type="slide" axis="1 0 0"/>
<body name="cap" pos="0 {off:.6f} 0"><inertial pos="0.02 0 0" mass="0.3" diaginertia="2e-4 2e-4 2e-4"/>
<joint name="y" type="slide" axis="0 1 0" stiffness="{k}" damping="{d:.2f}"/><joint name="z" type="slide" axis="0 0 1" stiffness="{k}" damping="{d:.2f}"/>
<joint name="ry" type="hinge" axis="0 1 0" stiffness="{k*4e-4:.4f}" damping="0.03"/><joint name="rz" type="hinge" axis="0 0 1" stiffness="{k*4e-4:.4f}" damping="0.03"/>
<geom type="cylinder" size="{RO} 0.001" pos="0.001 0 0" euler="0 1.570796 0" contype="1" conaffinity="2"/>{wall}
<site name="open" pos="{LC} 0 0"/><site name="top" pos="0 0 0"/></body></body></worldbody>
<actuator><velocity joint="x" kv="4000" ctrlrange="-1 1" forcerange="-1000 1000"/></actuator></mujoco>'''

def run(REF, off, k, mu, taper, fmax, curve=False):
    """REF: planned travel (m) from 'pre', every 10 ms, already delayed by the arm's lag."""
    m = mujoco.MjModel.from_xml_string(model(off, k, mu, taper)); d = mujoco.MjData(m); m.actuator_forcerange[0] = [-fmax, fmax]
    vel = np.gradient(REF, 0.01); buf = [0.0] * int(LAG / 0.01); how = "reached"; C = []; fpk = 0.0
    for i in range(len(REF) + 30):
        ref = REF[min(i, len(REF) - 1)]; j = min(i + len(buf), len(REF) - 1)           # command now, effective one lag later
        x = d.qpos[0]; buf.append((vel[j] if i + 7 < len(REF) else 0.0) + KP * (ref - x)); d.ctrl[0] = buf.pop(0)
        f = 0.0
        for _ in range(round(0.01 / DT)):
            mujoco.mj_step(m, d); f = max(f, float(-d.qfrc_constraint[0]))
        fpk = max(fpk, f); C.append((i * 0.01, ref * 1000, d.qpos[0] * 1000, (ref - d.qpos[0]) * 1000, f))
        if ref - d.qpos[0] > STOP: how = "contact"; break
    top, op = d.site("top").xpos.copy(), d.site("open").xpos.copy(); ax = (op - top) / np.linalg.norm(op - top)
    s = -(op @ ax); lat = np.linalg.norm(-op - (-op @ ax) * ax); depth = -(-op @ ax)         # pen tip (origin) in the cap frame
    capped = bool(depth > 0.010 and lat < RI); travel = d.qpos[0]
    prog = "blocked" if how == "contact" and travel < SEAT else "completed"
    out = dict(off=off * 1000, k=k, mu=mu, taper=taper * 1000, fmax=fmax, how=how, travel=travel * 1000, depth=depth * 1000, lat=lat * 1000, fpeak=fpk, capped=capped, program=prog,
               maxlag=max(c[3] for c in C))
    return (out, C) if curve else out

