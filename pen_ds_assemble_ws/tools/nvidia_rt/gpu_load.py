"""GPU work for the latency test: computing, copies, and new CUDA programs starting and stopping until READY.stop exists.
gpu_load.py READY   creates the file READY when the work is really going on"""
import os
import subprocess
import sys

import torch

ready = sys.argv[1]
if ready == "child":                                        # a short-lived program: the start of CUDA is the hardest part
    torch.ones(1000, device="cuda").sum().item()
    sys.exit()
a, c, n, children = torch.rand(2000, 2000, device="cuda"), torch.rand(20_000_000).pin_memory(), 0, 0
child = subprocess.Popen([sys.executable, "-s", __file__, "child"])
while not os.path.exists(ready + ".stop"):
    for _ in range(10):
        a = torch.nn.functional.normalize(a @ a)
    c.to("cuda").cpu()
    n += 1
    if child.poll() is not None:
        if child.returncode:
            sys.exit("a CUDA program failed")
        children += 1
        open(ready, "w").close()
        child = subprocess.Popen([sys.executable, "-s", __file__, "child"])
if child.wait(60):
    sys.exit("a CUDA program failed")
assert torch.isfinite(a).all()
print(f"GPU load: {n} rounds, {children} programs started, ok")
