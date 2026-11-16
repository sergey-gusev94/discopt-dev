"""Read-only entry-frame capture; stop before recursive entropy work/native solve."""

import json, sys, pathlib, threading
import discopt.modeling as dm
from discopt import Model


class Captured(BaseException):
    pass


captured = None


def monitor(frame, event, arg):
    global captured
    if event != "call" or frame.f_code.co_name != "canonicalize_entropy":
        return
    chain = []
    f = frame.f_back
    while f:
        c = f.f_code
        chain.append(
            dict(
                file=c.co_filename.split("/discopt/")[-1],
                name=c.co_qualname,
                locals=c.co_nlocals,
                cells=len(c.co_cellvars),
                free=len(c.co_freevars),
                stack=c.co_stacksize,
            )
        )
        f = f.f_back
    if not any(c["name"] == "solve_model" for c in chain):
        return
    captured = chain
    raise Captured()


m = Model()
x = m.continuous("x", lb=-2, ub=2)
m.minimize(dm.sin(x * x))
# A real deep expression selects the existing worker without mocking dispatch.
if sys.argv[1] == "worker":
    import discopt._relax.factorable_reform as fr

    # Use a real deep expression in both arms rather than mocking a worker.
    body = dm.sin(x * x)
    for i in range(720):
        body = body + dm.sin(x * x) * (1.0 / (i + 2))
    m.minimize(body)
threading.setprofile(monitor)
sys.setprofile(monitor)
try:
    m.solve(time_limit=60, threads=1)
except Captured:
    pass
finally:
    sys.setprofile(None)
    threading.setprofile(None)
if captured is None:
    raise RuntimeError("did not reach solve_model entropy phase")
pathlib.Path(sys.argv[2]).write_text(json.dumps(captured, indent=2) + "\n")
print(sys.argv[1], "frames", len(captured))
