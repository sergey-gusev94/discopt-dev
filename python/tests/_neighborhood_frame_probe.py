"""Capture the real inline/worker frame chain before recursive solver work."""
import json
import pathlib
import sys
import threading
from discopt import Model
import discopt.modeling as dm


class Captured(BaseException):
    pass


captured = None


def monitor(frame, event, arg):
    global captured
    if event != 'call' or frame.f_code.co_name != 'canonicalize_entropy':
        return
    chain = []
    f = frame.f_back
    while f:
        c = f.f_code
        if '/discopt/' in c.co_filename:
            chain.append(dict(file=c.co_filename.split('/discopt/')[-1], name=c.co_qualname,
                              locals=c.co_nlocals, cells=len(c.co_cellvars), free=len(c.co_freevars), stack=c.co_stacksize))
        f = f.f_back
    if not any(c['name'] == 'solve_model' for c in chain):
        return
    captured = chain
    raise Captured()


m = Model()
x = m.continuous('x', lb=-2, ub=2)
body = dm.sin(x*x)
if sys.argv[1] == 'worker':
    for i in range(720):
        body = body+dm.sin(x*x)*(1./(i+2))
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
    raise RuntimeError('entropy-phase probe did not fire')
pathlib.Path(sys.argv[2]).write_text(json.dumps(captured, indent=2)+'\n')
