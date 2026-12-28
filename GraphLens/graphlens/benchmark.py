"""Measure single-threaded interactive ranking latency on the current machine."""
from __future__ import annotations
import json
from pathlib import Path
import time
import platform
import numpy as np
from .data import generate
from .model import Ranker

def benchmark() -> dict:
    data=generate()
    train,_=data.split(12)
    start=time.perf_counter()
    model=Ranker(data.items,train,data.seed)
    fit=(time.perf_counter()-start)*1000
    # Warm-up once then use one request per learner.
    model.recommend(model.users[0])
    elapsed=[]
    for user in model.users:
        start=time.perf_counter()
        model.recommend(user,k=10,method="hybrid")
        elapsed.append((time.perf_counter()-start)*1000)
    return {
        "environment":{"python":platform.python_version(),"platform":platform.system(),"numpy":np.__version__},
        "resources":model.n,"learners":model.m,"requests":len(elapsed),"k":10,
        "fit_ms":round(fit,3),"p50_ms":round(float(np.percentile(elapsed,50)),3),
        "p95_ms":round(float(np.percentile(elapsed,95)),3),
        "scope":"In-process single sequential requests, not an HTTP load test. Synthetic dataset; machine-specific timings."
    }

if __name__=="__main__":
    b=benchmark()
    payload=json.dumps(b,indent=2)+"\n"
    print(payload,end="")
    import sys
    if len(sys.argv)>1:Path(sys.argv[1]).write_text(payload,encoding="utf-8")
