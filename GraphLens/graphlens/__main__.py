"""Run via python -m graphlens {generate,evaluate,recommend,serve}."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
from .data import generate, save, load, TOPICS, LEVELS
from .model import Ranker, METHODS
from .eval import evaluate

def main():
    p=argparse.ArgumentParser(prog="graphlens",description="Offline synthetic recommendation and ranking")
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--users",type=int,default=120)
    p.add_argument("--catalog",type=int,default=180)
    p.add_argument("--sessions",type=int,default=16)
    p.add_argument("--cutoff",type=int,default=12)
    p.add_argument("--dataset",type=Path,help="Use generated JSON dataset (not supported by serve)")
    sub=p.add_subparsers(dest="command",required=True)
    g=sub.add_parser("generate");g.add_argument("--out",type=Path,required=True)
    e=sub.add_parser("evaluate");e.add_argument("--k",type=int,default=10);e.add_argument("--out",type=Path)
    r=sub.add_parser("recommend");r.add_argument("--user");r.add_argument("--topic",action="append",choices=TOPICS,default=[])
    r.add_argument("--method",choices=METHODS,default="hybrid");r.add_argument("--level",choices=LEVELS);r.add_argument("--k",type=int,default=10)
    s=sub.add_parser("serve");s.add_argument("--port",type=int,default=8765)
    args=p.parse_args()
    if args.command=="serve":
        if args.dataset: p.error("--dataset is not supported by serve")
        import uvicorn
        from .service import create_app
        uvicorn.run(create_app(args.seed,args.users,args.catalog,args.sessions,args.cutoff),host="127.0.0.1",port=args.port)
        return
    data=load(args.dataset) if args.dataset else generate(args.seed,args.users,args.catalog,args.sessions)
    if args.command=="generate":
        save(data,args.out);print(f"Saved {len(data.items)} resources and {len(data.events)} events to {args.out}")
    elif args.command=="evaluate":
        if not 1<=args.k<=50:p.error("--k must be 1–50")
        result=evaluate(data,args.cutoff,args.k)
        payload=json.dumps(result,indent=2)+"\n"
        if args.out:args.out.write_text(payload)
        print(payload,end="")
    else:
        train,_=data.split(args.cutoff);model=Ranker(data.items,train,data.seed)
        if args.user and args.user not in model.user_index:p.error("unknown simulated learner")
        print(json.dumps([asdict(r) for r in model.recommend(args.user,tuple(args.topic),args.k,args.method,args.level)],indent=2))
if __name__=="__main__":main()
