import json
from pathlib import Path
from engine import Index,load_demo
def evaluate():
    cases=json.loads((Path(__file__).parent/"data/evaluation.json").read_text())
    index=Index(load_demo())
    rows=[]
    for case in cases:
        hits=index.retrieve(case["question"])
        ids=[h.passage.id for h in hits]
        expect=case["expected"]
        rank=(ids.index(expect)+1) if expect in ids else None
        rows.append({**case,"retrieved":ids,"rank":rank,"passed": bool(rank) if expect else not ids})
    supported=[r for r in rows if r["expected"]]
    unsupported=[r for r in rows if not r["expected"]]
    return {"cases":len(rows),"supported":len(supported),"unsupported":len(unsupported),
            "hit_at_1":round(sum(r["rank"]==1 for r in supported)/len(supported),3),
            "recall_at_3":round(sum(bool(r["rank"]) for r in supported)/len(supported),3),
            "mean_reciprocal_rank":round(sum((1/r["rank"]) if r["rank"] else 0 for r in supported)/len(supported),3),
            "unsupported_abstention":round(sum(r["passed"] for r in unsupported)/len(unsupported),3),
            "results":rows}
if __name__=="__main__":print(json.dumps(evaluate(),indent=2))
