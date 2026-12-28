"""Temporal holdout metrics. No test interactions are passed to Ranker."""
from __future__ import annotations
import math
from .data import Dataset
from .model import Ranker, METHODS
def at_k(predicted:list[str], relevant:set[str], k:int) -> dict[str,float]:
    if not relevant or k<1: raise ValueError("Need non-empty relevance and positive k")
    pred=predicted[:k]
    hits=[int(x in relevant) for x in pred]
    dcg=sum(hit/math.log2(i+2) for i,hit in enumerate(hits))
    ideal=sum(1/math.log2(i+2) for i in range(min(k,len(relevant))))
    return {"precision":sum(hits)/k, "recall":sum(hits)/len(relevant),
            "ndcg":dcg/ideal, "mrr":next((1/(i+1) for i,h in enumerate(hits) if h),0.),
            "hit_rate":float(bool(sum(hits)))}

def evaluate(data:Dataset,cutoff:int=12,k:int=10) -> dict:
    train,test=data.split(cutoff)
    model=Ranker(data.items,train,data.seed)
    relevant={u:set() for u in model.users}
    for e in test:
        if e.user in relevant: relevant[e.user].add(e.item)
    metrics={method:{m:0. for m in ("precision","recall","ndcg","mrr","hit_rate")} for method in METHODS}
    coverage={method:set() for method in METHODS}
    count=0
    for u,rel in relevant.items():
        if not rel: continue
        count+=1
        # Cache per-user model signals once, then score each method fairly.
        scores=model.raw_scores(u)
        available=[i for i in range(model.n) if i not in model.history[u]]
        for method in METHODS:
            pred=[model.items[i].id for i in sorted(available,key=lambda i:(-scores[method][i],model.items[i].id))[:k]]
            for key,val in at_k(pred,rel,k).items(): metrics[method][key]+=val
            coverage[method].update(pred)
    for method in METHODS:
        metrics[method]={key:round(val/count,5) for key,val in metrics[method].items()}
        metrics[method]["catalog_coverage"]=round(len(coverage[method])/len(data.items),5)
    return {"seed":data.seed,"catalog_size":len(data.items),"learners":count,"cutoff":cutoff,
            "train_events":len(train),"test_events":len(test),"k":k,"metrics":metrics,
            "protocol":"Global chronological split; relevant items are withheld interactions from later sessions. "
                       "Candidate set excludes previously seen items. Scores averaged equally across learners. "
                       "This is a deterministic synthetic proxy, not a production or causal benchmark."}
