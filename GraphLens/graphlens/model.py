"""Resource ranking: sparse personalized PageRank, SVD, hybrid and baselines."""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from scipy import sparse
from sklearn.decomposition import TruncatedSVD
from .data import Resource, Event, TOPICS

METHODS = ("popularity","content","graph","collaborative","hybrid")

@dataclass(frozen=True)
class Recommendation:
    id: str
    title: str
    topics: tuple[str,...]
    level: str
    format: str
    duration: int
    score: float
    reasons: tuple[str,...]

def _scale(x: np.ndarray) -> np.ndarray:
    x=np.array(x,dtype=float)
    span=np.ptp(x)
    return (x-x.min())/span if span>1e-12 else np.zeros_like(x)

def pagerank(trans: sparse.csr_matrix, restart: np.ndarray, alpha: float = .82,
             tolerance: float = 1e-9, max_iter: int = 150) -> tuple[np.ndarray,int]:
    """Column-stochastic transition iteration; restart handles dangling nodes."""
    if trans.shape[0]!=trans.shape[1] or restart.shape!=(trans.shape[0],):
        raise ValueError("incompatible transition and restart")
    if not 0<alpha<1 or max_iter<1 or tolerance<=0:
        raise ValueError("invalid PageRank parameters")
    restart=np.asarray(restart,dtype=float)
    if np.any(restart<0) or not np.isfinite(restart).all() or restart.sum()<=0:
        raise ValueError("restart must have nonnegative finite mass")
    reset=restart/restart.sum()
    p=reset.copy()
    dangling=np.asarray(trans.sum(axis=0)).ravel()<=1e-12
    for iteration in range(1,max_iter+1):
        q=alpha*(trans@p + p[dangling].sum()*reset)+(1-alpha)*reset
        if np.linalg.norm(q-p,ord=1)<tolerance:
            return q/np.sum(q),iteration
        p=q
    return p/np.sum(p),max_iter

class Ranker:
    def __init__(self, items: tuple[Resource,...], train: tuple[Event,...], seed: int = 42):
        if not items or not train:
            raise ValueError("Need catalog and training interactions")
        self.items=items
        self.users=tuple(sorted({e.user for e in train}))
        self.item_index={r.id:i for i,r in enumerate(items)}
        self.user_index={u:i for i,u in enumerate(self.users)}
        self.train=train
        self.n=len(items); self.m=len(self.users); self.t=len(TOPICS)
        self.x=np.array([[float(t in r.topics) for t in TOPICS] for r in items])
        self.x/=np.maximum(1,np.linalg.norm(self.x,axis=1,keepdims=True))
        self.mat=sparse.csr_matrix((np.ones(len(train)), ([self.user_index[e.user] for e in train],
                                                          [self.item_index[e.item] for e in train])),
                                   shape=(self.m,self.n))
        self.pop=np.asarray(self.mat.sum(axis=0)).ravel()
        self.topic_cols={t:i for i,t in enumerate(TOPICS)}
        self.history={u:set() for u in self.users}
        for e in train:
            self.history[e.user].add(self.item_index[e.item])
        # Heterogeneous learner ↔ resource ↔ concept graph, weighted undirected edges.
        ut=sparse.csr_matrix((self.m,self.t))
        tags=sparse.csr_matrix(self.x*.7)
        adjacency=sparse.bmat([[None,self.mat,ut],[self.mat.T,None,tags],[ut.T,tags.T,None]],format="csr")
        degrees=np.asarray(adjacency.sum(axis=0)).ravel()
        self.trans=(adjacency @ sparse.diags(np.divide(1.,degrees,out=np.zeros_like(degrees),where=degrees>0))).tocsr()
        # Truncated SVD fits binary train-only interactions; vectors reconstruct ranking signals.
        rank=max(1,min(16,self.n-1,self.m-1))
        self.svd=TruncatedSVD(n_components=rank,random_state=seed,n_iter=7)
        self.user_factors=self.svd.fit_transform(self.mat)
        self.item_factors=self.svd.components_.T

    def _profile(self,user: str|None,topics: tuple[str,...]) -> np.ndarray:
        x=np.zeros(self.t)
        if user in self.history:
            x=self.x[sorted(self.history[user])].mean(axis=0)
        if topics:
            for topic in topics:
                if topic not in self.topic_cols:
                    raise ValueError(f"Unknown topic: {topic}")
                x[self.topic_cols[topic]]+=.75
        norm=np.linalg.norm(x)
        return x/norm if norm else x

    def raw_scores(self,user: str|None,topics: tuple[str,...]=()) -> dict[str,np.ndarray]:
        profile=self._profile(user,topics)
        if user not in self.user_index and not topics:
            pop=_scale(self.pop)
            return {method:pop.copy() for method in METHODS}
        content=self.x @ profile
        reset=np.zeros(self.m+self.n+self.t)
        if user in self.user_index:
            reset[self.user_index[user]]=1.
        if topics:
            for topic in topics:
                reset[self.m+self.n+self.topic_cols[topic]]+=1/len(topics)
        if reset.sum()==0:
            reset[self.m:self.m+self.n]=self.pop+.5
        graph,_=pagerank(self.trans,reset)
        graph=graph[self.m:self.m+self.n]
        if user in self.user_index:
            latent=self.item_factors @ self.user_factors[self.user_index[user]]
        else:
            latent=content*self.pop**.15 if np.any(profile) else self.pop.copy()
        pop=_scale(self.pop)
        graph=_scale(graph)
        content=_scale(content)
        latent=_scale(latent)
        if user in self.user_index:
            hybrid=.42*graph+.38*latent+.18*content+.02*pop
        else:
            hybrid=.65*content+.20*graph+.15*pop if topics else pop
        return dict(popularity=pop,content=content,graph=graph,collaborative=latent,hybrid=hybrid)

    def recommend(self,user: str|None=None,topics: tuple[str,...]=(),k: int=10,
                  method: str="hybrid",level: str|None=None) -> list[Recommendation]:
        if not 1<=k<=50: raise ValueError("k must be between 1 and 50")
        if method not in METHODS: raise ValueError("Unknown method")
        scores=self.raw_scores(user,topics)[method]
        seen=self.history.get(user,set())
        eligible=[i for i in range(self.n) if i not in seen and (level is None or self.items[i].level==level)]
        order=sorted(eligible,key=lambda i:(-scores[i],self.items[i].id))[:k]
        profile=self._profile(user,topics)
        output=[]
        for i in order:
            r=self.items[i]
            reasons=[]
            matching=sorted(r.topics,key=lambda t:-profile[self.topic_cols[t]])
            if method != "popularity" and matching and profile[self.topic_cols[matching[0]]] > 0:
                reasons.append(f"Matches interest in {matching[0]}")
            if seen and method in ("graph","hybrid","content"):
                nearest=max(sorted(seen),key=lambda j:float(self.x[j]@self.x[i]))
                if self.x[nearest]@self.x[i]>0:
                    reasons.append(f"Related to previously completed resource {self.items[nearest].id}: {self.items[nearest].title}")
            if method in ("collaborative","hybrid") and user in self.user_index:
                reasons.append("Includes collaborative signal from synthetic learner-resource interaction matrix")
            if method in ("graph","hybrid") and user in self.user_index:
                reasons.append("Includes graph-walk score from learner, resource and topic connections")
            elif method in ("graph","hybrid") and topics:
                reasons.append("Includes graph-walk score seeded by selected concept nodes")
            if not reasons:
                reasons.append(f"Catalog popularity signal: {int(self.pop[i])} training interactions")
            output.append(Recommendation(r.id,r.title,r.topics,r.level,r.format,r.duration,
                                         round(float(scores[i]),6),tuple(reasons)))
        return output
