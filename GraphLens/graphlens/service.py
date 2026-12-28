"""Local request interface. No external network, database or third-party model."""
from dataclasses import asdict
from pathlib import Path
from fastapi import FastAPI, HTTPException, Query
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from .data import generate, TOPICS, LEVELS
from .model import Ranker, METHODS
from .eval import evaluate

ROOT=Path(__file__).resolve().parent.parent

class Request(BaseModel):
    user: str | None = None
    topics: list[str] = Field(default_factory=list,max_length=10)
    k: int = Field(default=10,ge=1,le=50)
    method: str = "hybrid"
    level: str | None = None

def create_app(seed:int=42,users:int=120,catalog:int=180,sessions:int=16,cutoff:int=12)->FastAPI:
    dataset=generate(seed,users,catalog,sessions)
    train,_=dataset.split(cutoff)
    ranker=Ranker(dataset.items,train,seed)
    results=evaluate(dataset,cutoff,10)
    app=FastAPI(title="GraphLens",description="Synthetic educational resource recommendation prototype",version="1.0.0")
    @app.get("/v1/health")
    def health():
        return {"status":"ready","seed":seed,"catalog_size":len(dataset.items),"learners":len(ranker.users),
                "train_events":len(train),"cutoff":cutoff}
    @app.get("/v1/options")
    def options():
        return {"users":ranker.users,"topics":TOPICS,"levels":LEVELS,"methods":METHODS}
    @app.get("/v1/catalog")
    def catalog_entries(topic: str | None=None, offset:int=Query(0,ge=0), limit:int=Query(25,ge=1,le=100)):
        if topic and topic not in TOPICS: raise HTTPException(422,"Unknown topic")
        selected=[r for r in dataset.items if not topic or topic in r.topics]
        return {"total":len(selected),"items":[asdict(r) for r in selected[offset:offset+limit]]}
    @app.get("/v1/users/{user}/history")
    def user_history(user:str):
        if user not in ranker.user_index: raise HTTPException(404,"Unknown synthetic learner")
        return {"user":user,"items":[asdict(ranker.items[i]) for i in sorted(ranker.history[user])]}
    @app.post("/v1/recommend")
    def recommend(req:Request):
        if req.user and req.user not in ranker.user_index: raise HTTPException(404,"Unknown synthetic learner; omit user for cold start")
        if req.level and req.level not in LEVELS: raise HTTPException(422,"Unknown level")
        try:
            recs=ranker.recommend(req.user,tuple(dict.fromkeys(req.topics)),req.k,req.method,req.level)
        except ValueError as e: raise HTTPException(422,str(e))
        return {"mode":"known_learner" if req.user else "cold_start", "method":req.method,
                "recommendations":[asdict(r) for r in recs],
                "score_note":"Relative ranking score, not a probability; comparison only within one request."}
    @app.get("/v1/evaluation")
    def evaluation(): return results
    @app.get("/")
    def home(): return FileResponse(ROOT/"static"/"index.html")
    app.mount("/static",StaticFiles(directory=ROOT/"static"),name="static")
    return app

app=create_app()
