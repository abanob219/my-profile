from __future__ import annotations
from pathlib import Path
import subprocess, sys, tempfile, unittest
import numpy as np
from scipy import sparse
from fastapi.testclient import TestClient
from graphlens.data import generate, save, load, Event, Dataset
from graphlens.model import Ranker, pagerank, METHODS
from graphlens.eval import at_k, evaluate
from graphlens.service import create_app

class DataTests(unittest.TestCase):
    def setUp(self): self.data=generate(seed=19,users=30,catalog=80,sessions=10)
    def test_generator_seed(self):
        self.assertEqual(self.data,generate(19,30,80,10))
        self.assertNotEqual(self.data,generate(20,30,80,10))
    def test_unique_events_and_catalog(self):
        ids={r.id for r in self.data.items}
        self.assertEqual(len(ids),80)
        self.assertEqual(len(self.data.events),300)
        self.assertEqual(len({(e.user,e.item) for e in self.data.events}),300)
        self.assertTrue(all(e.item in ids for e in self.data.events))
    def test_temporal_split(self):
        train,test=self.data.split(7)
        self.assertEqual((len(train),len(test)),(210,90))
        self.assertLess(max(e.session for e in train),min(e.session for e in test))
        self.assertFalse(set(train)&set(test))
    def test_bad_parameters(self):
        with self.assertRaises(ValueError):generate(users=1)
        with self.assertRaises(ValueError):self.data.split(10)
    def test_round_trip_and_corruption(self):
        import json
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/"d.json"
            save(self.data,path)
            self.assertEqual(load(path),self.data)
            raw=json.loads(path.read_text());raw["events"][0]["item"]="unknown";path.write_text(json.dumps(raw))
            with self.assertRaises(ValueError):load(path)

class PageRankTests(unittest.TestCase):
    def test_personalized_two_node(self):
        g=sparse.csr_matrix([[0,1],[1,0]])
        p,it=pagerank(g,np.array([1.,0.]),alpha=.8)
        np.testing.assert_allclose(p,[1/1.8,.8/1.8],atol=1e-7)
        self.assertTrue(1<=it<=150)
    def test_dangling_preserves_mass(self):
        g=sparse.csr_matrix([[0,0,0],[1,0,0],[0,0,0]])
        p,_=pagerank(g,np.array([1.,0.,0.]))
        self.assertAlmostEqual(p.sum(),1.)
        self.assertTrue(np.all(p>=0))
        self.assertEqual(p[2],0)
    def test_bad_restart(self):
        g=sparse.eye(2,format="csr")
        for x in (np.ones(3),np.zeros(2),np.array([1.,-1.])):
            with self.assertRaises(ValueError):pagerank(g,x)
    def test_invalid_alpha(self):
        with self.assertRaises(ValueError):pagerank(sparse.eye(2,format="csr"),np.ones(2),alpha=1.1)

class RankTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data=generate(23,30,80,10)
        cls.train,cls.test=cls.data.split(7)
        cls.model=Ranker(cls.data.items,cls.train,23)
    def test_transition_stochastic(self):
        sums=np.asarray(self.model.trans.sum(axis=0)).ravel()
        self.assertTrue(np.all(np.isclose(sums,1)|np.isclose(sums,0)))
    def test_all_methods_unique_unseen_ordered(self):
        u="L000";seen={e.item for e in self.train if e.user==u}
        for method in METHODS:
            with self.subTest(method=method):
                recs=self.model.recommend(u,k=10,method=method)
                self.assertEqual(len(recs),10)
                self.assertEqual(len({r.id for r in recs}),10)
                self.assertTrue(all(r.id not in seen and r.reasons and 0<=r.score<=1 for r in recs))
                self.assertEqual(list(recs),sorted(recs,key=lambda r:-r.score))
    def test_deterministic(self):
        m2=Ranker(self.data.items,self.train,23)
        self.assertEqual(m2.recommend("L002"),self.model.recommend("L002"))
    def test_cold_start(self):
        recs=self.model.recommend(topics=("Linear Algebra",),k=8)
        self.assertTrue(all("Linear Algebra" in r.topics for r in recs))
        fallback=self.model.recommend()
        self.assertEqual(fallback,self.model.recommend(method="popularity"))
    def test_filters(self):
        self.assertTrue(all(r.level=="advanced" for r in self.model.recommend("L001",level="advanced")))
    def test_validation(self):
        for kwargs in (dict(k=0),dict(k=51),dict(method="unknown"),dict(topics=("unknown",))):
            with self.assertRaises(ValueError):self.model.recommend(**kwargs)
    def test_no_heldout_leakage(self):
        # Mutate all test events; model fits exactly the original train data and must not change.
        held=tuple(Event(e.user,self.data.items[0].id,e.session) for e in self.test)
        modified=Dataset(self.data.items, self.train+held, self.data.seed,self.data.sessions)
        train2,_=modified.split(7)
        model2=Ranker(modified.items,train2,self.data.seed)
        self.assertEqual(model2.recommend("L005"),self.model.recommend("L005"))

class EvaluationTests(unittest.TestCase):
    def test_metrics_known_example(self):
        result=at_k(["x","b","a","q"],{"a","b","c"},3)
        self.assertAlmostEqual(result["precision"],2/3)
        self.assertAlmostEqual(result["recall"],2/3)
        self.assertAlmostEqual(result["mrr"],.5)
        self.assertEqual(result["hit_rate"],1.)
        self.assertGreater(result["ndcg"],0)
        self.assertLess(result["ndcg"],1)
    def test_eval_all_methods_and_ranges(self):
        result=evaluate(generate(4,24,60,10),7,5)
        self.assertEqual(set(result["metrics"]),set(METHODS))
        self.assertEqual(result["train_events"],168)
        self.assertTrue(all(0<=value<=1 for m in result["metrics"].values() for value in m.values()))
    def test_no_hit(self):
        self.assertTrue(all(v==0 for v in at_k(["a"],{"b"},1).values()))

class ApiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):cls.client=TestClient(create_app(4,24,65,10,7))
    def test_endpoints(self):
        for p in ("/","/static/app.js","/v1/health","/v1/options","/v1/catalog","/v1/evaluation","/docs"):
            with self.subTest(path=p):self.assertEqual(self.client.get(p).status_code,200)
    def test_recommendation_and_history(self):
        response=self.client.post("/v1/recommend",json={"user":"L000","method":"hybrid","k":5})
        self.assertEqual(response.status_code,200)
        hist={r["id"] for r in self.client.get("/v1/users/L000/history").json()["items"]}
        recs=response.json()["recommendations"]
        self.assertEqual(len(recs),5)
        self.assertTrue(all(r["id"] not in hist for r in recs))
    def test_cold_start(self):
        result=self.client.post("/v1/recommend",json={"topics":["C++"],"k":5})
        self.assertEqual(result.status_code,200)
        self.assertEqual(result.json()["mode"],"cold_start")
        self.assertTrue(all("C++" in r["topics"] for r in result.json()["recommendations"]))
    def test_bad_inputs(self):
        for body,status in (({"user":"missing"},404),({"method":"unknown"},422),({"k":51},422),({"topics":["unknown"]},422),({"level":"unknown"},422)):
            self.assertEqual(self.client.post("/v1/recommend",json=body).status_code,status)
    def test_catalog_pagination(self):
        r=self.client.get("/v1/catalog?limit=3&offset=2").json()
        self.assertEqual(len(r["items"]),3)
        self.assertEqual(r["total"],65)
        self.assertEqual(self.client.get("/v1/catalog?topic=unknown").status_code,422)

class CliTests(unittest.TestCase):
    def test_cli_entrypoint(self):
        import json
        result=subprocess.run([sys.executable,"-m","graphlens","--users","20","--catalog","60","--sessions","10","--cutoff","7","recommend","--topic","Python","--k","3"],capture_output=True,text=True,check=True)
        self.assertEqual(len(json.loads(result.stdout)),3)

if __name__=="__main__":unittest.main()
