import io
import unittest
import sys, types, os
from fastapi.testclient import TestClient
from pypdf import PdfWriter
from app import app
from engine import Index,load_demo,Passage,chunks,generate_answer
from evaluate import evaluate
from pathlib import Path
from unittest.mock import patch

class EngineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):cls.index=Index(load_demo())
    def test_result_status(self):
        r=self.index.answer("How many business days does the drug screening result take?")
        self.assertEqual(r["mode"],"retrieval")
        self.assertIn("three business days",r["answer"])
        self.assertEqual(r["citations"][0]["passage"] if "passage" in r["citations"][0] else r["citations"][0]["id"],"tlc-02")
    def test_cites_real_passages(self):
        r=self.index.answer("Where is the TLC vehicle inspection facility?")
        for c in r["citations"]:
            self.assertTrue(c["url"].startswith("https://"))
            self.assertIn(f'[{c["label"]}]',r["answer"])
            self.assertIn(c["id"],[p.id for p in self.index.passages])
    def test_abstains(self):
        r=self.index.answer("How to cook spaghetti carbonara?")
        self.assertEqual(r["mode"],"abstain");self.assertEqual(r["citations"],[])
    def test_chunk_overlap(self):
        c=list(chunks(" ".join(map(str,range(250)))))
        self.assertEqual(c[0].split()[-20:],c[1].split()[:20])
    def test_evaluation_floor(self):
        r=evaluate();self.assertGreaterEqual(r["recall_at_3"],.85);self.assertEqual(r["unsupported_abstention"],1)
    def test_mocked_provider_validates_inline_citations(self):
        hits=self.index.retrieve("How long does Labcorp take to transmit results?")
        fake=types.SimpleNamespace(OpenAI=lambda **kwargs:types.SimpleNamespace(responses=types.SimpleNamespace(create=lambda **unused:types.SimpleNamespace(output_text='{"answer":"Usually three business days [1].","citations":[1]}'))))
        with patch.dict(sys.modules,{"openai":fake}), patch.dict(os.environ,{"OPENAI_MODEL":"fake-model"}):
            answer, ids=generate_answer("How long?",hits)
        self.assertIn("[1]",answer);self.assertEqual(ids,[1])
    def test_mocked_provider_rejects_uncited_answer(self):
        hits=self.index.retrieve("How long does Labcorp take to transmit results?")
        fake=types.SimpleNamespace(OpenAI=lambda **kwargs:types.SimpleNamespace(responses=types.SimpleNamespace(create=lambda **unused:types.SimpleNamespace(output_text='{"answer":"Invented claim [999].","citations":[999]}'))))
        with patch.dict(sys.modules,{"openai":fake}), patch.dict(os.environ,{"OPENAI_MODEL":"fake-model"}):
            with self.assertRaises(ValueError):generate_answer("How long?",hits)
    def test_provider_fallback(self):
        with patch("engine.generate_answer",side_effect=RuntimeError("fake provider failure")):
            r=self.index.answer("Where is vehicle inspection facility?",generate=True)
        self.assertEqual(r["mode"],"retrieval_fallback")
        self.assertGreater(len(r["citations"]),0)
    def test_no_provider(self):
        r=self.index.answer("How to make an appointment?")
        self.assertEqual(r["mode"],"retrieval")

class API(unittest.TestCase):
    def setUp(self):self.client=TestClient(app)
    def test_health(self):self.assertEqual(self.client.get("/api/health").json()["status"],"ok")
    def test_home(self):self.assertIn("CiteWise",self.client.get("/").text)
    def test_ask(self):
        r=self.client.post("/api/ask",json={"question":"How long does Labcorp transmit results?"})
        self.assertEqual(r.status_code,200);self.assertGreater(len(r.json()["citations"]),0)
    def test_missing_collection(self):
        self.assertEqual(self.client.post("/api/ask",json={"question":"test results", "collection":"missing"}).status_code,404)
    def test_invalid_question(self):self.assertEqual(self.client.post("/api/ask",json={"question":"a"}).status_code,422)
    def test_upload_and_delete(self):
        r=self.client.post("/api/upload",files={"file":("guide.txt",b"The solar rover battery has a 48 volt charging circuit and a replaceable lithium battery. The maintainer can inspect the charging indicator.","text/plain")})
        self.assertEqual(r.status_code,200)
        col=r.json()["collection"]
        answer=self.client.post("/api/ask",json={"question":"What voltage is the solar rover battery?","collection":col}).json()
        self.assertIn("48 volt",answer["answer"]);self.assertEqual(answer["citations"][0]["title"],"guide.txt")
        self.assertEqual(self.client.delete("/api/collections/"+col).status_code,200)
        self.assertEqual(self.client.post("/api/ask",json={"question":"solar rover battery", "collection":col}).status_code,404)
    def test_searchable_pdf_page_citation(self):
        path=Path(__file__).parent/"fixtures/sample.pdf"
        r=self.client.post("/api/upload",files={"file":("facility.pdf",path.read_bytes(),"application/pdf")})
        self.assertEqual(r.status_code,200)
        col=r.json()["collection"]
        result=self.client.post("/api/ask",json={"question":"How many soldering stations in orange workshop?","collection":col}).json()
        self.assertIn("three soldering stations",result["answer"])
        self.assertTrue(result["citations"][0]["location"].startswith("Page 2"))
        self.client.delete("/api/collections/"+col)
    def test_unsupported_file(self):
        self.assertEqual(self.client.post("/api/upload",files={"file":("image.jpg",b"fake","image/jpeg")}).status_code,415)
    def test_blank_pdf_rejected(self):
        w=PdfWriter();w.add_blank_page(width=100,height=100)
        stream=io.BytesIO();w.write(stream)
        self.assertEqual(self.client.post("/api/upload",files={"file":("blank.pdf",stream.getvalue(),"application/pdf")}).status_code,422)
    def test_metrics_aggregate(self):
        r=self.client.get("/api/metrics").json();self.assertIn("requests",r);self.assertNotIn("question",r)
if __name__=="__main__":unittest.main()
