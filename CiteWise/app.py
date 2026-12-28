from __future__ import annotations
import io, os, uuid, threading, re
from pathlib import Path
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from pypdf import PdfReader
from engine import Index, Passage, Metrics, load_demo, chunks, ROOT
app=FastAPI(title="CiteWise",version="0.1.0",description="Local source-grounded document assistant")
app.mount("/static",StaticFiles(directory=ROOT/"static"),name="static")
demo=Index(load_demo())
# In-memory, single-user localhost demonstration; uploaded text is not persisted.
uploads={}
lock=threading.Lock()
metrics=Metrics()
def llm_available(): return bool(os.getenv("OPENAI_API_KEY") and os.getenv("OPENAI_MODEL"))
class Question(BaseModel):
    question: str=Field(min_length=3,max_length=500)
    collection: str="demo"
    generate: bool=False
@app.get("/",include_in_schema=False)
def home():return FileResponse(ROOT/"static/index.html")
@app.get("/api/health")
def health():return {"status":"ok","demo_passages":len(demo.passages),"optional_llm":llm_available()}
@app.get("/api/metrics")
def statistics():return metrics.snapshot()
@app.post("/api/ask")
def ask(q:Question):
    s=q.question.strip()
    if len(s)<3:raise HTTPException(422,"Enter a longer question.")
    if q.collection=="demo":index=demo
    else:
        with lock:index=uploads.get(q.collection)
        if index is None:raise HTTPException(404,"Document expired. Upload it again.")
    if q.generate and not llm_available():raise HTTPException(400,"LLM mode not configured. Use local mode.")
    result=index.answer(s,generate=q.generate)
    metrics.record(result)
    return result
@app.post("/api/upload")
async def upload(file:UploadFile=File(...)):
    data=await file.read(8*1024*1024+1)
    if len(data)>8*1024*1024:raise HTTPException(413,"File exceeds 8 MB.")
    name=Path(file.filename or "document").name[:100]
    collection=uuid.uuid4().hex
    pages=[]
    if name.lower().endswith(".pdf"):
        try:
            reader=PdfReader(io.BytesIO(data))
            if reader.is_encrypted:raise ValueError("Encrypted")
            if len(reader.pages)>30:raise HTTPException(413,"Maximum 30 pages.")
            pages=[(f"Page {i+1}",p.extract_text() or "") for i,p in enumerate(reader.pages)]
        except HTTPException:raise
        except Exception:raise HTTPException(422,"Could not read PDF. Try a text-based, unencrypted PDF.")
    elif name.lower().endswith(".txt"):
        try:pages=[("Text document",data.decode("utf-8"))]
        except UnicodeDecodeError:raise HTTPException(422,"Use a UTF-8 text file.")
    else:raise HTTPException(415,"Only PDF and TXT files are supported.")
    if sum(len(t) for _,t in pages)>300000:raise HTTPException(413,"Extracted text is too long.")
    passages=[]
    for location,text in pages:
        for ix,part in enumerate(chunks(text)):
            if len(re.findall(r"\w+",part))>=3:
                passages.append(Passage(f"{collection}-{len(passages)+1}",name,f"{location} · passage {ix+1}",part))
                if len(passages)>300:raise HTTPException(413,"Document has too many passages.")
    if not passages:raise HTTPException(422,"No searchable text found. Scanned PDFs require OCR before upload.")
    try:index=Index(passages)
    except ValueError:raise HTTPException(422,"No searchable terms found.")
    with lock:
        if len(uploads)>=12:uploads.pop(next(iter(uploads)))
        uploads[collection]=index
    return {"collection":collection,"name":name,"passages":len(passages)}
@app.delete("/api/collections/{collection}")
def remove(collection:str):
    with lock:removed=uploads.pop(collection,None)
    if removed is None:raise HTTPException(404,"Collection not found.")
    return {"removed":True}
