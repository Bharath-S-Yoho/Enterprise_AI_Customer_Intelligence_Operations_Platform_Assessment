from fastapi import FastAPI, HTTPException, Depends, Header, Request
from fastapi.responses import StreamingResponse, HTMLResponse, JSONResponse
from pydantic import BaseModel, Field
from pathlib import Path
from typing import Optional
from collections import defaultdict, deque
import importlib, joblib, os, time
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
try:
    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env")
except ImportError:
    pass

app = FastAPI(title="Enterprise AI Customer Intelligence API", version="0.3")
_REQUESTS = defaultdict(deque)

@app.middleware("http")
async def demo_rate_limit(request: Request, call_next):
    if request.url.path not in ("/health", "/"):
        key = request.client.host if request.client else "unknown"
        now = time.monotonic()
        bucket = _REQUESTS[key]
        while bucket and now - bucket[0] > 60:
            bucket.popleft()
        if len(bucket) >= 60:
            return JSONResponse(status_code=429, content={"detail": "Rate limit exceeded. Try again in one minute."})
        bucket.append(now)
    return await call_next(request)

def mod(name):
    return importlib.import_module(name)

class TextIn(BaseModel):
    text: str = Field(min_length=3)
class QueryIn(BaseModel):
    query: str = Field(min_length=2)
class ChurnIn(BaseModel):
    age: int = Field(ge=18, le=100)
    city: str
    tenure_months: int = Field(ge=0)
    monthly_spend: float = Field(ge=0)
    support_calls: int = Field(ge=0)
class AgentIn(BaseModel):
    action: str
    arguments: dict = Field(default_factory=dict)
class GoalIn(BaseModel):
    goal: str = Field(min_length=3)
    user_id: str = "demo"
class ApprovalIn(BaseModel):
    approved: bool

def require_api_key(x_api_key: Optional[str] = Header(default=None)):
    expected = os.getenv("API_KEY")
    # Local training mode permits requests when API_KEY is unset.
    if expected and x_api_key != expected:
        raise HTTPException(401, "Invalid or missing API key")
    return True

@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/predict/churn", dependencies=[Depends(require_api_key)])
def churn(payload: ChurnIn):
    p = ROOT / "artifacts/churn_model.joblib"
    if not p.exists():
        raise HTTPException(400, "Run the machine-learning module first.")
    model = joblib.load(p)
    row = pd.DataFrame([payload.model_dump()])
    return {"prediction": int(model.predict(row)[0]), "probability": float(model.predict_proba(row)[0][1])}

@app.post("/predict/ticket", dependencies=[Depends(require_api_key)])
def ticket(x: TextIn):
    p = ROOT / "artifacts/ticket_classifier.joblib"
    if not p.exists():
        raise HTTPException(400, "Run the NLP module first.")
    nlp = mod("modules.03_nlp_deep_learning.run")
    return {"category": str(joblib.load(p).predict([x.text])[0]),
            "priority": nlp.priority(x.text), "intent": nlp.intent(x.text)}

@app.post("/analyze/document", dependencies=[Depends(require_api_key)])
def document(x: TextIn):
    return mod("modules.04_document_analyser.run").analyse_text(x.text).model_dump()

@app.post("/search", dependencies=[Depends(require_api_key)])
def search(x: QueryIn):
    return {"results": mod("modules.05_rag_assistant.run").search(x.query)}

@app.post("/chat", dependencies=[Depends(require_api_key)])
def chat(x: QueryIn):
    rag = mod("modules.05_rag_assistant.run")
    results = rag.search(x.query)
    return {"answer": rag.answer(x.query),
            "sources": [{"file": r["source"], "page": r["page"], "snippet": r["text"][:240]} for r in results],
            "streaming": False}

@app.post("/chat/stream", dependencies=[Depends(require_api_key)])
def chat_stream(x: QueryIn):
    text = mod("modules.05_rag_assistant.run").answer(x.query)
    def chunks():
        for word in text.split():
            yield word + " "
    return StreamingResponse(chunks(), media_type="text/plain")

@app.post("/ask", dependencies=[Depends(require_api_key)])
def ask(x: QueryIn):
    rag = mod("modules.05_rag_assistant.run")
    sources = rag.search(x.query)
    answer = rag.answer(x.query)
    return {"answer": answer,
            "sources": [{"file": s["source"], "page": s["page"], "snippet": s["text"][:240]} for s in sources],
            "confidence": float(sources[0]["score"]) if sources else 0.0}

@app.post("/agent/run", dependencies=[Depends(require_api_key)])
def agent(x: AgentIn):
    a = mod("modules.06_ai_agent.run")
    try:
        result = a.execute_tool(x.action, x.arguments)
        if isinstance(result, dict) and result.get("error"):
            raise HTTPException(422, result["error"])
        return {"result": result}
    except TypeError as exc:
        raise HTTPException(422, str(exc))

@app.post("/agent/goal", dependencies=[Depends(require_api_key)])
def agent_goal(x: GoalIn):
    result = mod("modules.06_ai_agent.run").run_goal(x.goal, user_id=x.user_id)
    if result.get("status") == "rate_limited":
        raise HTTPException(429, result["answer"])
    return result

@app.get("/pending-actions", dependencies=[Depends(require_api_key)])
def pending_actions():
    return {"pending_actions": mod("modules.06_ai_agent.run").list_pending()}

@app.post("/pending-actions/{action_id}/approve", dependencies=[Depends(require_api_key)])
def approve_action(action_id: str):
    result = mod("modules.06_ai_agent.run").approve(action_id, True)
    if "error" in result:
        raise HTTPException(404, result["error"])
    return result

@app.post("/pending-actions/{action_id}/reject", dependencies=[Depends(require_api_key)])
def reject_action(action_id: str):
    result = mod("modules.06_ai_agent.run").approve(action_id, False)
    if "error" in result:
        raise HTTPException(404, result["error"])
    return result

@app.post("/agent/approve/{action_id}", dependencies=[Depends(require_api_key)])
def approval(action_id: str, body: ApprovalIn):
    result = mod("modules.06_ai_agent.run").approve(action_id, body.approved)
    if "error" in result:
        raise HTTPException(404, result["error"])
    return result

@app.get("/runs/{run_id}", dependencies=[Depends(require_api_key)])
def get_run(run_id: str):
    result = mod("modules.06_ai_agent.run").get_run(run_id)
    if not result:
        raise HTTPException(404, "Run not found")
    return result

@app.get("/usage", dependencies=[Depends(require_api_key)])
def usage(user_id: str = "demo"):
    return mod("modules.06_ai_agent.run").get_usage(user_id)

@app.get("/", response_class=HTMLResponse)
def home():
    return """
    <!doctype html><html><head><title>Enterprise AI Agent</title>
    <style>body{font:16px Arial;max-width:900px;margin:35px auto;padding:0 16px}
    textarea,input{width:100%;padding:10px;margin:6px 0}button{padding:10px 16px;margin:4px}
    pre{white-space:pre-wrap;background:#f3f4f6;padding:12px;border-radius:8px}
    .step{border-left:3px solid #64748b;padding:8px;margin:8px 0}</style></head>
    <body><h2>Business Operations Agent</h2>
    <p>Enter a supported business goal. Write/send actions pause for approval.</p>
    <textarea id="goal" rows="3">What were March sales and what is 12% of that?</textarea>
    <button onclick="runGoal()">Run goal</button><div id="steps"></div><h3>Pending approvals</h3>
    <button onclick="loadPending()">Refresh pending actions</button><div id="pending"></div>
    <script>
    async function runGoal(){
      const r=await fetch('/agent/goal',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({goal:document.getElementById('goal').value,user_id:'demo'})});
      const d=await r.json(); let h='<h3>Final answer</h3><pre>'+JSON.stringify(d.answer||d.detail,null,2)+'</pre>';
      (d.steps||[]).forEach(s=>{h+='<div class="step"><b>Step '+s.step+'</b><p>Thought: '+s.thought+'</p><p>Action: '+s.action+'</p><p>Observation: <pre>'+JSON.stringify(s.observation,null,2)+'</pre></p></div>'});
      document.getElementById('steps').innerHTML=h; loadPending();
    }
    async function loadPending(){
      const r=await fetch('/pending-actions');const d=await r.json();
      document.getElementById('pending').innerHTML=(d.pending_actions||[]).map(a=>'<div class="step">'+a.action+' '+a.id+
      ' <button onclick="resolveAction(\\''+a.id+'\\',true)">Approve</button><button onclick="resolveAction(\\''+a.id+'\\',false)">Reject</button></div>').join('')||'No pending actions';
    }
    async function resolveAction(id,yes){await fetch('/pending-actions/'+id+'/'+(yes?'approve':'reject'),{method:'POST'});loadPending()}
    </script></body></html>
    """
