from pathlib import Path
import json, importlib, sys
ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT)); rag=importlib.import_module("modules.05_rag_assistant.run")
rows=[json.loads(x) for x in (ROOT/"data/golden.jsonl").read_text().splitlines() if x.strip()]
results=[]
for row in rows:
    hits=rag.search(row["question"],top_k=5)
    expected=set(row["source"])
    found={x["source"] for x in hits}
    hit=(bool(expected) and bool(expected & found)) if row["type"]!="multi_chunk" else expected.issubset(found)
    hit=hit if expected else not hits
    results.append({"type":row["type"],"question":row["question"],"expected_sources":sorted(expected),"hit_at_5":bool(hit),"retrieved_sources":[x["source"] for x in hits]})
report={"questions":len(results),"hit_at_5":sum(x["hit_at_5"] for x in results)/max(len(results),1),"note":"Retrieval hit-rate only; not RAGAS faithfulness/answer relevancy/context precision/recall.","results":results}
(ROOT/"outputs").mkdir(exist_ok=True); (ROOT/"outputs/rag_retrieval_evaluation.json").write_text(json.dumps(report,indent=2)); print(json.dumps(report,indent=2))
