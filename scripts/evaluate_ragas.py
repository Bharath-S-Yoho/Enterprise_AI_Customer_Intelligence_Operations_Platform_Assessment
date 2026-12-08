from pathlib import Path
import json, sys, os
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import importlib
rag=importlib.import_module("modules.05_rag_assistant.run")

def main():
    try:
        from datasets import Dataset
        from ragas import evaluate
        from ragas.metrics import faithfulness, answer_relevancy, context_precision, context_recall
    except ImportError as exc:
        raise SystemExit("Install optional packages: pip install ragas datasets") from exc
    path=ROOT/"data/golden_20.jsonl"
    rows=[json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]
    questions=[]; answers=[]; contexts=[]; truths=[]
    for row in rows:
        hits=rag.search(row["question"],top_k=5)
        questions.append(row["question"])
        answers.append(rag.answer(row["question"]))
        contexts.append([x["text"] for x in hits] or [rag.FALLBACK])
        truths.append(row["ground_truth"])
    dataset=Dataset.from_dict({"question":questions,"answer":answers,
                               "contexts":contexts,"ground_truth":truths})
    result=evaluate(dataset,metrics=[faithfulness,answer_relevancy,context_precision,context_recall])
    report={"questions":len(rows),"metrics":result.to_pandas().mean(numeric_only=True).to_dict(),
            "note":"Scores are produced by the configured RAGAS evaluator; review evaluator model and dataset before reporting."}
    out=ROOT/"outputs"; out.mkdir(exist_ok=True)
    (out/"ragas_evaluation.json").write_text(json.dumps(report,indent=2,default=float))
    print(json.dumps(report,indent=2,default=float))
if __name__=="__main__":
    main()
