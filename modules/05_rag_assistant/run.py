from pathlib import Path
import re
from collections import Counter
from sklearn.feature_extraction.text import TfidfVectorizer, ENGLISH_STOP_WORDS
from sklearn.metrics.pairwise import cosine_similarity

ROOT = Path(__file__).resolve().parents[2]
DOC_DIR = ROOT / "documents"
FALLBACK = "I don't have information on that."

def load_documents():
    docs = []
    for path in sorted(DOC_DIR.glob("*.txt")):
        text = path.read_text(encoding="utf-8")
        for page_no, paragraph in enumerate([p.strip() for p in text.split("\n\n") if p.strip()], 1):
            docs.append({"id": f"{path.name}:{page_no}", "source": path.name,
                         "page": page_no, "text": paragraph})
    return docs

def _tokens(text):
    return [t for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in ENGLISH_STOP_WORDS]

def _bm25_scores(query, docs):
    tokens = [_tokens(d["text"]) for d in docs]
    if not tokens: return []
    q = set(_tokens(query)); avgdl = sum(map(len, tokens)) / max(len(tokens), 1)
    df = Counter(t for doc in tokens for t in set(doc)); scores = []
    for doc in tokens:
        dl = len(doc); counts = Counter(doc); score = 0.0
        for term in q:
            if term not in counts: continue
            idf = __import__("math").log(1 + (len(tokens)-df[term]+0.5)/(df[term]+0.5))
            tf = counts[term]; score += idf * (tf*2.2)/(tf + 1.2*(0.25+0.75*dl/max(avgdl,1)))
        scores.append(score)
    return scores

def search(query, top_k=5, use_bm25=True, use_reranker=False, department=None, year=None):
    docs = load_documents()
    if department or year:
        docs = [d for d in docs if (not department or department.lower() in (d["source"]+" "+d["text"]).lower())
                and (not year or str(year) in (d["source"]+" "+d["text"]))]
    if not docs: return []
    corpus = [d["text"] for d in docs]
    vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1,2))
    matrix = vectorizer.fit_transform(corpus + [query])
    vector_scores = cosine_similarity(matrix[-1], matrix[:-1]).ravel()
    vector_order = [int(i) for i in vector_scores.argsort()[::-1] if vector_scores[i] > 0]
    bm25_scores = _bm25_scores(query, docs) if use_bm25 else [0.0]*len(docs)
    bm25_order = [i for i in sorted(range(len(docs)), key=lambda i: bm25_scores[i], reverse=True) if bm25_scores[i] > 0]
    fused = {}
    for rank, idx in enumerate(vector_order, 1): fused[idx] = fused.get(idx, 0) + 1/(60+rank)
    if use_bm25:
        for rank, idx in enumerate(bm25_order, 1): fused[idx] = fused.get(idx, 0) + 1/(60+rank)
    ranked = sorted(fused, key=fused.get, reverse=True)
   
    if use_reranker:
        qterms = set(_tokens(query))
        ranked.sort(key=lambda i: (len(qterms & set(_tokens(docs[i]["text"]))), fused[i]), reverse=True)
    return [{**docs[i], "score": float(fused[i])} for i in ranked[:top_k] if fused[i] > 0]

def answer(query, top_k=5, threshold=0.0):
    results = search(query, top_k=top_k)
    if not results or results[0]["score"] <= threshold:
        return FALLBACK
    best = results[0]
    return f'{best["text"]} [Source: {best["source"]}, Page {best["page"]}]'

def validate_citations(text, retrieved):
    allowed = {f'{x["source"]}, Page {x["page"]}' for x in retrieved}
    found = re.findall(r"\[Source: ([^\]]+)\]", text)
    return bool(found) and all(x in allowed for x in found)

def fit_context(chunks, budget=1200):
    kept=[]; used=0
    for item in chunks:
        words=len(item["text"].split())
        if used+words > budget: continue
        kept.append(item); used += words
    return kept

def main():
    results=search("What does the refund policy say?")
    print("Search results:", results)
    print("Answer:", answer("What does the refund policy say?"))
if __name__ == "__main__": main()
