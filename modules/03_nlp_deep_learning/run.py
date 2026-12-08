from pathlib import Path
import pandas as pd, joblib
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
ROOT=Path(__file__).resolve().parents[2]; OUT=ROOT/"outputs/nlp"; OUT.mkdir(parents=True,exist_ok=True)
def priority(text):
 return "high" if any(w in text.lower() for w in ["urgent","twice","deducted","not arrived"]) else "normal"
def intent(text):
 t=text.lower()
 if "refund" in t or "deducted" in t:return "refund"
 if "arrived" in t or "delivery" in t:return "delivery_status"
 if "login" in t or "password" in t:return "account_access"
 return "general_question"
def main():
 d=pd.read_csv(ROOT/"data/support_tickets.csv"); a,b,y,z=train_test_split(d.text,d.category,test_size=.5,random_state=42,stratify=d.category)
 model=Pipeline([("tfidf",TfidfVectorizer(ngram_range=(1,2))),("lr",LogisticRegression(max_iter=1000))]); model.fit(a,y)
 (OUT/"classification_report.txt").write_text(classification_report(z,model.predict(b),zero_division=0))
 (ROOT/"artifacts").mkdir(exist_ok=True); joblib.dump(model,ROOT/"artifacts/ticket_classifier.joblib")
 d["priority"]=d.text.apply(priority); d["intent"]=d.text.apply(intent); d.to_csv(OUT/"ticket_predictions.csv",index=False)
 print("Module 3 TF-IDF baseline complete. BERT/PyTorch are planned learning extensions.")
if __name__=="__main__":main()
