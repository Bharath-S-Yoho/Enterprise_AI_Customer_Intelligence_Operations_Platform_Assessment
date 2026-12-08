import re
from pydantic import BaseModel,Field
from typing import List
class DocumentAnalysis(BaseModel):
 candidate_name:str="Not found"
 skills:List[str]=Field(default_factory=list)
 experience_years:int=0
 strengths:List[str]=Field(default_factory=list)
 gaps:List[str]=Field(default_factory=list)
 note:str="Rule-based demo; verify extracted information manually."
def analyse_text(text):
 known=["Python","SQL","FastAPI","Machine Learning","Pandas","PyTorch"]
 skills=[s for s in known if s.lower() in text.lower()]
 n=re.search(r"(?:Candidate|Name)\s*:\s*([A-Za-z ]+)",text,re.I); e=re.search(r"(\d+)\s+years?",text,re.I)
 return DocumentAnalysis(candidate_name=n.group(1).strip() if n else "Not found",skills=skills,experience_years=int(e.group(1)) if e else 0,strengths=skills[:3],gaps=[] if skills else ["No listed skills detected"])
def main():
 sample="Candidate: Arun Kumar. Experience: 3 years. Skills: Python, SQL, FastAPI."
 print(analyse_text(sample).model_dump_json(indent=2))
if __name__=="__main__":main()
