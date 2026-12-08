from pathlib import Path
import pandas as pd, joblib
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder,StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier,RandomForestRegressor
from sklearn.cluster import KMeans
from sklearn.metrics import classification_report,mean_absolute_error
ROOT=Path(__file__).resolve().parents[2]; OUT=ROOT/"outputs/machine_learning"; ART=ROOT/"artifacts"; OUT.mkdir(parents=True,exist_ok=True); ART.mkdir(exist_ok=True)
def main():
 d=pd.read_csv(ROOT/"data/customers.csv"); cols=["age","city","tenure_months","monthly_spend","support_calls"]; X=d[cols]; y=d.churn
 num=["age","tenure_months","monthly_spend","support_calls"]; cat=["city"]
 prep=ColumnTransformer([("num",Pipeline([("imp",SimpleImputer(strategy="median")),("scale",StandardScaler())]),num),("cat",Pipeline([("imp",SimpleImputer(strategy="most_frequent")),("oh",OneHotEncoder(handle_unknown="ignore"))]),cat)])
 Xtr,Xte,ytr,yte=train_test_split(X,y,test_size=.25,random_state=42,stratify=y)
 clf=Pipeline([("prep",prep),("model",RandomForestClassifier(n_estimators=100,random_state=42))]); clf.fit(Xtr,ytr)
 (OUT/"churn_report.txt").write_text(classification_report(yte,clf.predict(Xte),zero_division=0)); joblib.dump(clf,ART/"churn_model.joblib")
 # Demonstration target is synthetic: not actual company revenue.
 yr=d.monthly_spend*1.8+d.tenure_months*100; a,b,ya,yb=train_test_split(X,yr,test_size=.25,random_state=42)
 reg=Pipeline([("prep",prep),("model",RandomForestRegressor(n_estimators=80,random_state=42))]); reg.fit(a,ya)
 (OUT/"revenue_mae.txt").write_text(str(mean_absolute_error(yb,reg.predict(b)))); joblib.dump(reg,ART/"revenue_model.joblib")
 z=d[["tenure_months","monthly_spend","support_calls"]]; d["segment"]=KMeans(n_clusters=3,n_init=10,random_state=42).fit_predict(StandardScaler().fit_transform(z)); d.to_csv(OUT/"customer_segments.csv",index=False)
 print("Module 2 complete. Models and reports saved. Small synthetic dataset: metrics are for practice only.")
if __name__=="__main__": main()
