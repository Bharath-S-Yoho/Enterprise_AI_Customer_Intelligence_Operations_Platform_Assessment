from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[2]; DATA=ROOT/"data"; OUT=ROOT/"outputs/data_engineering"; OUT.mkdir(parents=True,exist_ok=True)
def load_data():
    return pd.read_csv(DATA/"customers.csv"),pd.read_csv(DATA/"support_tickets.csv"),pd.read_json(DATA/"sales.json")
def clean_data(df):
    df=df.drop_duplicates().copy()
    for c in df.select_dtypes("object"): df[c]=df[c].fillna("Unknown")
    for c in df.select_dtypes("number"): df[c]=df[c].fillna(df[c].median())
    return df
def main():
    c,t,s=load_data(); c=clean_data(c); t=clean_data(t)
    c.to_csv(OUT/"clean_customers.csv",index=False); t.to_csv(OUT/"clean_tickets.csv",index=False)
    c.merge(t.assign(customer_id=range(1,9)),on="customer_id",how="left").to_csv(OUT/"customer_ticket_left_join.csv",index=False)
    charts=[("line","revenue","Monthly Revenue"),("bar","city","Customers by City"),("hist","monthly_spend","Spend Distribution"),("scatter","tenure_months","Tenure vs Spend"),("pie","churn","Churn Distribution")]
    for i,(kind,col,title) in enumerate(charts,1):
        if kind=="line": s.plot(x="month",y=col,kind="line",marker="o",title=title)
        elif kind=="bar": c[col].value_counts().plot(kind="bar",title=title)
        elif kind=="hist": c[col].plot(kind="hist",bins=5,title=title)
        elif kind=="scatter": c.plot(x=col,y="monthly_spend",kind="scatter",title=title)
        else: c[col].value_counts().plot(kind="pie",autopct="%1.0f%%",title=title)
        plt.tight_layout(); plt.savefig(OUT/f"{i}_{kind}.png"); plt.close()
    print("Module 1 complete. Cleaned files and five charts:",OUT)
if __name__=="__main__": main()
