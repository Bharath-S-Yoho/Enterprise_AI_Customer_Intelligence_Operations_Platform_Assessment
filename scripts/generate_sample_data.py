from pathlib import Path
import pandas as pd, json
ROOT = Path(__file__).resolve().parents[1]
(ROOT/"data").mkdir(exist_ok=True); (ROOT/"documents").mkdir(exist_ok=True)
customers = [
[1,"Arun",29,"Coimbatore",3,800,5,1],[2,"Meena",35,"Chennai",24,2400,1,0],
[3,"Kumar",42,"Madurai",8,1200,4,1],[4,"Divya",31,"Salem",36,3100,0,0],
[5,"Ravi",27,"Coimbatore",6,950,3,1],[6,"Priya",39,"Chennai",30,2800,1,0],
[7,"Suresh",45,"Trichy",18,1800,2,0],[8,"Nila",24,"Erode",2,600,6,1],
[9,"Bala",33,"Salem",20,2100,2,0],[10,"Kavya",28,"Madurai",10,1500,3,0],
[11,"Mani",51,"Trichy",4,700,5,1],[12,"Anu",37,"Erode",28,2600,1,0]]
pd.DataFrame(customers,columns=["customer_id","name","age","city","tenure_months","monthly_spend","support_calls","churn"]).to_csv(ROOT/"data/customers.csv",index=False)
tickets = [
[101,"Payment was deducted twice. Please refund the extra amount.","payment","negative"],
[102,"My order has not arrived. Check delivery status.","delivery","negative"],
[103,"Thank you for the quick support.","general","positive"],
[104,"I cannot log in after resetting my password.","account","negative"],
[105,"Please explain the charges on my invoice.","payment","neutral"],
[106,"The parcel arrived safely and on time.","delivery","positive"],
[107,"I forgot my password and need account access.","account","negative"],
[108,"Please explain your service features.","general","neutral"]]
pd.DataFrame(tickets,columns=["ticket_id","text","category","sentiment"]).to_csv(ROOT/"data/support_tickets.csv",index=False)
(ROOT/"data/sales.json").write_text(json.dumps([{"month":m,"revenue":v} for m,v in [("2026-01",120000),("2026-02",135000),("2026-03",128000),("2026-04",149000)]],indent=2))
(ROOT/"documents/refund_policy.txt").write_text("Refund Policy: A refund request should include the order reference and payment proof. The support team reviews the request before a refund is approved.")
(ROOT/"documents/leave_policy.txt").write_text("Leave Policy: Employees should contact HR for the current annual leave entitlement. This sample is fictional.")
print("Synthetic sample data and text documents created.")
# Generate a 50-file synthetic text corpus for local RAG ingestion practice.
policy_topics = [
    ("Refund", "A refund request should include the order reference and payment proof. The support team reviews the request before approval."),
    ("Delivery", "Customers can request a delivery status update by sharing the order reference with support."),
    ("Account", "Customers who cannot sign in should use the password reset process and contact support if access is not restored."),
    ("Billing", "Billing questions should include the invoice number, transaction date and amount for investigation."),
    ("Leave", "Employees should contact HR for the current annual leave entitlement and applicable leave process."),
]
for i in range(50):
    topic, body = policy_topics[i % len(policy_topics)]
    name = f"{topic.lower()}_guidance_{i+1:02d}.txt"
    (ROOT/"documents"/name).write_text(f"Department: {['Support','Finance','HR','Operations'][i%4]}\nYear: {2024 + (i%3)}\nSection: {topic} Guidance {i+1}\n\n{topic} Guidance: {body} Sample document reference {i+1}.", encoding="utf-8")
print("Generated 50 synthetic text documents for RAG practice. They are not real company policies.")
