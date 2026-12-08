from pathlib import Path
import json
ROOT=Path(__file__).resolve().parents[1]
rows=[
 {"type":"simple","question":"What details are required for a refund?","answer":"An order reference and payment proof are required.","source":["refund_policy.txt"],"page":[1]},
 {"type":"simple","question":"Who reviews a refund request?","answer":"The support team reviews the request.","source":["refund_policy.txt"],"page":[1]},
 {"type":"simple","question":"What should employees do to confirm annual leave entitlement?","answer":"Employees should contact HR.","source":["leave_policy.txt"],"page":[1]},
 {"type":"simple","question":"What details should billing questions include?","answer":"The invoice number, transaction date and amount.","source":["billing_guidance_04.txt"],"page":[2]},
 {"type":"simple","question":"How can a customer request a delivery status update?","answer":"Share the order reference with support.","source":["delivery_guidance_02.txt"],"page":[2]},
 {"type":"simple","question":"What should a customer do if they cannot sign in?","answer":"Use the password reset process and contact support if access is not restored.","source":["account_guidance_03.txt"],"page":[2]},
 {"type":"simple","question":"Which department handles leave entitlement questions?","answer":"HR handles current annual leave entitlement questions.","source":["leave_policy.txt"],"page":[1]},
 {"type":"simple","question":"What should be supplied for an invoice investigation?","answer":"Invoice number, transaction date and amount.","source":["billing_guidance_09.txt"],"page":[2]},
 {"type":"multi_chunk","question":"What is the refund process and what information is needed?","answer":"Provide the order reference and payment proof; the support team reviews the request before approval.","source":["refund_policy.txt","refund_guidance_06.txt"],"page":[1,2]},
 {"type":"multi_chunk","question":"How should billing and delivery enquiries be raised?","answer":"Billing enquiries should include invoice number, transaction date and amount. Delivery status requests should include the order reference.","source":["billing_guidance_04.txt","delivery_guidance_02.txt"],"page":[2,2]},
 {"type":"multi_chunk","question":"What should employees and customers do when they need help with access or leave?","answer":"Employees should contact HR about leave entitlement. Customers who cannot sign in should use password reset and contact support if needed.","source":["leave_policy.txt","account_guidance_03.txt"],"page":[1,2]},
 {"type":"multi_chunk","question":"Compare refund evidence and billing investigation details.","answer":"Refund requests need an order reference and payment proof. Billing investigations need invoice number, transaction date and amount.","source":["refund_policy.txt","billing_guidance_04.txt"],"page":[1,2]},
 {"type":"unanswerable","question":"What is the company CEO's home address?","answer":"I don't have information on that.","source":[],"page":[]},
 {"type":"unanswerable","question":"What was the company's audited profit last year?","answer":"I don't have information on that.","source":[],"page":[]},
 {"type":"unanswerable","question":"Who won the 2030 football world cup?","answer":"I don't have information on that.","source":[],"page":[]},
]
(ROOT/"data").mkdir(exist_ok=True)
(ROOT/"data/golden.jsonl").write_text("\n".join(json.dumps(x) for x in rows)+"\n",encoding="utf-8")
print("Created 15-question golden starter dataset: 8 simple, 4 multi-chunk and 3 unanswerable. Validate source/page labels against the generated corpus before using in a formal assessment.")
