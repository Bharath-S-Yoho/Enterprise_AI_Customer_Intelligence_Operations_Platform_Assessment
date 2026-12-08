import subprocess,sys
commands=[
 [sys.executable,"scripts/generate_sample_data.py"],
 [sys.executable,"-m","modules.01_data_engineering.run"],
 [sys.executable,"-m","modules.02_machine_learning.run"],
 [sys.executable,"-m","modules.03_nlp_deep_learning.run"],
 [sys.executable,"-m","modules.04_document_analyser.run"],
 [sys.executable,"-m","modules.05_rag_assistant.run"],
 [sys.executable,"-m","modules.06_ai_agent.run"]]
for cmd in commands:
 print("\\n>>>"," ".join(cmd),flush=True); subprocess.run(cmd,check=True)
print("All baseline modules finished.")
