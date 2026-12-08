from pathlib import Path
import pandas as pd
from datasets import Dataset
from transformers import AutoTokenizer, AutoModelForSequenceClassification, Trainer, TrainingArguments
ROOT=Path(__file__).resolve().parents[2]
def main():
    df=pd.read_csv(ROOT/"data/support_tickets.csv"); labels=sorted(df.category.unique()); ids={x:i for i,x in enumerate(labels)}
    ds=Dataset.from_dict({"text":df.text.tolist(),"label":[ids[x] for x in df.category]})
    tokenizer=AutoTokenizer.from_pretrained("distilbert-base-uncased")
    ds=ds.map(lambda x:tokenizer(x["text"],truncation=True,padding="max_length",max_length=96),batched=True)
    ds=ds.train_test_split(test_size=.25,seed=42)
    model=AutoModelForSequenceClassification.from_pretrained("distilbert-base-uncased",num_labels=len(labels))
    args=TrainingArguments(output_dir=str(ROOT/"outputs/distilbert"),num_train_epochs=2,per_device_train_batch_size=4,per_device_eval_batch_size=4,eval_strategy="epoch",save_strategy="no",report_to="none")
    trainer = Trainer(model=model,args=args,train_dataset=ds["train"],eval_dataset=ds["test"],processing_class=tokenizer)
    trainer.train(); trainer.save_model(str(ROOT/"artifacts/distilbert_ticket_model")); tokenizer.save_pretrained(str(ROOT/"artifacts/distilbert_ticket_model"))
    (ROOT/"outputs/distilbert_labels.json").write_text(__import__("json").dumps(labels,indent=2))
if __name__=="__main__": main()
