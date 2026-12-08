from pathlib import Path
import re, json
import pandas as pd
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report

ROOT=Path(__file__).resolve().parents[2]

def tokenize(text):
    return re.findall(r"[a-z0-9]+",str(text).lower())

class TicketDataset(Dataset):
    def __init__(self, texts, labels, vocab=None):
        self.texts=texts
        self.labels=labels
        self.vocab=vocab or {w:i+1 for i,w in enumerate(sorted({t for x in texts for t in tokenize(x)}))}
    def __len__(self):
        return len(self.texts)
    def __getitem__(self,i):
        ids=[self.vocab.get(t,0) for t in tokenize(self.texts[i])][:40]
        return torch.tensor(ids+[0]*(40-len(ids))), torch.tensor(self.labels[i])

class TicketNet(nn.Module):
    def __init__(self,vocab_size,n_classes):
        super().__init__()
        self.embedding=nn.Embedding(vocab_size,32,padding_idx=0)
        self.fc=nn.Linear(32,n_classes)
    def forward(self,x):
        return self.fc(self.embedding(x).mean(dim=1))

def main():
    data=pd.read_csv(ROOT/"data/support_tickets.csv")
    labels=sorted(data.category.unique())
    mapping={v:i for i,v in enumerate(labels)}
    
    category_counts = data.category.value_counts()
    if len(data) >= 2 * len(labels) and category_counts.min() >= 2:
        test_rows = max(len(labels), int(len(data) * 0.25 + 0.999))
        test_rows = min(test_rows, len(data) - len(labels))
        stratify = data.category
    else:
        test_rows = max(1, int(len(data) * 0.25 + 0.999))
        stratify = None

    train_texts,test_texts,train_y,test_y=train_test_split(
        data.text.tolist(),[mapping[x] for x in data.category],
        test_size=test_rows,random_state=42,stratify=stratify)
    train_ds=TicketDataset(train_texts,train_y)
    test_ds=TicketDataset(test_texts,test_y,vocab=train_ds.vocab)
    loader=DataLoader(train_ds,batch_size=4,shuffle=True)
    test_loader=DataLoader(test_ds,batch_size=4,shuffle=False)
    model=TicketNet(max(train_ds.vocab.values(),default=0)+1,len(labels))
    opt=torch.optim.Adam(model.parameters(),lr=.01)
    loss_fn=nn.CrossEntropyLoss()
    for epoch in range(30):
        model.train()
        for x,y in loader:
            opt.zero_grad()
            loss=loss_fn(model(x),y)
            loss.backward()
            opt.step()
    model.eval()
    predictions=[]; actual=[]
    with torch.no_grad():
        for x,y in test_loader:
            predictions.extend(model(x).argmax(dim=1).tolist())
            actual.extend(y.tolist())
    out=ROOT/"artifacts"; out.mkdir(exist_ok=True)
    torch.save({"state_dict":model.state_dict(),"vocab":train_ds.vocab,"labels":labels},out/"pytorch_ticket_model.pt")
    report=classification_report(actual,predictions,labels=list(range(len(labels))),
                                 target_names=labels,zero_division=0)
    metrics={"accuracy":accuracy_score(actual,predictions),"classification_report":report,
             "train_rows":len(train_ds),"test_rows":len(test_ds),"seed":42}
    folder=ROOT/"outputs/nlp"; folder.mkdir(parents=True,exist_ok=True)
    (folder/"pytorch_evaluation.json").write_text(json.dumps(metrics,indent=2))
    print("PyTorch test accuracy:",metrics["accuracy"])
    print("Saved checkpoint:",out/"pytorch_ticket_model.pt")
if __name__=="__main__":
    main()
