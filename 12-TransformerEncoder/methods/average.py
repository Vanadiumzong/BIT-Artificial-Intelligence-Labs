import copy,sys,time,json,math,hashlib
from pathlib import Path
sys.path.insert(0,str(Path('submission').resolve()))
import student as s,dataset,torch,numpy as np,pandas as pd
from torch import nn
s.set_seed(42)
full=sys.argv[1]=='full'
df=pd.read_csv(dataset.DATA_PATH/'train.csv')
# S4 Keep identical token sequences in the same split, fit vocabulary on training texts only.
if full:
    train=df
else:
    def group(t):
        key=' '.join(dataset.tokenize(t)[:64]).encode()
        return int.from_bytes(hashlib.sha256(key).digest()[:4],'big')%10
    g=df.text.map(group)
    train=df[g>=2]
v=dataset.build_vocab(train.text)
def encode(d):
    def ids(t):
        z=[v.get(w,1) for w in dataset.tokenize(t)[:64]]
        return z+[0]*(64-len(z))
    return torch.tensor(np.array([ids(t) for t in d.text],dtype=np.int64),device='cuda'), torch.tensor(d.label.values,device='cuda',dtype=torch.long)
X,Y=encode(train)
if not full:
    vx,vy=encode(df[g==1]);tx,ty=encode(df[g==0])
    seen={r.tobytes() for r in X.cpu().numpy()}
    def filter_rows(z,l):
        fresh=torch.tensor([r.tobytes() not in seen for r in z.cpu().numpy()],device='cuda')
        return z[fresh],l[fresh]
    vx,vy=filter_rows(vx,vy)
    seen.update(r.tobytes() for r in vx.cpu().numpy())
    tx,ty=filter_rows(tx,ty)
    print('dev/holdout',len(vy),len(ty))
m=s.TransformerEncoder(len(v)).cuda()
print('train/vocab/params',len(Y),len(v),s.count_parameters(m))
@torch.no_grad()
def accuracy(x,y):
    m.eval()
    pred=torch.cat([avg(t).argmax(1) for t in x.split(512)])
    return (pred==y).sum().item()/len(y)
# S5 Same encoder and classification objective, GPU batching and mixed precision.
opt=torch.optim.Adam(m.parameters(),lr=.002,fused=True)
avg=copy.deepcopy(m).eval().requires_grad_(False)
history=[];best=-1
epochs=json.loads(Path('ema.json').read_text())['chosen'] if full else 10
for e in range(1,epochs+1):
    m.train();total=0;start=time.time()
    lr=.0015*(.72**max(0,e-2))
    for i,idx in enumerate(torch.randperm(len(Y),device='cuda').split(384)):
        opt.param_groups[0]['lr']=lr*(min(1,(i+1)/40) if e==1 else 1)
        x=X[idx];y=Y[idx]
        x=x.masked_fill((torch.rand_like(x,dtype=torch.float)<.11)&(x>1),1)
        opt.zero_grad(set_to_none=True)
        with torch.autocast('cuda',dtype=torch.bfloat16):
            z=m(x)
            loss=nn.functional.cross_entropy(z,y,label_smoothing=.035)
        loss.backward()
        nn.utils.clip_grad_norm_(m.parameters(),1.)
        opt.step()
        # S6 Smooth parameter updates for evaluation and export.
        with torch.no_grad():
            torch._foreach_lerp_(list(avg.parameters()),list(m.parameters()),.018)
        total=total+loss.detach()*len(idx)
    row=dict(epoch=e,lr=lr,loss=total.item()/len(Y),seconds=time.time()-start)
    if not full:
        row['dev']=accuracy(vx,vy)
        if row['dev']>best:
            best=row['dev'];chosen=e
            torch.save(avg.state_dict(),'best_avg.pt')
    print(row,flush=True);history.append(row)
    if not full and e-chosen>=3:break
report=dict(train=len(Y),vocab=len(v),history=history)
if not full:
    avg.load_state_dict(torch.load('best_avg.pt',weights_only=True))
    report.update(chosen=chosen,dev_size=len(vy),dev=best,holdout_size=len(ty),holdout=accuracy(tx,ty) if best>json.loads(Path('dev.json').read_text())['dev'] else None)
    print('chosen, holdout',chosen,report['holdout'])
    Path('ema.json').write_text(json.dumps(report,indent=2))
else:
    torch.save(avg.cpu().state_dict(),'results/transformer_encoder.pth')
    Path('results/full.json').write_text(json.dumps(report,indent=2))
    Path('vocab.json').write_text(json.dumps(v))

