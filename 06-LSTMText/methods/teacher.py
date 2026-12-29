from pathlib import Path
import sys,torch,random,json,math,copy
import torch.nn as nn
import torch.nn.functional as F
import student,dataset
root=Path(__file__).resolve().parent
device='cuda'
torch.backends.cudnn.allow_tf32=True
torch.backends.cuda.matmul.allow_tf32=True
def read(name): return torch.load(root/name,map_location='cpu',weights_only=True)
original=read('before/model.pt')
ct=original['metadata']['char_to_idx']
b=dataset.load_benchmark()
assert len(ct)==65 and b['train_len']==243000 and b['val_len']==27000
def win(t): return torch.tensor([ct[c] for c in t],device=device).unfold(0,101,1)
tr,va=win(b['train_text']),win(b['val_text'])
dev=win(b['val_text'][:18000])
hold=win(b['val_text'][18000:])
# S2 Each window stays inside a single contiguous source segment.
extra=[win(t) for t in json.loads((root/'extra.json').read_text())]
def windows(off,local=False):
    w=[tr[i+off:i+900:100] for i in range(0,243000,1000)]
    if not local:w.extend(t[off::100] for t in extra)
    return torch.cat(w)
def locked(t,p): return t*F.dropout(torch.ones_like(t[:,:1]),p=p)
def new():return student.LSTMTextGenerator(65).cuda()
def cpu(m):return {k:v.detach().cpu() for k,v in m.state_dict().items()}
def shadow(m):
    a=copy.deepcopy(m).requires_grad_(False).eval()
    for l in a.modules():
        if isinstance(l,nn.LSTM):l.flatten_parameters()
    return a
def ema(a,m,r=.035):
    with torch.no_grad():torch._foreach_lerp_(list(a.parameters()),list(m.parameters()),r)
@torch.no_grad()
def score(m,w):
    m.eval()
    ce=hits=0
    for z in w.split(256):
        pred=m(z[:,:-1]).flatten(0,1)
        y=z[:,1:].flatten()
        hits+=(pred.argmax(1)==y).sum()
        ce+=F.cross_entropy(pred,y,reduction='sum')
    n=len(w)*100
    return dict(acc=100*hits.item()/n,ce=ce.item()/n,ppl=math.exp(ce.item()/n))
class Teacher(nn.Module):
    def __init__(self,size,depth,drop):
        super().__init__()
        self.emb=nn.Embedding(65,96)
        self.layers=nn.ModuleList(nn.LSTM(size if i else 96,size,batch_first=True) for i in range(depth))
        self.head=nn.Linear(size,65)
        self.drop=drop
    def forward(self,x):
        h=self.emb(x)
        if self.training:h=locked(h,.08)
        for i,l in enumerate(self.layers):
            h,_=l(h)
            if self.training:h=locked(h,self.drop if i+1==len(self.layers) else self.drop*.88)
        return self.head(h)
def fit_teacher(size,depth,drop,seed,epochs,full=False):
    torch.manual_seed(seed)
    rng=random.Random(seed)
    m=Teacher(size,depth,drop).cuda()
    a=shadow(m)
    tag=f't{seed}'+('_full' if full else '')
    params=sum(p.numel() for p in m.parameters())
    print(tag,'parameters',params,flush=True)
    opt=torch.optim.AdamW(m.parameters(),lr=.003,weight_decay=.012,fused=True)
    best=-1
    hist=[]
    for ep in range(1,epochs+1):
        lr=.003 if ep<=16 else max(.0003,.003*.91**(ep-16))
        opt.param_groups[0]['lr']=lr
        w=windows(rng.randrange(100))
        if full:w=torch.cat([w,va[rng.randrange(100)::100]])
        tot=0
        for ix in torch.randperm(len(w),device=device).split(128):
            z=w[ix]
            opt.zero_grad(set_to_none=True)
            out=m(z[:,:-1])
            loss=F.cross_entropy(out.flatten(0,1),z[:,1:].flatten())
            loss.backward()
            nn.utils.clip_grad_norm_(m.parameters(),.8)
            opt.step()
            ema(a,m)
            tot+=loss.detach()*len(ix)
        if full:
            if ep%4==0:print(tag,ep,tot.item()/len(w),flush=True)
            continue
        if ep%2:continue
        r=score(a,dev[::10])
        hist.append(dict(epoch=ep,loss=tot.item()/len(w),**r))
        if ep%10==0:print(tag,ep,hist[-1],flush=True)
        if r['acc']>best:
            best=r['acc'];selected=ep
            torch.save(cpu(a),root/(tag+'.pt'))
        if ep-selected>=10:break
    if full: torch.save(cpu(a),root/(tag+'.pt'))
    else:
        a.load_state_dict(read(tag+'.pt'))
        result=dict(params=params,seed=seed,depth=depth,size=size,drop=drop,epochs=selected,dev=score(a,dev),history=hist)
        (root/(tag+'.json')).write_text(json.dumps(result,indent=2))
        print('selected',tag,selected,result['dev'],flush=True)
if __name__=='__main__':
    fit_teacher(320,2,.26,202,36)

