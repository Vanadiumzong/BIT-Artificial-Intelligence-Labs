from pathlib import Path
import sys,json,torch,numpy as np,torch.nn.functional as F
import student as s,dataset
torch.set_num_threads(3)
x,a,y=dataset.load_cora()
with np.load(dataset.CACHE_NPZ) as d: known=torch.as_tensor(d['label_mask'],dtype=torch.bool)
assert torch.equal(known,s.split_data(len(y))[0])
def folds(seed):
    rng=np.random.default_rng(seed)
    groups=[np.array_split(rng.permutation(torch.where(known&(y==c))[0].numpy()),5) for c in range(7)]
    for i in range(5):
        v=torch.zeros_like(known)
        v[np.concatenate([p[i] for p in groups])]=True
        assert not (v&~known).any()
        yield (known&~v).cuda(),v.cuda()
X,A,Y,K=[t.cuda() for t in (x,a,y,known)]
# S1 Multi-hop features for a training-only kernel ridge teacher.
def kernels():
    h=F.normalize(X)
    result=[]
    for i in range(7):
        if i in [0,1,2,4,6]:
            f=F.normalize(h)
            result.append(f@f.T)
        h=A@h
    return result
ks=kernels()
def teacher(mask):
    idx=torch.where(mask)[0]
    t=F.one_hot(Y[idx],7).float()
    def ridge(g,l):
        r=g[:,idx]
        return r@torch.linalg.solve(r[idx]+l*torch.eye(len(idx),device='cuda'),t-t.mean(0))+t.mean(0)
    b=ridge(.2*ks[0]+.3*ks[1]+.5*ks[2],.25)
    c=ridge(.2*ks[1]+.3*ks[2]+.3*ks[3]+.2*ks[4],.15)
    pred=(b+c)/2
    # S2 Propagate predictions, anchoring only the current training labels.
    q=pred.clone()
    for i in range(10):
        q[idx]=t
        q=.65*(A@q)+.35*pred
    return [pred,q,.5*pred+.5*q]
cfg={'base':(.0,.5,.0005,0),'drop':(.45,.5,.0005,0),'reg':(.3,.4,.001,0),'soft':(.2,.4,.0005,.8),'kd':(.05,.25,.00025,2.),'smooth':(.3,.5,.0005,1.5)}
def fit(mask,name,targets,seed=42):
    torch.manual_seed(seed)
    inp,drop,wd,w=cfg[name]
    m=s.GCN(1433,16,7).cuda()
    opt=torch.optim.Adam(m.parameters(),lr=.01,weight_decay=wd,fused=True)
    idx=torch.where(mask)[0]
    soft=(targets[2]*6).softmax(1)
    for e in range(200):
        opt.zero_grad(set_to_none=True)
        h=F.relu(m.gc1(F.dropout(X,p=inp),A))
        z=m.gc2(F.dropout(h,p=drop),A)
        loss=F.cross_entropy(z[idx],Y[idx])
        # S3 No ground truth outside idx. Use only soft predictions on unlabeled nodes.
        if w:loss=loss-w*(soft*F.log_softmax(z/1.5,1)).sum(1).mul((~mask).float()).mean()*2.25
        loss.backward()
        opt.step()
    m.eval()
    return m
@torch.no_grad()
def hits(z,v):return int((z.argmax(1)[v]==Y[v]).sum())
def cv(split,names):
    res={}
    for i,(mask,v) in enumerate(folds(split)):
        ts=teacher(mask)
        row={'t'+str(j):hits(t,v) for j,t in enumerate(ts)}
        for name in names:
            m=fit(mask,name,ts)
            row[name]=hits(m(X,A),v)
        print(i,row,flush=True)
        for k,n in row.items():res.setdefault(k,[]).append(n)
    print(split,{k:round(sum(v)/1624*100,3) for k,v in res.items()},flush=True)
    Path('cv'+str(split)+'.json').write_text(json.dumps(res,indent=2))
if __name__=='__main__':cv(int(sys.argv[1]),sys.argv[2:] or list(cfg))
