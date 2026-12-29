from optimize import *
def cpu_baseline(mask,v):
    torch.manual_seed(42)
    m=s.GCN(1433,16,7)
    opt=torch.optim.Adam(m.parameters(),lr=.01,weight_decay=.0005)
    train=mask.cpu()
    for _ in range(200):
        opt.zero_grad()
        loss=F.cross_entropy(m(x,a)[train],y[train])
        loss.backward()
        opt.step()
    m.eval()
    return hits(m(x,a).detach().cuda(),v)
allrows={}
for split in [42,123,256,913]:
    rows=[]
    for mask,v in folds(split):
        ts=teacher(mask)
        z=fit(mask,'smooth',ts).cpu().eval()(x,a).detach().cuda()
        rows.append([cpu_baseline(mask,v),hits(z,v),int(v.sum())])
    allrows[split]=rows
    print(split,rows,np.sum(rows,axis=0)[:2]/16.24,flush=True)
    Path('repeat.json').write_text(json.dumps(allrows,indent=2))
