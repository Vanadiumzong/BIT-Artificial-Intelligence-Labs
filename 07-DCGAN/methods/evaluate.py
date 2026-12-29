from common import *
clf=load(Classifier,read('clf311.pt'))
probes=[load(s.Discriminator,p) for p in [read('original.pt')['models']['D'],read('probe1200.pt'),read('probe2400.pt')]]
def moments(f):
    h=batch(clf.conv,f).double()
    return h.mean(0),h.T.cov(),clf.head(h.float()).softmax(1)
@torch.no_grad()
def metrics(f,r,d):
    u,A,_=moments(r)
    v,B,q=moments(f)
    l,Q=torch.linalg.eigh(A)
    M=(Q*l.clamp_min(0).sqrt())@Q.T
    dist=(v-u).square().sum()+A.trace()+B.trace()-2*torch.linalg.eigvalsh(M@B@M).clamp_min(0).sqrt().sum()
    hist=q.mean(0)
    metrics=dict(distance=dist,confidence=q.amax(1).mean(),diversity=f.std(0).mean(),min_share=hist.min(),entropy=-(hist*hist.log()).sum())
    for j,m in enumerate(probes):metrics[f'probe{j}']=batch(m,f).mean()
    metrics['real']=(batch(d,r)>=.5).float().mean()
    metrics['fake']=(batch(d,f)<.5).float().mean()
    metrics['BA']=(metrics['real']+metrics['fake'])/2
    return {k:round(t.item(),6) for k,t in metrics.items()}
def generator(tag):
    return load(s.Generator,old['G'] if tag=='before' else read(tag+'.pt'))
if __name__=='__main__':
    d=load(s.Discriminator,old['D'])
    results={}
    z=noise(4000,2138)
    for name in ['before','sw200','sw500','hinge200','hinge500','hinge900','hinge1400']:
        f=batch(generator(name),z)
        results[name]=metrics(f,val,d)
        print(name,results[name],flush=True)
    Path('screen.json').write_text(json.dumps(results,indent=2))
