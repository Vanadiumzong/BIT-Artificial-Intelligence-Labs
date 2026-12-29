from train8 import *
clf=frozen(Classifier,read('clf311.pt'))
def stats(x):
    feat=batch(clf.conv,x).double()
    mean=feat.mean(0)
    cov=(feat-mean).T@(feat-mean)/(len(x)-1)
    return mean,cov,clf.head(feat.float())
@torch.no_grad()
def assess(f,real):
    u,A,_=stats(real)
    v,B,logits=stats(f)
    # 对比真实数字和生成数字在本地独立分类器中的特征分布。
    l,Q=torch.linalg.eigh(A)
    M=(Q*l.clamp_min(0).sqrt())@Q.T
    dist=(v-u).square().sum()+A.trace()+B.trace()-2*torch.linalg.eigvalsh(M@B@M).clamp_min(0).sqrt().sum()
    prob=logits.softmax(1)
    hist=prob.mean(0)
    return dict(distance=round(dist.item(),3),confidence=round(prob.amax(1).mean().item(),5),
        diversity=round(f.std(0).mean().item(),5),min_class=round(hist.min().item(),4),
        entropy=round(-(hist*hist.log()).sum().item(),4))


def state(i):
    return base if not i else {k:read(f'{k}{i}.pt') for k in base}
@torch.no_grad()
def evaluate(sd,refs,z,real,tag):
    out={}
    imgs=[]
    for key in keys:
        g=frozen(s.Generator,sd[key+'G'])
        d=frozen(s.Discriminator,sd[key+'D'])
        f=batch(g,z)
        assert f.isfinite().all() and f.abs().max()<=1
        imgs.append(f[:24])
        r=assess(f,real)
        r['judge']=sum(batch(net,f).mean().item() for _,net in refs)/len(refs)
        r['real']=(batch(d,real)>=.5).float().mean().item()
        r['fake']=sum((batch(d,batch(net,z))<.5).float().mean().item() for net,_ in refs)/len(refs)
        r['ba']=(r['real']+r['fake'])/2
        r['own']=(batch(d,f)<.5).float().mean().item()
        r['faint']=(((f+1)/2)*(F.max_pool2d(f,5,1,2)<-.25)).mean().item()
        out[key]=r
    s.save_image_grid(torch.cat(imgs),Path(str(tag)+'.png'))
    out['mean']={k:round(sum(out[key][k] for key in keys)/3,6) for k in r}
    print(tag,out['mean'],flush=True)
    return out
if __name__=='__main__':
    refs=pair(2461)
    z=noise(5000,torch.Generator(device=device).manual_seed(17501))
    res={i:evaluate(state(i),refs,z,val,i) for i in [0,30,70,125,200,300,400]}
    Path('screen.json').write_text(json.dumps(res,indent=2))

