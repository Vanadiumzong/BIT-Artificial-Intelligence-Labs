from screen import evaluate
from train8 import *
# S8 Same schedules across strategies. Keep validation and audit GANs separate.
from stroke import net
judges=[[net(seed,i) for i in (3500,7200,12000,18000,23400)] for seed in (913,6831,81742)]
clf=frozen(Classifier,read('clf310.pt'))
hf=batch(clf.conv,train)
labels=y[:len(train)]
mu=hf.mean(0);cov=hf.T.cov()
freq=labels.bincount()/len(train)
centers=torch.stack([hf[labels==j].mean(0) for j in range(10)])
realstd=train.std(0)
extra=[[net(seed,i) for i in (3500,12000,23400)] for seed in (49163,85612,57439,97853,38194,63825,94251,35168,93608,46137,62197,25013)]
# S26 Class-specific low-resolution stroke statistics from training data only.
coarse=F.avg_pool2d(train,2).flatten(1)
cm=torch.stack([coarse[labels==j].mean(0) for j in range(10)])
cs=torch.stack([coarse[labels==j].std(0) for j in range(10)])
# S32 Multi-bandwidth MMD, omitting the constant real-real term.
def kernel(x,y):
    d=(x.square().sum(1)[:,None]+y.square().sum(1)[None,:]-2*x@y.T).clamp_min(0)
    return sum(torch.exp(-d/r) for r in [.4,1.,2.5])/3
def features(p,h):return torch.cat([p/14,F.normalize(h-mu,dim=1)*.7],dim=1)
realfeat=features(coarse,hf)
# S36 Refresh the feature-space covariance correction on separate random draws.
def matrix_power(C,p):
    s,Q=torch.linalg.eigh(C.double())
    return (Q*s.clamp_min(.025).pow(p))@Q.T
rt=matrix_power(cov,.5)
@torch.no_grad()
def correction(avg,z):
    h=batch(clf.conv,batch(avg,z))
    M=rt@matrix_power(rt@h.double().T.cov()@rt,-.5)@rt
    return h.mean(0),M.float()
def fit(key,tag,strength,shape):
    anchor=frozen(s.Generator,base[key+'G'])
    g=frozen(s.Generator,read(key+'dual1300.pt')).requires_grad_(True)
    avg=copy.deepcopy(g).requires_grad_(False)
    opt=torch.optim.Adam(g.parameters(),lr=.000016,betas=(.5,.995),fused=True)
    rng=torch.Generator(device=device).manual_seed(94631)
    trace=[]
    for i in range(1,451):
        if i==340:opt.param_groups[0]['lr']*=.55
        z=noise(192,rng)
        if i%30==1:m,T=correction(avg,noise(2048,rng))
        a=anchor(z);f=g(z)
        # S9 Train with shifted images and a randomly selected critic from each seed.
        t=torch.roll(torch.cat([f,a]),[(0,0),(1,0),(0,0),(-1,0),(0,1),(0,-1),(0,0)][i%7],(2,3))
        critics=[row[(i+j)%5] for j,row in enumerate(judges)]
        # S22 S34 Rotate a subset of the twelve other training runs for each step.
        critics.extend([extra[(i+j)%12][(i//3+j)%3] for j in range(6)])
        logits=torch.stack([net.model[:-1](t.flatten(1)).flatten() for net in critics])
        # S31 Pair the current and reference outputs for exactly the same noise and transform.
        new,old=logits.sigmoid().chunk(2,1)
        gain=new-old.detach()
        # Soft margin ranking, with extra weight on examples that deteriorate.
        realism=.08*F.softplus((.015-gain)/.05).mean()-.25*gain.mean()
        h=clf.conv(f);out=clf.head(h);q=out.softmax(1)
        w=q.detach().T
        w=w/w.sum(1,keepdim=True).clamp_min(.1)
        # S10 Per-class matching and cross-batch covariance alignment.
        u,v=h.chunk(2)
        match=(h.mean(0)-mu).square().mean()+.075*((u.T.cov()-cov)*(v.T.cov()-cov)).mean()
        match=match+.25*(w@h-centers).square().mean()
        ident=F.kl_div(out.log_softmax(1),clf(a).softmax(1),reduction='batchmean')
        ink=(f+1)*.5
        row=ink.mean(3);col=ink.mean(2)
        grid=torch.arange(28,device=device)-13.5
        offset=sum(((p@grid)/p.sum(2).clamp_min(.2)).square().mean() for p in [row,col])
        smooth=(ink-F.avg_pool2d(ink,3,1,1)).abs().mean()
        faint=((F.max_pool2d(a,5,1,2)<-.35)*ink).mean()
        # S18 Softly align second moments and pixel occupancy with real digits.
        idx=torch.randint(len(train),(192,),device=device,generator=rng)
        target=train[idx]
        align=(f.mean(0)-target.mean(0)).square().mean()+.5*(f.std(0)-target.std(0)).square().mean()
        # S25 Progressively strengthen distribution constraints after the confidence phase.
        ratio=min(1,max(0,(i-50)/250))
        loss=(6+4*ratio)*align+(strength-2.1*ratio)*realism+(2.0+1.35*ratio)*match+.12*ident+1.5*(f-a).abs().mean()+7*faint
        loss=loss+shape*(.1*offset+.6*smooth)+4*(q.mean(0)-freq).square().sum()+.42*torch.special.entr(q.clamp_min(1e-8)).sum(1).mean()
        loss=loss+6*(f.std(0)-realstd).square().mean()+4*F.relu(.439-f.std(0).mean())
        p=F.avg_pool2d(f,2).flatten(1)
        mean=w@p
        spread=(w@p.square()-mean.square()).clamp_min(1e-5).sqrt()
        loss=loss+(1+ratio)*((mean-cm).square().mean()+.6*(spread-cs).square().mean())
        desc=features(p,h)
        K=kernel(desc,desc)
        mmd=(K.sum()-K.trace())/(len(desc)*(len(desc)-1))-2*kernel(desc,realfeat[idx]).mean()
        loss=loss+(10+15*ratio)*mmd
        # S33 Project the conflicting part of the realism gradient off the quality gradient (image space).
        adv=(strength-2.1*ratio)*realism
        quality=loss-adv+2.8*(h-((h.detach()-m)@T+mu)).square().mean()
        ga=torch.autograd.grad(adv,f,retain_graph=True)[0]
        gq=torch.autograd.grad(quality,f)[0]
        dot=(ga*gq).flatten(1).sum(1).view(-1,1,1,1)
        denom=gq.square().flatten(1).sum(1).view(-1,1,1,1).clamp_min(1e-12)
        merged=ga+gq-dot.clamp_max(0)/denom*gq
        # S35 Also project the quality gradient away from conflicting realism updates.
        norm_a=ga.square().flatten(1).sum(1).view(-1,1,1,1).clamp_min(1e-12)
        merged=merged-(1-.75*ratio)*dot.clamp_max(0)/norm_a*ga
        opt.zero_grad(set_to_none=True);f.backward(merged)
        torch.nn.utils.clip_grad_norm_(g.parameters(),2.);opt.step();ema(avg,g,.065)
        trace.append(torch.stack([loss.detach(),realism.detach(),match.detach()]))
        if i in [80,180,300,450]:
            torch.save(cpu(avg),f'{key}{tag}{i}.pt')
            print(key,tag,i,trace[-1].tolist(),flush=True)
    Path(key+tag+'.json').write_text(json.dumps(torch.stack(trace).tolist()))
if __name__=='__main__':
    for tag,p,q in [('refine',7.5,.4)]:
        for key in keys:fit(key,tag,p,q)

from stroke import *
# S16 Select by confidence on different random seeds, tracking separate stages.
def candidate(tag):
    sd=base.copy()
    if tag!='old':
        for k in keys:sd[k+'G']=read(k+tag+'.pt')
    return sd
@torch.no_grad()
def check(tag):
    sd=candidate(tag)
    report={};imgs=[]
    for k in keys:
        f=batch(frozen(s.Generator,sd[k+'G']),z)
        imgs.append(f[:24])
        m=assess(f,val)
        m['stages']=[batch(d,f).mean().item() for d in judges]
        m['judge']=sum(m['stages'])/len(judges)
        m['own']=(batch(frozen(s.Discriminator,sd[k+'D']),f)<.5).float().mean().item()
        report[k]=m
    avg={n:round(sum(report[k][n] for k in keys)/3,6) for n in ['judge','distance','diversity','confidence','own','entropy']}
    report['mean']=avg
    print(tag,*avg.values(),flush=True)
    s.save_image_grid(torch.cat(imgs),Path(tag+'.png'))
    return report
if __name__=='__main__':
    z=noise(4500,torch.Generator(device=device).manual_seed(23832))
    judges=[net(seed,i) for seed in (2461,31947) for i in (3500,12000,18000,23400)]
    res={'old':check('old')}
    for name in ['refine']:
        for i in [80,180,300,450]:
            tag=name+str(i)
            for _ in range(300):
                p=Path('gp_'+tag+'.pt')
                if p.exists() and p.stat().st_size>5900000:break
                time.sleep(1)
            res[tag]=check(tag)
            Path('refine.json').write_text(json.dumps(res,indent=2))



