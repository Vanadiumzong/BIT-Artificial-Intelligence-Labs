from common import *
labels=torch.as_tensor(d['labels'],device='cuda',dtype=torch.long)[idx][:len(train)]
clf=load(Classifier,read('clf310.pt'))
teacher=[load(s.Discriminator,read(f'd{i}.pt')) for i in (1,3,5)]
mentors=[load(s.Discriminator,sd) for sd in [read('original.pt')['models']['D'],read('probe1200.pt'),read('probe2400.pt')]]
base=load(s.Generator,old['G'])
feat=batch(clf.conv,train)
mu=torch.stack([feat[labels==i].mean(0) for i in range(10)])
sd=torch.stack([feat[labels==i].std(0) for i in range(10)])
freq=labels.bincount()/len(labels)
# S5 Match class-wise stroke occupancy at two scales.
def descriptor(t):
    return torch.cat([t.flatten(1),F.avg_pool2d(t,2).flatten(1)],1)
raw=descriptor(train)
centers=torch.stack([raw[labels==i].mean(0) for i in range(10)])
spread=torch.stack([raw[labels==i].std(0) for i in range(10)])
# S9 Global covariance alignment in a separate training classifier.
global_mean=feat.mean(0)
global_cov=feat.T.cov()
# S12 Sliced Wasserstein loss on randomly projected local patches.
def patches(b,r,k):
    bank=F.normalize(torch.randn(24,k*k,device=b.device),dim=1).view(-1,1,k,k)
    t=F.conv2d(torch.cat([b,r])+1,bank,stride=2)
    x,y=t.permute(1,0,2,3).flatten(1).chunk(2,1)
    return (x.sort(1).values-y.sort(1).values).abs().mean()
mentors.extend(load(s.Discriminator,read(f'blind{i}.pt')) for i in [1200,2400,3600])
def fit(tag,n,weight,rd,strength):
    torch.manual_seed(73152)
    g=copy.deepcopy(base).requires_grad_(True)
    avg=copy.deepcopy(base)
    opt=torch.optim.Adam(g.parameters(),lr=.000021,betas=(.5,.995),fused=True)
    critic=s.Discriminator().cuda().net[:-1]
    do=torch.optim.Adam(critic.parameters(),lr=.00009,betas=(.3,.99),fused=True)
    for i in range(1,n+1):
        if i==int(n*.7):opt.param_groups[0]['lr']*=.45
        z=noise(128); a=base(z); b=g(z); r=real(128)
        # S2 Match feature distributions separately for each digit.
        h=clf.conv(b);q=clf.head(h).softmax(1)
        w=q.detach().T
        w=w/w.sum(1,keepdim=True).clamp_min(.1)
        mean=w@h
        std=(w@h.square()-mean.square()).clamp_min(.0001).sqrt()
        match=(mean-mu).square().mean()+.55*(std-sd).square().mean()
        keep=(b-a).abs().mean()+.04*F.kl_div(clf.head(h).log_softmax(1),clf(a).softmax(1),reduction='batchmean')
        # S3 Historical training critics.
        prior=F.softplus(-teacher[i%3].net[:-1](b)).mean()
        rel=0
        if rd:
            # S4 Relativistic average GAN with instance noise.
            critic.requires_grad_(True)
            pair=torch.cat([r,b])
            jitter=torch.randn_like(pair)*(.025 if i<600 else .01)
            u,v=critic(pair.detach()+jitter).chunk(2)
            dl=F.softplus(v.mean()-u).mean()+F.softplus(v-u.mean()).mean()
            do.zero_grad(set_to_none=True);dl.backward();do.step()
            critic.requires_grad_(False)
            u,v=critic(pair+jitter).chunk(2)
            rel=F.softplus(u-v.mean()).mean()+F.softplus(u.mean()-v).mean()
        loss=.095*match+.85*keep+.01*prior+rd*rel+2*(q.mean(0)-freq).square().sum()+.16*torch.special.entr(q.clamp_min(1e-8)).sum(1).mean()
        # S6 Encourage variations in stroke location and width, with a cap relative to real data.
        p=descriptor(b)
        center=w@p
        var=(w@p.square()-center.square()).clamp_min(1e-5)
        scale=var.sqrt()
        coarse=scale[:,784:]
        shape=(center-centers).square().mean()+.8*(scale-spread).square().mean()
        reward=torch.minimum(coarse,spread[:,784:]*1.18).mean()
        ink=(b.mean()-r.mean()).square()
        # Penalize isolated bright pixels surrounded by background.
        isolated=F.relu(b-F.avg_pool2d(b,3,1,1,count_include_pad=False)-.9).mean()
        loss=loss+1.6*shape-strength*reward+12*ink+2*isolated+.06*torch.special.entr(q.clamp_min(1e-8)).sum(1).mean()
        # S7 Match real distributions of gray levels and local gradients.
        def edges(t):
            return torch.cat([(t[:,:,:,1:]-t[:,:,:,:-1]).abs().flatten(),
                              (t[:,:,1:]-t[:,:,:-1]).abs().flatten()])
        def quantile(x,y):
            return (x.sort().values-y.sort().values).abs().mean()
        texture=quantile(b.flatten(),r.flatten())+quantile(edges(b),edges(r))
        # S8 Match channel statistics of early critic filters rather than just the final score.
        layer=teacher[i%3].net[:2]
        bf=layer(b);rf=layer(r)
        fm=(bf.mean((0,2,3))-rf.mean((0,2,3))).abs().mean()
        c=h-h.mean(0)
        cov=c.T@c/(len(h)-1)
        mean_loss=(h.mean(0)-global_mean).square().mean()
        # Unbiased cross-batch covariance error approximation via two halves
        c1,c2=h.chunk(2)
        cvloss=((c1.T.cov()-global_cov)*(c2.T.cov()-global_cov)).mean()
        loss=loss+.32*mean_loss+.035*cvloss+.15*texture+.2*fm
        # S10 Train against several frozen local discriminators over mild shifts.
        shift=[(0,0),(0,0),(1,0),(0,-1),(-1,0),(0,1)][i%6]
        t=torch.roll(b,shift,(2,3))
        # S22 Compare realism at multiple image scales. Apply only during training.
        if tag=='scale' and i%3==1:
            t=F.interpolate(F.interpolate(t+1,size=23,mode='area'),size=28,mode='bilinear',align_corners=False)-1
        if tag=='contrast' and i%3==1:
            t=2*((t+1)*.5).clamp_min(1e-6).pow(1.45)-1
        logits=torch.stack([m.net[:-1](t).flatten() for m in mentors])
        # S13 Focus on the least realistic third per critic, keep the full-batch signal.
        err=F.softplus(-logits)
        realism=.58*err.mean()+.42*err.topk(43,dim=1).values.mean()
        loss=loss+(.85 if tag=='patch' else .34)*patches(b,r,3 if i%2 else 5)
        loss=loss+6*F.relu(.425-b.std(0).mean())
        # S11 Preserve diversity and suppress isolated speckles at the image boundary.
        border=torch.cat([b[:,:,:2].flatten(),b[:,:,-2:].flatten(),b[:,:,:,:2].flatten(),b[:,:,:,-2:].flatten()])
        loss=loss+weight*realism+.18*(border+1).abs().mean()+7*isolated+3*F.relu(.389-b.std(0).mean())
        # S17 Local connectivity: discourage bright points with no adjacent stroke.
        p=(b+1)/2
        neighbors=(9*F.avg_pool2d(p,3,1,1)-p).detach()
        fragments=(p.square()*torch.sigmoid((1.05-neighbors)*6)).mean()
        # S18 Anchor first-order variation and feature statistics.
        def tv(t):return (t[:,:,:,1:]-t[:,:,:,:-1]).abs().mean()+(t[:,:,1:]-t[:,:,:-1]).abs().mean()
        loss=loss+65*fragments+.25*mean_loss+.04*cvloss
        loss=loss+(2.4 if tag=='smooth' else .55)*F.relu(tv(b)-tv(r)-.005)
        # S23 Penalize detached fragments at two radii, relative to baseline strokes.
        mask=(F.max_pool2d(a,5,1,2)<-.25).float()
        bg=(mask*p).mean()
        loss=loss+(26 if tag=='scale' else 20)*bg
        loss=loss+3*(p*(F.max_pool2d(a,7,1,3)<-.45)).mean()
        if tag in ('scale','contrast','direct'):
            # S19 Rank the bottom quarter by consensus of all critics.
            loss=loss+.62*err.mean(0).topk(32).values.mean()
        # S24 Target background texture without smoothing thick strokes.
        region=(F.max_pool2d(a,3,1,1)<-.45).float()
        loss=loss+9*(region*p.square()).mean()+.4*mean_loss+.06*cvloss
        opt.zero_grad(set_to_none=True);loss.backward()
        torch.nn.utils.clip_grad_norm_(g.parameters(),2.)
        opt.step();ema(avg,g,.025)
        if i%100==0:print(tag,i,match.item(),keep.item(),prior.item(),float(rel),flush=True)
        if i in [35,60,90,n]:
            torch.save(cpu(avg),f'fine{tag}{i}.pt')
            s.save_image_grid(avg(noise(64,3971)),Path(f'fine{tag}{i}.png'))





fit('scale',125,2.8,.012,1.45)
fit('contrast',125,3.2,.012,1.45)
from screen import *
# S14 Validation only. The fresh run is reserved for the final comparison.
z=noise(6000,72100)
results={}
for tag in ['before']+[f'{name}{i}' for name in ['finescale','finecontrast'] for i in [35,60,90,125]]:
    if tag!='before':
        for _ in range(300):
            if Path(tag+'.png').exists():break
            time.sleep(1)
    f=batch(generator(tag),z)
    m=assess(f,val)
    m['faint']=(((f+1)/2)*(F.max_pool2d(f,5,1,2)<-.25)).mean().item()
    t=2*((f+1)*.5).clamp_min(1e-6).pow(1.45)-1
    m['contrastD']=sum(batch(d,t).mean().item() for d in probes[3:6])/3
    results[tag]=m
    print(tag,*[round(m[k],6) for k in ['valD','distance','confidence','diversity','style','BA','isolated','faint','edge_gap','contrastD']],flush=True)
    Path('fine.json').write_text(json.dumps(results,indent=2))

