from screen import *
import time
def net(seed,i):
    p=Path(f'judge{seed}_{i}.pt')
    for _ in range(300):
        if p.exists() and p.stat().st_size>2100000:break
        time.sleep(1)
    return frozen(s.Discriminator,read(p))
# S14 Train a spatially shared stroke filter; fold it into the final affine layer.
def fit(k,tag,weight):
    a=frozen(s.Generator,base[k+'G'])
    g=copy.deepcopy(a)
    delta=nn.Parameter(torch.zeros(1,1,3,3,device=device))
    gain=nn.Parameter(torch.tensor(1.,device=device))
    bias=nn.Parameter(torch.tensor(0.,device=device))
    params=[delta,gain,bias]
    blocks=[{'params':params,'lr':.008}]
    if tag!='filter':
        hidden=list(g.model[1].parameters())+list(g.model[4].parameters())+list(g.model[7].parameters())
        for p in hidden:p.requires_grad_(True)
        blocks.append({'params':hidden,'lr':.001})
    opt=torch.optim.Adam(blocks,betas=(.7,.995),fused=True)
    rng=torch.Generator(device=device).manual_seed(44489)
    def transform(x):
        ker=delta-delta.mean()
        return gain*x+F.conv2d(F.pad(x,(1,1,1,1),mode='replicate'),ker)
    for i in range(1,281):
        z=noise(192,rng)
        x=g.model[:-1](z).view(-1,1,28,28)
        f=(transform(x)+bias).tanh()
        ref=a(z)
        # S15 Use mean probability directly with random realignment and balanced training stages.
        t=torch.roll(f,[(0,0),(0,1),(0,0),(-1,0),(0,0),(1,0),(0,-1)][i%7],(2,3))
        scores=torch.stack([row[(i+j)%4](t.contiguous()).flatten() for j,row in enumerate(teachers)])
        conf=scores.mean(0)
        h=clf0.conv(f)
        q=clf0.head(h).softmax(1)
        u,v=h.chunk(2)
        align=(h.mean(0)-mu).square().mean()+.045*((u.T.cov()-cov)*(v.T.cov()-cov)).mean()
        loss=-weight*(.8*conf.mean()+.2*conf.topk(64,largest=False).values.mean())
        loss=loss+.65*align+1.3*(f-ref).abs().mean()+5*F.relu(.40-f.std(0).mean())
        loss=loss+.22*torch.special.entr(q.clamp_min(1e-7)).sum(1).mean()+4*(q.mean(0)-freq).square().sum()
        loss=loss+20*(f.mean()-train_mean).square()+.18*delta.square().sum()
        opt.zero_grad(set_to_none=True);loss.backward();opt.step()
        if i in (40,90,160,220,280):
            with torch.no_grad():
                sd=cpu(g)
                w=g.model[9].weight.T.reshape(-1,1,28,28)
                sd['model.9.weight']=transform(w).flatten(1).T.contiguous().cpu()
                sd['model.9.bias']=(transform(g.model[9].bias.view(1,1,28,28))+bias).flatten().cpu()
                torch.save(sd,k+tag+str(i)+'.pt')
                print(k,tag,i,round(conf.mean().item(),4),round(gain.item(),3),round(bias.item(),3),flush=True)
if __name__=='__main__':
    clf0=frozen(Classifier,read('clf310.pt'))
    h0=batch(clf0.conv,train)
    mu,cov=h0.mean(0),h0.T.cov()
    freq=y[:len(train)].bincount()/len(train)
    train_mean=train.mean()
    teachers=[[net(seed,i) for i in (7200,12000,18000,23400)] for seed in [913,6831,81742]]
    for tag,w in [('filter',9),('latent',12),('strong',25)]:
        for k in keys:fit(k,tag,w)

