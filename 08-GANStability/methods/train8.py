from vision import *
def frozen(cls,sd):return load(cls,sd).requires_grad_(False)
def pair(seed):
    return [(frozen(s.Generator,read(f'aux{seed}_{i}.pt')),frozen(s.Discriminator,read(f'judge{seed}_{i}.pt'))) for i in [3500,7200,12000]]
if __name__=='__main__':
    # S3 Frozen vanilla models for cross-play. Identical schedule for all three strategies.
    refs=pair(913)+pair(6831)
    clf=frozen(Classifier,read('clf310.pt'))
    h0=batch(clf.conv,train)
    mu,sd=h0.mean(0),h0.std(0)
    freq=y[:len(train)].bincount()/len(train)
    for key in keys:
        anchor=frozen(s.Generator,base[key+'G'])
        g=copy.deepcopy(anchor).requires_grad_(True)
        avg=copy.deepcopy(anchor)
        d=load(s.Discriminator,base[key+'D'])
        og=torch.optim.Adam(g.parameters(),lr=.000055,betas=(.5,.999),fused=True)
        od=torch.optim.Adam(d.parameters(),lr=.000035,betas=(.5,.999),fused=True)
        rng=torch.Generator(device=device).manual_seed(6753)
        torch.manual_seed(5801)
        trace=[]
        for i in range(1,401):
            r=train[torch.randint(len(train),(128,),generator=rng,device=device)]
            z=noise(128,rng)
            a=anchor(z)
            f=g(z)
            other=refs[i%6][0](noise(64,rng))
            fake=torch.cat([other,f[:64].detach()])
            d.requires_grad_(True)
            u,v=d(torch.cat([r,fake])).chunk(2)
            dl=.5*(F.binary_cross_entropy(u,torch.full_like(u,.9 if key=='smoothing_' else 1.))+F.binary_cross_entropy(v,torch.zeros_like(v)))
            if key=='gp_':dl=dl+10*s.gradient_penalty(d,r,fake)
            od.zero_grad(set_to_none=True);dl.backward();od.step()
            d.requires_grad_(False)
            # S4 Consensus hard samples, protect digit identity and stroke distributions.
            t=f
            if i%4==0:t=F.interpolate(F.avg_pool2d(f,2),size=28,mode='bilinear',align_corners=False)*.25+.75*f
            err=torch.stack([F.softplus(-net.model[:-1](t.flatten(1))).flatten() for _,net in refs])
            cross=.65*err.mean()+.35*err.mean(0).topk(40).values.mean()
            adv=F.softplus(-d.model[:-1](f.flatten(1))).mean()
            h=clf.conv(f);logits=clf.head(h);q=logits.softmax(1)
            ident=F.kl_div(logits.log_softmax(1),clf(a).softmax(1),reduction='batchmean')
            match=(h.mean(0)-mu).square().mean()+(h.std(0)-sd).square().mean()
            bg=((F.max_pool2d(a,5,1,2)<-.35)*(f+1)/2).mean()
            gl=1.25*cross+.085*adv+.45*match+.1*ident+1.2*(f-a).abs().mean()+6*bg
            gl=gl+3*(freq-q.mean(0)).square().sum()+.3*torch.special.entr(q.clamp_min(1e-8)).sum(1).mean()+4*F.relu(.38-f.std(0).mean())
            og.zero_grad(set_to_none=True);gl.backward();torch.nn.utils.clip_grad_norm_(g.parameters(),2.);og.step();ema(avg,g,.05)
            trace.append(torch.stack([gl.detach(),dl.detach(),cross.detach()]))
            if i in [30,70,125,200,300,400]:
                print(key,i,trace[-1].tolist(),flush=True)
                torch.save(cpu(avg),f'{key}G{i}.pt');torch.save(cpu(d),f'{key}D{i}.pt')
        Path(key+'loss.json').write_text(json.dumps(torch.stack(trace).tolist()))

