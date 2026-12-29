from teacher import *
# S3 Cache temperature-scaled teacher probabilities for independent offsets.
T=1.18
def cache():
    t=Teacher(320,2,.26).cuda().eval().requires_grad_(False)
    t.load_state_dict(read('t202.pt'))
    soft={}
    for off in offsets:
        w=windows(off)
        soft[off]=torch.cat([(t(z[:,:-1])/T).softmax(-1).half() for z in w.split(256)])
    return soft
offsets=random.Random(79).sample(range(100),12)
def fit(tag,soft=None,tune=False):
    torch.manual_seed(417)
    rng=random.Random(417)
    m=new()
    m.load_state_dict(read('long.pt' if tune else 'kd.pt'))
    a=shadow(m)
    opt=torch.optim.AdamW(m.parameters(),lr=.004,weight_decay=.01,fused=True)
    hist=[];best=-1;order=offsets.copy()
    for e in range(1,(16 if tune else 40)+1):
        if (e-1)%len(order)==0:rng.shuffle(order)
        off=order[(e-1)%len(order)]
        w=windows(off,tune)
        opt.param_groups[0]['lr']=.00055*.89**(e-1) if tune else .002*.93**max(0,e-12)
        for ix in torch.randperm(len(w),device=device).split(96):
            z=w[ix]
            y=z[:,1:].flatten()
            opt.zero_grad(set_to_none=True)
            h,_=m.lstm(locked(m.embedding(z[:,:-1]),.012))
            logits=m.fc(locked(h,.04)).flatten(0,1)
            ce=F.cross_entropy(logits,y)
            loss=ce
            if soft is not None:
                kd=-(soft[off][ix].float().flatten(0,1)*F.log_softmax(logits/T,-1)).sum(-1).mean()
                loss=.20*ce+.80*T*T*kd
            # S4 Adapt to original training blocks with a low LR and smoothed Top-1 error.
            if tune:
                pos=logits.gather(1,y[:,None]).squeeze(1)
                rival=logits.detach().clone().scatter_(1,y[:,None],-torch.inf).argmax(1,keepdim=True)
                gap=pos-logits.gather(1,rival).squeeze(1)
                loss=loss+.18*torch.sigmoid(-gap/.5).mean()
            loss.backward()
            nn.utils.clip_grad_norm_(m.parameters(),1.)
            opt.step()
            ema(a,m)
        if not tune and e%2:continue
        r=score(a,dev[::10]);hist.append(dict(epoch=e,**r))
        if r['acc']>best:
            best=r['acc'];selected=e
            torch.save(cpu(a),root/(tag+'.pt'))
        if e%6==0:print(tag,e,r,flush=True)
    a.load_state_dict(read(tag+'.pt'))
    report=dict(chosen=selected,dev=score(a,dev),history=hist)
    (root/(tag+'.json')).write_text(json.dumps(report,indent=2))
    print('selected',tag,selected,report['dev'],flush=True)
if __name__=='__main__':
    fit('long',cache())
    fit('adapt',tune=True)

