from evaluate import *
import time
D=load(s.Discriminator,old['D'])
@torch.no_grad()
def extra(f,r):
    a=metrics(f,r,D)
    y=batch(clf,f).argmax(1)
    p=F.avg_pool2d(f,4).flatten(1)
    # Average within-digit variation of coarse strokes, equal weight for each digit.
    a['style']=torch.stack([p[y==j].std(0).mean() for j in range(10)]).mean().item()
    a['isolated']=((f>.0)&(F.avg_pool2d((f>-.65).float(),3,1,1)<.15)).float().mean().item()
    a['coverage']=y.bincount(minlength=10).tolist()
    a['ink']=(f.mean().item()+1)/2
    a['edge_gap']=abs((f[:,:,:,1:]-f[:,:,:,:-1]).abs().mean().item()-(r[:,:,:,1:]-r[:,:,:,:-1]).abs().mean().item())
    return a
if __name__=='__main__':
    z=noise(4000,6211)
    report={}
    for tag in ['before','edge100','edge250','edge500','edge800','gray100','gray250','gray500','gray800','gray1000']:
        if tag!='before':
            for _ in range(120):
                if Path(tag+'.png').exists():break
                time.sleep(1)
        a=extra(batch(generator(tag),z),val)
        report[tag]=a
        print(tag,*[round(a[k],6) for k in ['distance','confidence','diversity','style','isolated','BA','probe0','probe1','probe2']],flush=True)
        Path('screen.json').write_text(json.dumps(report,indent=2))
