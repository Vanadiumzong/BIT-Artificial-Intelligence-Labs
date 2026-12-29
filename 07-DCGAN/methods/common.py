from pathlib import Path
import torch,torch.nn as nn,torch.nn.functional as F,student as s,dataset,copy,json,sys,math
torch.backends.cuda.matmul.allow_tf32=True
torch.backends.cudnn.allow_tf32=True
def read(p):return torch.load(p,weights_only=True,map_location='cpu')
old=read('before/model.pt')['models']
def load(cls,sd):
    m=cls().cuda()
    m.load_state_dict(sd,strict=True)
    return m.eval().requires_grad_(False)
def cpu(m):return {k:v.detach().cpu() for k,v in m.state_dict().items()}
def noise(n,seed=None):
    gen=None if seed is None else torch.Generator(device='cuda').manual_seed(seed)
    return torch.randn(n,100,1,1,device='cuda',generator=gen)
def batch(m,x):return torch.cat([m(t) for t in x.split(256)])
@torch.no_grad()
def ema(m,src,r):
    torch._foreach_lerp_(list(m.parameters()),list(src.parameters()),r)
    for u,v in zip(m.buffers(),src.buffers()):u.copy_(v)
torch.manual_seed(701)
d=dataset.load_benchmark(60000,42)
idx=torch.randperm(len(d['images']),device='cuda')
x=torch.tensor(d['images'],device='cuda')[idx]
train,val,test=x[:-8000],x[-8000:-4000],x[-4000:]
class Classifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv=nn.Sequential(nn.Conv2d(1,32,3,padding=1),nn.ReLU(),nn.MaxPool2d(2),
            nn.Conv2d(32,64,3,padding=1),nn.ReLU(),nn.MaxPool2d(2),nn.Conv2d(64,64,3,padding=1),
            nn.ReLU(),nn.Flatten(),nn.Linear(64*7*7,128),nn.ReLU())
        self.head=nn.Linear(128,10)
    def forward(self,x):return self.head(self.conv(x))
def real(n):return train[torch.randint(len(train),(n,),device='cuda')]
if __name__=='__main__':
    torch.manual_seed(491)
    g=s.Generator().cuda();dis=s.Discriminator().cuda()
    go=torch.optim.Adam(g.parameters(),lr=.0002,betas=(.5,.999),fused=True)
    do=torch.optim.Adam(dis.parameters(),lr=.0002,betas=(.5,.999),fused=True)
    bce=F.binary_cross_entropy
    fixed=load(s.Generator,old['G'])(noise(1024,19))
    for name,t in [('real',val),('old',fixed)]:
        print(name,t.mean().item(),t.std(0).mean().item(),(t>.98).float().mean().item(),(t<-.98).float().mean().item())
    for i in range(1,2401):
        dis.train().requires_grad_(True)
        f=g(noise(96))
        u=dis(real(96));v=dis(f.detach())
        loss=bce(u,torch.ones_like(u))+bce(v,torch.zeros_like(v))
        do.zero_grad(set_to_none=True);loss.backward();do.step()
        dis.requires_grad_(False)
        q=dis(f)
        loss=bce(q,torch.ones_like(q))
        go.zero_grad(set_to_none=True);loss.backward();go.step()
        if i in [400,1200,2400]:
            dis.eval()
            print(i,batch(dis,val[:1024]).mean().item(),batch(dis,fixed).mean().item(),flush=True)
            torch.save(cpu(dis),f'probe{i}.pt')
            torch.save(cpu(g),f'aux{i}.pt')

