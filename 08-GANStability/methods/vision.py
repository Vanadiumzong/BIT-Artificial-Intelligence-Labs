from pathlib import Path
import sys,os,copy,math,json
import student as s, dataset
import torch,torch.nn as nn,torch.nn.functional as F
device='cuda'
torch.backends.cudnn.allow_tf32=True
torch.backends.cuda.matmul.allow_tf32=True
run=Path('.')
conv=hasattr(s,'NOISE_DIM')
tag='B07' if conv else 'B08'
root=run
prev=root
keys=[''] if conv else ['vanilla_','smoothing_','gp_']
def read(path):return torch.load(path,map_location='cpu',weights_only=True)
base=read(root/'before/model.pt')['models']


def load(cls,sd):
    m=cls().cuda()
    m.load_state_dict(sd,strict=True)
    return m.eval()
def cpu(m):
    return {k:v.detach().cpu() for k,v in m.state_dict().items()}
def noise(n,rng=None):
    z=torch.randn(n,100,device='cuda',generator=rng)
    return z[:,:,None,None] if conv else z
def batch(m,x):
    return torch.cat([m(a) for a in x.split(256)])
def ema(m,src,rate):
    with torch.no_grad():
        torch._foreach_lerp_(list(m.parameters()),list(src.parameters()),rate)
        for a,b in zip(m.buffers(),src.buffers()):a.copy_(b)
torch.manual_seed(701)
data=dataset.load_benchmark(60000,42)
order=torch.randperm(len(data['images']),device='cuda')
x=torch.tensor(data['images'],device='cuda')[order]
y=torch.tensor(data['labels'],device='cuda',dtype=torch.long)[order]
train,val,test=x[:-8000],x[-8000:-4000],x[-4000:]
class Classifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv=nn.Sequential(nn.Conv2d(1,32,3,padding=1),nn.ReLU(),nn.MaxPool2d(2),
            nn.Conv2d(32,64,3,padding=1),nn.ReLU(),nn.MaxPool2d(2),nn.Conv2d(64,64,3,padding=1),
            nn.ReLU(),nn.Flatten(),nn.Linear(64*7*7,128),nn.ReLU())
        self.head=nn.Linear(128,10)
    def forward(self,x):
        return self.head(self.conv(x))
if __name__=='__main__':
    for seed in (310,311):
        torch.manual_seed(seed)
        clf=Classifier().cuda()
        opt=torch.optim.AdamW(clf.parameters(),lr=.002)
        for ep in range(6):
            if ep==4:opt.param_groups[0]['lr']=.0005
            clf.train()
            for ix in torch.randperm(len(train),device=device).split(256):
                loss=F.cross_entropy(clf(train[ix]),y[ix])
                opt.zero_grad()
                loss.backward()
                opt.step()
            with torch.no_grad():
                clf.eval()
                print(seed,ep,(batch(clf,val).argmax(-1)==y[-8000:-4000]).float().mean().item())
        torch.save(cpu(clf),run/f'clf{seed}.pt')


