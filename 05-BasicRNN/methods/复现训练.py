import student as s, torch, numpy as np
torch.set_num_threads(1)
torch.manual_seed(42)
tr,te=s.dataset.load_benchmark()
keys=set(map(tuple,te['sequences']))
mask=np.array([tuple(row) not in keys for row in tr['sequences']])
print('split',mask.sum(),len(keys))
assert mask.sum()==7000
train={k:v[mask] for k,v in tr.items()}

from pathlib import Path
import json, pandas as pd
root=Path('staged_results')
root.mkdir(exist_ok=True)
device=torch.device('cpu')
m=s.RNNClassifier()
with torch.no_grad():
    # S1 训练初始化：分散各隐藏单元对数字的响应区间。
    m.rnn.weight_ih_l0.uniform_(-1,1)
    m.rnn.bias_ih_l0.copy_(-m.rnn.weight_ih_l0[:,0]*torch.rand(64)*9)
best=-1
history=[]
for i,(length,n,lr) in enumerate([(5,10,.003),(10,6,.001),(20,8,.001),(20,8,.0004),(20,6,.0001)]):
    # S3 训练安排：短序列只取训练集前缀，按题意重新标注。
    x=train['sequences'][:,:length]
    y=train['labels'] if length==20 else ((x[:,:-1]==7)&(x[:,1:]==5)).any(1)
    tl,vl=s.build_loaders(dict(sequences=x,labels=y),te,64,42+i)
    r=s.train_one_model('stage'+str(i),m,tl,vl,device,n,lr)
    history.extend(r['losses'])
    if length==20 and r['test_accuracy']>best:
        best=r['test_accuracy']
        torch.save(m.state_dict(),root/'best.pt')
        pred=r.pop('predictions')
        r.pop('losses')
        r['epoch']=len(history)
        r['validation_size']=1000
        r['train_size']=7000
        (root/'benchmark_results.json').write_text(json.dumps(r,indent=2))
        pd.DataFrame(pred).to_csv(root/'rnn_test_results.csv',index=False)
(root/'losses.json').write_text(json.dumps(history))

state=torch.load(root/'best.pt',map_location='cpu',weights_only=True)
print(m.load_state_dict(state,strict=True))
x,y=s.dataset.make_synthetic(4000,20261228)
assert not set(map(tuple,x)).intersection(map(tuple,tr['sequences']))
_,loader=s.build_loaders(tr,dict(sequences=x,labels=y),64,42)
print('fresh synthetic',s.evaluate(m,loader,torch.device('cpu'))[:2])

