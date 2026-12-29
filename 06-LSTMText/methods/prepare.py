from pathlib import Path
import urllib.request, hashlib, json, dataset, torch
root=Path(__file__).resolve().parent
url='https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt'
with urllib.request.urlopen(url,timeout=45) as f: raw=f.read().decode('utf8').replace('\r\n','\n')
local=Path(dataset.TXT_FILE).read_text(encoding='utf8')
prefix=raw[:300000]
assert len(raw)==1115394 and len(local)==270000
assert all(local[i:i+1000] in prefix for i in range(0,len(local),1000))
ct=torch.load('before/model.pt',weights_only=True,map_location='cpu')['metadata']['char_to_idx']
assert set(raw)==set(ct) and len(ct)==65
# S1 Exclude the entire benchmark range and remove repeated spans, without joining gaps.
tail=raw[300000:]
n=40
seen={prefix[i:i+n] for i in range(len(prefix)-n+1)}
pieces=[];start=0
for i in range(len(tail)-n+1):
    if tail[i:i+n] in seen:
        if i-start>=101:pieces.append(tail[start:i])
        start=i+n
if len(tail)-start>=101:pieces.append(tail[start:])
assert all(t[i:i+n] not in seen for t in pieces for i in range(len(t)-n+1))
b=dataset.load_benchmark()
blocks=lambda s:[s[i:i+1000] for i in range(0,len(s),1000)]
assert len(set(blocks(b['train_text']))|set(blocks(b['val_text'])))==270
assert not set(blocks(b['train_text']))&set(blocks(b['val_text']))
(root/'extra.json').write_text(json.dumps(pieces))
stats=dict(url=url,sha256=hashlib.sha256(raw.encode()).hexdigest(),excluded=len(prefix),ngram=n,extra=sum(map(len,pieces)),segments=len(pieces),local=len(local),train=len(b['train_text']),validation=len(b['val_text']))
print(stats)
(root/'stats.json').write_text(json.dumps(stats,indent=2))
