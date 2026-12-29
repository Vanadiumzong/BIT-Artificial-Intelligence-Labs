from compare import *
probes.extend([load(s.Discriminator,read(f'check{i}.pt')) for i in [800,1800,3200]])
def assess(f,r):
    m=extra(f,r)
    for i,tag in enumerate(['trainD','valD','blindD'][:len(probes)//3]):
        m[tag]=sum(m[f'probe{j}'] for j in range(i*3,i*3+3))/3
    return m
if __name__=='__main__':
    z=noise(5000,1957)
    results={}
    for tag in ['before','score65']+[f'{s}{i}' for s in ['balance','strong'] for i in [50,125,250,400,600]]:
        if tag not in ['before','score65']:
            for _ in range(100):
                if Path(tag+'.png').exists():break
                time.sleep(1)
        g=generator(tag) if tag!='score65' else load(s.Generator,read('score65.pt')['models']['G'])
        m=assess(batch(g,z),val)
        results[tag]=m
        print(tag,*[round(m[k],6) for k in ['trainD','valD','distance','confidence','diversity','style','BA','isolated']],flush=True)
        Path('screen.json').write_text(json.dumps(results,indent=2))
