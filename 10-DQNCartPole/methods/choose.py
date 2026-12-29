from pathlib import Path
import sys,torch,contextlib,io,json,shutil
sys.path.insert(0,str(Path('student').resolve()))
import student as s, dataset
torch.set_num_threads(1)
env=dataset.create_env(seed=7000)
net=s.DQN(4,2)
assert s.count_parameters(net)==17410
def evaluate(p,n,seed):
    state=torch.load(p,map_location='cpu',weights_only=True)
    net.load_state_dict(state,strict=True)
    with contextlib.redirect_stdout(io.StringIO()):
        rewards,_=s.evaluate_policy(env,net,torch.device('cpu'),n,seed)
    return sum(rewards)/n
# S7 Select using validation seeds distinct from the final runs.
paths=sorted(Path('.').glob('run*/checkpoints/ep*.pth'))
screen={str(p):evaluate(p,5,7000) for p in paths}
best=sorted(screen,key=screen.get,reverse=True)[:10]
print('screen',[(p,screen[p]) for p in best[:3]])
scores={p:evaluate(p,32,9000) for p in best}
winner=max(scores,key=scores.get)
print('best',winner,scores[winner])
Path('selection.json').write_text(json.dumps(dict(winner=winner,validation=scores,screen=screen),indent=2))
Path('selected').mkdir(exist_ok=True)
shutil.copyfile(winner,'selected/dqn_model.pth')
env.close()
