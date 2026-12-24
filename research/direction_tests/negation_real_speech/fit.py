import sys,json,torch,numpy as np,pickle
sys.path[:0]=['/tmp/dn/src']
from korean_decision.cancellation import train_head
from korean_decision.composition import training_rows
from korean_decision.gated_head import GatedHead,gated_loss
torch.set_num_threads(1);arm=sys.argv[1];c=json.load(open('/tmp/dn/configs/composition_dev2.json'));I,F=torch.load('/tmp/dn/F.pt',weights_only=False)
P={s:[x[torch.tensor(training_rows(I[s],'C_talk'))] for x in F[s]] for s in('train','validation')}
rs=[(train_head(P['train'],P['validation'],arm,r,100,c,GatedHead,gated_loss)[1],r) for r in c['rates']];r=min(rs)[1];O=[]
for sd in range(3):
    h=train_head(P['train'],P['validation'],arm,r,sd,c,GatedHead,gated_loss)[0].eval()
    with torch.no_grad():O.append({s:h(F[s][0],F[s][1])[0].numpy() for s in('real','validation')})
pickle.dump(O,open(f'/tmp/dn/o_{arm}.pkl','wb'));print(arm,rs)
