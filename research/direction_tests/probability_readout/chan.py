exec(open('/tmp/cal/exp.py').read().split("for m in(125")[0])
import json;ty=json.load(open('/tmp/q2/config.json'));ty=ty.get('text_config',ty)['layer_types'];print(len(ty),[i for i,t in enumerate(ty) if t=='full_attention'])
D=np.diff(Z,axis=2);A=np.array([t=='full_attention' for t in ty]);za=D[:,:,A].sum(2);zr=D[:,:,~A].sum(2)
for l,nm in((0,'English'),(1,'Korean')):
    a,r=za[l],zr[l];print(nm,'norm att',np.linalg.norm(a,axis=-1).mean().round(2),'rec',np.linalg.norm(r,axis=-1).mean().round(2),'acc att',(a.argmax(-1)==y).mean().round(3),'rec',(r.argmax(-1)==y).mean().round(3),'agree',(a.argmax(-1)==r.argmax(-1)).mean().round(3));g=a.argmax(-1)==r.argmax(-1);f=Z[l][:,-1].argmax(-1)==y;print('  final acc when channels agree',f[g].mean().round(3),'disagree',f[~g].mean().round(3))
def two(f,te):
    x=[torch.tensor(np.stack([za[l][q],zr[l][q]])) for l,q in((0,f),(1,te))];w=torch.zeros(2,dtype=torch.float64,requires_grad=True);o=torch.optim.LBFGS([w],max_iter=100,line_search_fn='strong_wolfe')
    def c():
        o.zero_grad();l=torch.nn.functional.cross_entropy((x[0]*w[:,None,None]).sum(0),torch.tensor(y[f]));l.backward();return l
    o.step(c);return sm((x[1]*w.detach()[:,None,None]).sum(0).numpy())
run('two channels, English',two);run('temperature, English',lambda f,te:sm(Z[1][te][:,-1]*T(Z[0][f][:,-1],y[f])))
