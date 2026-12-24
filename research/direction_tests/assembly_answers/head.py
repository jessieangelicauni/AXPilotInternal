import pandas as pd,numpy as np,warnings; warnings.filterwarnings('ignore')
from sklearn.linear_model import LogisticRegression; from sklearn.preprocessing import StandardScaler; from sklearn.pipeline import make_pipeline; from sklearn.model_selection import GroupKFold
from sklearn.neural_network import MLPClassifier; from sklearn.feature_extraction.text import TfidfVectorizer; from sklearn.metrics import roc_auc_score,log_loss
D=pd.read_pickle('/tmp/kh/train.pkl').reset_index(drop=True); X=np.zeros((len(D),3,1024),'f4')
for s in range(4): f=np.load(f'/tmp/kh/f{s}.npy'); X[s::4]=f
y=D.did.astype(int).values; cell=(D.neg_form+np.where(D.no,'+아니','+예')).values; P={k:np.zeros(len(D)) for k in('table','tfidf','lin12','lin18','lin24','mlp18')}
txt=(D.lq.str[-60:]+' '+np.where(D.no,'아니요','예')).values
for tr,te in GroupKFold(5).split(X,y,D.conf):
    m=pd.Series(y[tr]).groupby(cell[tr]).mean(); P['table'][te]=pd.Series(cell[te]).map(m).fillna(.5)
    v=TfidfVectorizer(analyzer='char_wb',ngram_range=(1,4),min_df=2); a=v.fit_transform(txt[tr]); P['tfidf'][te]=LogisticRegression(C=3,max_iter=500).fit(a,y[tr]).predict_proba(v.transform(txt[te]))[:,1]
    for l,n in enumerate(('lin12','lin18','lin24')): P[n][te]=make_pipeline(StandardScaler(),LogisticRegression(C=.001,max_iter=500)).fit(X[tr,l],y[tr]).predict_proba(X[te,l])[:,1]
    P['mlp18'][te]=make_pipeline(StandardScaler(),MLPClassifier((64,),alpha=1,early_stopping=True,random_state=0)).fit(X[tr,1],y[tr]).predict_proba(X[te,1])[:,1]
print('n',len(D),D.groupby(cell).did.agg(['size','mean']).round(2).to_dict())
for k,p in P.items(): print(f'{k:6s} acc {((p>.5)==y).mean():.3f} auc {roc_auc_score(y,p):.3f} nll {log_loss(y,p.clip(.01,.99)):.3f}',{c:round(float(((p>.5)==y)[cell==c].mean()),2) for c in sorted(set(cell))})
