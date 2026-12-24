import random
CHO='ㄱㄲㄴㄷㄸㄹㅁㅂㅃㅅㅆㅇㅈㅉㅊㅋㅌㅍㅎ';JUNG='ㅏㅐㅑㅒㅓㅔㅕㅖㅗㅘㅙㅚㅛㅜㅝㅞㅟㅠㅡㅢㅣ';JONG=' ㄱㄲㄳㄴㄵㄶㄷㄹㄺㄻㄼㄽㄾㄿㅀㅁㅂㅄㅅㅆㅇㅈㅊㅋㅌㅍㅎ'
K=['ㅂㅈㄷㄱㅅㅛㅕㅑㅐㅔ','ㅁㄴㅇㄹㅎㅗㅓㅏㅣ','ㅋㅌㅊㅍㅠㅜㅡ']
def nb(j):
    for r,x in enumerate(K):
        if j in x:
            i=x.index(j);o=[x[k] for k in(i-1,i+1) if 0<=k<len(x)]
            for q in(r-1,r+1):
                if 0<=q<3: o+=[K[q][k] for k in(i-1,i) if 0<=k<len(K[q])]
            return o
    return []
def dec(c): n=ord(c)-44032;return n//588,n%588//28,n%28
def com(a,b,c): return chr(44032+a*588+b*28+c)
def typo(w,rng,kind=None):
    I=[i for i,c in enumerate(w) if '가'<=c<='힣']
    for _ in range(30):
        if not I: return w
        i=rng.choice(I);a,b,c=dec(w[i]);k=kind or rng.choice(['sub','jong','trans','rep'])
        if k=='sub':
            s=rng.choice([0,1,2] if c else [0,1]);n=nb((CHO[a],JUNG[b],JONG[c])[s]);T=(CHO,JUNG,JONG)[s];n=[x for x in n if x in T]
            if not n: continue
            v=[a,b,c];v[s]=T.index(rng.choice(n));r=com(*v)
        elif k=='jong':
            if not c: continue
            r=com(a,b,0)
        elif k=='trans': r=JUNG[b]+CHO[a]+(JONG[c] if c else '')
        else: r=w[i]+(JONG[c] if c else JUNG[b])
        if r!=w[i]: return w[:i]+r+w[i+1:]
    return w
def noise(t,p,rng,kind=None): return ' '.join(typo(w,rng,kind) if rng.random()<p else w for w in t.split(' '))
