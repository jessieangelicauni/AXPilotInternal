import pyarrow.parquet as pq,re
from collections import Counter
for l in('ko','en'):
    D=pq.read_table(f'/tmp/sc/d/{l}.parquet').to_pylist();print(l,len(D))
    for k in('age_diff_gold','hierarchy_gold','intimacy_gold'):print(k,Counter(d[k] for d in D).most_common(8),end=' ')
    print(Counter((d['hierarchy_gold'],d['age_diff_gold']) for d in D).most_common(8));print('speakers',Counter(len(set(re.findall(r'\[([A-Z])\]',d['dialogue']))) for d in D),'len',sorted(len(d['dialogue']) for d in D)[len(D)//2])
    print(D[3]['dialogue'][:500],D[3]['relation_high_probable_gold'])
