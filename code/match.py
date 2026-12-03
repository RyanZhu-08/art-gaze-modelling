import pandas as pd, re, sys, difflib, unicodedata
S=sys.argv[1]
m=pd.read_csv(f'{S}/avatt/metadata.csv')
w=pd.read_csv(f'{S}/wae/WikiArt-Emotions/WikiArt-Emotions-All.tsv',sep='\t')
def n(s):
    s=unicodedata.normalize('NFKD',str(s)).encode('ascii','ignore').decode().lower()
    return re.sub(r'[^a-z0-9 ]','',s).strip()
w['a']=w.Artist.map(n); w['t']=w.Title.map(n)
print('WAE artworks',len(w))
hits=[]
for _,r in m.dropna(subset=['artist']).iterrows():
    a=n(r.artist); last=a.split()[-1]
    sub=w[w.a.str.contains(last)]
    if r.title!=r.title or sub.empty: continue
    t=n(r.title)
    best=max(sub.itertuples(), key=lambda x: difflib.SequenceMatcher(None,t,x.t).ratio())
    sc=difflib.SequenceMatcher(None,t,best.t).ratio()
    hits.append((r.image_id,r.artist,r.title,best.Artist,best.Title,round(sc,2),best._asdict().get('_13')))
h=pd.DataFrame(hits,columns=['id','artist','title','w_artist','w_title','score','x'])
print(h.sort_values('score',ascending=False).to_string())
# artists in common
aa=set(m.artist.dropna().map(lambda s:n(s).split()[-1])); print('artist surnames in both:',sorted(x for x in aa if w.a.str.contains(x).any()))
