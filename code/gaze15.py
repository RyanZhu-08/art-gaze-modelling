# Second-by-second gaze over 15 s, unsettling vs calm
import pandas as pd, numpy as np, glob, sys
from scipy.stats import spearmanr, mannwhitneyu
import statsmodels.formula.api as smf
S=sys.argv[1]
sc=pd.read_csv(f'{S}/avatt_scored.csv').set_index('image_id')
sc=sc[sc.exposure_s==15]
rows=[]
for p in sorted(glob.glob(f'{S}/avatt/p*.parquet')):
    df=pd.read_parquet(p,columns=['image_id','scanpaths'])
    for iid,sps in zip(df.image_id,df.scanpaths):
        if iid not in sc.index: continue
        r=sc.loc[iid]; W=r.painting_x1-r.painting_x0; H=r.painting_y1-r.painting_y0
        # group hotspot = cell with most dwell in first 3 s across viewers (what grabbed the eye)
        allf=[]
        for s in sps:
            x=np.clip(((np.array(s['x'])-r.painting_x0)/W*6).astype(int),0,5); y=np.clip(((np.array(s['y'])-r.painting_y0)/H*6).astype(int),0,5)
            allf.append((x*6+y,np.array(s['onset_ms']),np.array(s['duration_ms'])))
        g=np.zeros(36)
        for c,o,d in allf:
            k=(o>=300)&(o<3000); np.add.at(g,c[k],d[k])
        hot=g.argmax()
        for ob,(c,o,d) in enumerate(allf):
            seen=set()
            for i in range(len(c)):
                sec=int(o[i]//1000)
                if sec>14: continue
                rows.append((iid,ob,sec,d[i],c[i]==hot,c[i] not in seen)); seen.add(c[i])
f=pd.DataFrame(rows,columns=['image_id','obs','sec','dur','on_hot','new_cell'])
f['block']=pd.cut(f.sec,[-1,2,5,8,11,14],labels=['0-3s','3-6s','6-9s','9-12s','12-15s'])
per=f.groupby(['image_id','block'],observed=True).agg(dur=('dur','mean'),hot=('on_hot','mean'),new=('new_cell','mean')).reset_index()
per=per.join(sc[['unsettle_pred','group','genre']],on='image_id')
print('n paintings',per.image_id.nunique(), per.drop_duplicates('image_id').group.value_counts().to_dict())
for v,lab in [('hot','share of fixations on the spot that grabbed eyes in first 3 s'),('dur','mean fixation ms'),('new','share of fixations landing on a new area')]:
    print('\n',lab); print(per[per.group!='mid'].groupby(['group','block'],observed=True)[v].mean().unstack().round(3))
# slope per painting: change from 0-3s to 12-15s, vs unsettle score
w=per.pivot(index='image_id',columns='block',values='hot')
d=pd.DataFrame({'drop_hot':w['0-3s']-w['12-15s']}).join(sc[['unsettle_pred','group','genre']])
w2=per.pivot(index='image_id',columns='block',values='dur'); d['dur_change']=w2['12-15s']-w2['0-3s']
w3=per.pivot(index='image_id',columns='block',values='new'); d['new_drop']=w3['0-3s']-w3['12-15s']
d['face']=d.genre.str.contains('portrait|genre|religious|mytholog|history',na=False).astype(int)
d['landscape']=d.genre.isin(['landscape','marine','cityscape']).astype(int)
for c in ['drop_hot','dur_change','new_drop']:
    a=d[d.group=='unsettling'][c];b=d[d.group=='calm'][c]
    print(f'\n{c}: unsettling {a.mean():.3f} calm {b.mean():.3f} MWU p={mannwhitneyu(a,b).pvalue:.3f}; rho with score (all) {spearmanr(d.unsettle_pred,d[c])[0]:.2f} p={spearmanr(d.unsettle_pred,d[c])[1]:.3f}')
    m=smf.ols(f'{c} ~ unsettle_pred + face + landscape',data=d).fit(); print('   controlled for faces/landscape: coef',round(m.params.unsettle_pred,3),'p',round(m.pvalues.unsettle_pred,3))
d.to_csv(f'{S}/gaze15_summary.csv'); per.to_csv(f'{S}/gaze15_blocks.csv',index=False)
