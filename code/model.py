# Train "unsettling" scorer on WikiArt Emotions (human ratings), apply to AVAtt, compare gaze
import numpy as np, pandas as pd, sys
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import cross_val_predict, KFold
from scipy.stats import spearmanr, mannwhitneyu, pearsonr
S=sys.argv[1]
w=pd.read_csv(f'{S}/wae/WikiArt-Emotions/WikiArt-Emotions-All.tsv',sep='\t').set_index('ID')
w['unsettle']=w[['ImageOnly: fear','ImageOnly: disgust']].max(axis=1)  # share of raters saying fear or disgust (max as proxy)
e=np.load(f'{S}/wae_emb.npz'); ids=[i for i in e['ids'] if i in w.index]; k=[i in w.index for i in e['ids']]
X=e['E'][k]; y=w.loc[ids,'unsettle'].values
mdl=RidgeCV(alphas=np.logspace(-2,3,12))
cv=cross_val_predict(mdl,X,y,cv=KFold(5,shuffle=True,random_state=0))
print('train n',len(y),' CV Spearman',round(spearmanr(cv,y)[0],3),' Pearson',round(pearsonr(cv,y)[0],3))
mdl.fit(X,y)
a=np.load(f'{S}/avatt_emb.npz'); sc=pd.Series(mdl.predict(a['E']),index=a['ids'],name='unsettle_pred')
m=pd.read_csv(f'{S}/avatt/metadata.csv').set_index('image_id').join(sc)
g=pd.read_csv(f'{S}/gaze_metrics.csv').set_index('image_id'); m=m.join(g)
m=m[m.duplicate_of.isna()]
# validation on the paintings that are in both datasets (exact title+artist)
pairs={'avatt_0001':'The Starry Night','avatt_0003':'The Scream','avatt_0013':'Artillery','avatt_0030':'Horse Attacked by a Lion','avatt_0173':'Netherlandish Proverbs','avatt_0132':'Guernica','avatt_0246':'Silhouette fantastique','avatt_0224':'Blue Horse I','avatt_0279':'Variation: Field of Tulips','avatt_0257':'The Bard','avatt_0271':'The Three Philosophers','avatt_0267':'The Persistence of Memory','avatt_0273':'The Wounded Cuirassier','avatt_0227':'Mona Lisa','avatt_0249':'St. George and the Dragon','avatt_0011':'Angels Worshipping'}
v=[(m.loc[i,'unsettle_pred'],w[w.Title==t].iloc[0]['unsettle'],t) for i,t in pairs.items() if i in m.index]
vv=np.array([x[:2] for x in v],float); print('overlap n',len(v),' Spearman pred vs human',round(spearmanr(vv[:,0],vv[:,1])[0],2))
for p,h,t in sorted(v,key=lambda x:-x[1]): print(f'  {t:32s} human {h:.2f} pred {p:.2f}')
q=m.unsettle_pred.quantile([.25,.75]); m['group']=np.where(m.unsettle_pred>=q[.75],'unsettling',np.where(m.unsettle_pred<=q[.25],'calm','mid'))
print('\nTop 12 predicted unsettling:'); print(m.sort_values('unsettle_pred',ascending=False)[['title','artist','genre','unsettle_pred']].head(12).to_string())
print('\nBottom 6:'); print(m.sort_values('unsettle_pred')[['title','artist','genre','unsettle_pred']].head(6).to_string())
print('\nGaze: unsettling (top 25%) vs calm (bottom 25%)')
for c in ['mean_fix_ms','fix_per_5s','entropy','hot_share','spread']:
    a1=m[m.group=='unsettling'][c]; b1=m[m.group=='calm'][c]
    print(f'  {c:12s} unsettling {a1.mean():.3f} calm {b1.mean():.3f}  MWU p={mannwhitneyu(a1,b1).pvalue:.3f}  rho(all)={spearmanr(m.unsettle_pred,m[c])[0]:.2f}')
bins=pd.read_csv(f'{S}/gaze_bins.csv').merge(m[['group']],left_on='image_id',right_index=True)
print('\nShare of gaze on hotspot by second:'); print(bins.groupby(['group','sec']).hot_share.mean().unstack().round(3))
m.to_csv(f'{S}/avatt_scored.csv')
