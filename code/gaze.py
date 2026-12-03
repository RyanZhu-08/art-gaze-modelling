# Per-painting gaze metrics from AVAtt scanpaths
import pandas as pd, numpy as np, glob, sys
S=sys.argv[1]
m=pd.read_csv(f'{S}/avatt/metadata.csv').set_index('image_id')
rows=[];bins=[]
for p in sorted(glob.glob(f'{S}/avatt/p*.parquet')):
    df=pd.read_parquet(p,columns=['image_id','scanpaths'])
    for iid,sps in zip(df.image_id,df.scanpaths):
        r=m.loc[iid]; W=r.painting_x1-r.painting_x0; H=r.painting_y1-r.painting_y0
        X=[];Y=[];D=[];O=[];first=[];nfix=[]
        for s in sps:
            o=np.array(s['onset_ms']); k=o<5000
            x=(np.array(s['x'])[k]-r.painting_x0)/W; y=(np.array(s['y'])[k]-r.painting_y0)/H
            X+=list(x);Y+=list(y);D+=list(np.array(s['duration_ms'])[k]);O+=list(o[k]); nfix.append(k.sum())
            first.append(np.array(s['duration_ms'])[0])
        X=np.array(X);Y=np.array(Y);D=np.array(D);O=np.array(O)
        # entropy of 8x8 duration-weighted grid (lower = gaze more concentrated)
        g,_,_=np.histogram2d(np.clip(X,0,.999),np.clip(Y,0,.999),bins=8,range=[[0,1],[0,1]],weights=D); pr=g.ravel()/g.sum()
        ent=-(pr[pr>0]*np.log2(pr[pr>0])).sum()/6
        hot=np.unravel_index(g.argmax(),g.shape)
        cx=np.clip((X*8).astype(int),0,7); cy=np.clip((Y*8).astype(int),0,7); onhot=(cx==hot[0])&(cy==hot[1])
        # share of time on hottest cell per second (does attention stay on the hotspot?)
        for sec in range(5):
            k=(O>=sec*1000)&(O<(sec+1)*1000); bins.append((iid,sec,(D[k]*onhot[k]).sum()/max(D[k].sum(),1)))
        rows.append(dict(image_id=iid,n_obs=len(sps),fix_per_5s=np.mean(nfix),mean_fix_ms=D.mean(),entropy=ent,hot_share=(D*onhot).sum()/D.sum(),spread=np.sqrt(X.var()+Y.var())))
pd.DataFrame(rows).to_csv(f'{S}/gaze_metrics.csv',index=False)
pd.DataFrame(bins,columns=['image_id','sec','hot_share']).to_csv(f'{S}/gaze_bins.csv',index=False)
print(pd.DataFrame(rows).describe().round(3))
