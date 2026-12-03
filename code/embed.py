import sys, glob, os, io, numpy as np, torch, open_clip, pandas as pd
from PIL import Image
Image.MAX_IMAGE_PIXELS=None
S=sys.argv[1]; torch.set_num_threads(4)
model,_,pre=open_clip.create_model_and_transforms('ViT-B-32',pretrained='laion2b_s34b_b79k'); model.eval()
def emb(imgs):
    with torch.no_grad():
        x=torch.stack([pre(i.convert('RGB')) for i in imgs]); e=model.encode_image(x); return (e/e.norm(dim=-1,keepdim=True)).numpy()
# AVAtt: crop painting area
parts=sorted(glob.glob(f'{S}/avatt/p*.parquet'))
m=pd.read_csv(f'{S}/avatt/metadata.csv').set_index('image_id')
ids=[];E=[]
for p in parts:
    df=pd.read_parquet(p,columns=['image_id','image'])
    for iid,im in zip(df.image_id,df.image):
        img=Image.open(io.BytesIO(im['bytes'])); r=m.loc[iid]
        img=img.crop((r.painting_x0,r.painting_y0,r.painting_x1,r.painting_y1))
        ids.append(iid); E.append(emb([img])[0])
np.savez(f'{S}/avatt_emb.npz',ids=ids,E=np.array(E)); print('avatt',len(ids),flush=True)
files=sorted(glob.glob(f'{S}/waeimg/*.jpg')); ids=[];E=[]
for k in range(0,len(files),32):
    b=[];bi=[]
    for f in files[k:k+32]:
        try: im=Image.open(f); im.load(); im.thumbnail((448,448)); b.append(im); bi.append(os.path.basename(f)[:-4])
        except Exception as ex: pass
    E.extend(emb(b)); ids.extend(bi)
    if k%640==0: print(k,flush=True)
np.savez(f'{S}/wae_emb.npz',ids=ids,E=np.array(E)); print('wae',len(ids))
