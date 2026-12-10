"""Reproducible 8-class benchmark on the original Safe/Unsafe Behaviours CCTV clips."""
import argparse, concurrent.futures, csv, hashlib, json, os, random, shutil, time, uuid
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
import cv2, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np, pandas as pd, pymysql, requests, torch
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, precision_recall_fscore_support
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight
from torch import nn
from torch.utils.data import Dataset, DataLoader
from torchvision.models import mobilenet_v3_small, MobileNet_V3_Small_Weights

REPO='Voxel51/Safe_and_Unsafe_Behaviours'; REV='7369ff1830b5f6c00f7d7383eeeaa90704bfc5b5'; DOI='10.17632/xjmtb22pff.1'
LABELS=['Safe Walkway Violation','Unauthorized Intervention','Opened Panel Cover','Carrying Overload with Forklift','Safe Walkway','Authorized Intervention','Closed Panel Cover','Safe Carrying']; UNSAFE=set(LABELS[:4]); IDX={v:i for i,v in enumerate(LABELS)}
MEAN=np.array([.485,.456,.406],np.float32); STD=np.array([.229,.224,.225],np.float32)
def log(**kw): print('SAFEOPS '+json.dumps(kw),flush=True)
def sha(path):
 h=hashlib.sha256()
 with open(path,'rb') as f:
  for b in iter(lambda:f.read(1024*1024),b''): h.update(b)
 return h.hexdigest()
def inventory(root):
 u=f'https://huggingface.co/datasets/{REPO}/resolve/{REV}/samples.json'; r=requests.get(u,timeout=90); r.raise_for_status()
 if r.headers.get('X-Repo-Commit')!=REV: raise RuntimeError('Pinned dataset revision changed')
 doc=r.json(); samples=doc.get('samples',[])
 if len(samples)!=691: raise RuntimeError(f'Expected 691 clips; found {len(samples)}')
 rows=[]; paths=set(); splits={'train':0,'test':0}
 for x in samples:
  p=str(x.get('filepath','')).replace('\\','/'); q=PurePosixPath(p); tags=set(x.get('tags') or [])&{'train','test'}; label=(x.get('ground_truth') or {}).get('label'); size=int((x.get('metadata') or {}).get('size_bytes') or 0)
  if not p.startswith('data/') or q.is_absolute() or '..' in q.parts or p in paths or len(tags)!=1 or label not in IDX or size<1: raise RuntimeError(f'Invalid manifest row: {p}')
  paths.add(p); split=next(iter(tags)); splits[split]+=1
  key=str((x.get('_id') or {}).get('$oid') or hashlib.sha1(p.encode()).hexdigest()); dest=root/'raw'/q; rows.append({'id':key,'source_path':p,'path':str(dest),'label':label,'split':split,'size':size})
 if splits!={'train':566,'test':125}: raise RuntimeError(f'Unexpected official split: {splits}')
 total=sum(x['size'] for x in rows)
 if shutil.disk_usage(root).free < total+1024**3: raise RuntimeError('Insufficient free disk for full dataset plus reserve')
 (root/'samples.json').write_bytes(r.content)
 card={'name':'Video Dataset for Safe and Unsafe Behaviours','doi':DOI,'license':'CC BY 4.0','repository':REPO,'revision':REV,'clips':691,'train':566,'test':125,'bytes':total,'GiB':round(total/1024**3,3),'manifest_sha256':hashlib.sha256(r.content).hexdigest()}
 (root/'dataset_card.json').write_text(json.dumps(card,indent=2)); pd.DataFrame(rows).to_csv(root/'manifest.csv',index=False); return rows,card
def get_one(x):
 p=Path(x['path']); p.parent.mkdir(parents=True,exist_ok=True)
 if p.exists() and p.stat().st_size==x['size']: return
 tmp=p.with_suffix(p.suffix+'.part'); url=f"https://huggingface.co/datasets/{REPO}/resolve/{REV}/{x['source_path']}"
 for n in range(5):
  off=tmp.stat().st_size if tmp.exists() else 0
  if off>x['size']: tmp.unlink(); off=0
  hd={'User-Agent':'SafeOpsEdge reproducible benchmark'}
  if off: hd['Range']=f'bytes={off}-'
  try:
   with requests.get(url,stream=True,headers=hd,timeout=(30,180)) as r:
    if off and r.status_code==206:
     if not r.headers.get('Content-Range','').startswith(f'bytes {off}-'): raise IOError('Bad Content-Range')
     mode='ab'
    else: r.raise_for_status(); mode='wb'
    with tmp.open(mode) as f:
     for b in r.iter_content(1024*1024):
      if b:f.write(b)
   if tmp.stat().st_size!=x['size']: raise IOError('Download size mismatch')
   tmp.replace(p); return
  except Exception:
   if n==4: raise
   time.sleep(2**n)
def download(rows, root):
 log(phase='download',clips=len(rows))
 done=0
 with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
  for _ in ex.map(get_one,rows):
   done+=1
   if done%25==0 or done==len(rows): log(phase='download',done=done,total=len(rows))
 for i,x in enumerate(rows,1):
  x['sha256']=sha(Path(x['path']))
  if i%100==0 or i==len(rows): log(phase='hash',done=i,total=len(rows))
 pd.DataFrame(rows).to_csv(root/'manifest.csv',index=False)
class Clips(Dataset):
 def __init__(self,rows,cache,augment=False,frames=4,size=160): self.rows=rows; self.cache=cache; self.aug=augment; self.frames=frames; self.size=size
 def __len__(self): return len(self.rows)
 def __getitem__(self,i):
  x=self.rows[i]; p=self.cache/(x['id']+'.npy')
  if not p.exists():
   cap=cv2.VideoCapture(x['path']); n=int(cap.get(cv2.CAP_PROP_FRAME_COUNT)); fr=[]; prev=None
   if not cap.isOpened() or n<1: raise RuntimeError('Unreadable source clip '+x['source_path'])
   for j in np.linspace(0,n-1,self.frames,dtype=int):
    cap.set(cv2.CAP_PROP_POS_FRAMES,int(j)); ok,b=cap.read()
    if not ok or b is None: b=prev
    else: prev=b.copy()
    if b is None: continue
    b=cv2.cvtColor(cv2.resize(b,(self.size,self.size)),cv2.COLOR_BGR2RGB); fr.append(b)
   cap.release()
   if not fr: raise RuntimeError('No frames decoded '+x['source_path'])
   while len(fr)<self.frames: fr.append(fr[-1].copy())
   np.save(p,np.stack(fr[:self.frames]).astype('uint8'),allow_pickle=False)
  a=np.load(p).astype(np.float32)/255
  if self.aug: a=np.clip(a*np.random.uniform(.9,1.1),0,1)
  a=(a-MEAN)/STD
  return torch.from_numpy(a).permute(0,3,1,2).contiguous(),IDX[x['label']],x['id'],x['source_path']
class Model(nn.Module):
 def __init__(self):
  super().__init__(); self.net=mobilenet_v3_small(weights=MobileNet_V3_Small_Weights.DEFAULT); self.net.classifier[-1]=nn.Linear(self.net.classifier[-1].in_features,8)
 def forward(self,x):
  b,t,c,h,w=x.shape; return self.net(x.reshape(b*t,c,h,w)).reshape(b,t,8).mean(1)
def score(y,p):
 pr,re,f,s=precision_recall_fscore_support(y,p,labels=LABELS,zero_division=0); yt=np.array([int(a in UNSAFE) for a in y]); yp=np.array([int(a in UNSAFE) for a in p]); bp,br,bf,bs=precision_recall_fscore_support(yt,yp,average='binary',zero_division=0)
 return {'accuracy':float(accuracy_score(y,p)),'balanced_accuracy':float(balanced_accuracy_score(y,p)),'macro_precision':float(pr.mean()),'macro_recall':float(re.mean()),'macro_f1':float(f.mean()),'unsafe_precision':float(bp),'unsafe_recall':float(br),'unsafe_f1':float(bf),'per_class':{l:{'precision':float(pr[i]),'recall':float(re[i]),'f1':float(f[i]),'support':int(s[i])} for i,l in enumerate(LABELS)},'confusion_matrix':confusion_matrix(y,p,labels=LABELS).tolist(),'test_clips':len(y)}
def infer(m,loader,device):
 ys=[]; ps=[]; probs=[]; keys=[]; paths=[]; lat=[]; m.eval()
 with torch.inference_mode():
  for x,y,k,p in loader:
   x=x.to(device); t=time.perf_counter(); z=m(x); ms=(time.perf_counter()-t)*1000/len(p); q=torch.softmax(z,1).cpu().numpy(); pred=q.argmax(1); ys+=y.tolist(); ps+=pred.tolist(); probs+=q.tolist(); keys+=list(k); paths+=list(p); lat += [ms]*len(p)
 return ys,ps,np.asarray(probs),keys,paths,lat
def main():
 ap=argparse.ArgumentParser(); ap.add_argument('--epochs',type=int,default=6); ap.add_argument('--batch-size',type=int,default=4); ap.add_argument('--frames',type=int,default=4); ap.add_argument('--size',type=int,default=160); ap.add_argument('--seed',type=int,default=42); a=ap.parse_args()
 random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed); torch.set_num_threads(4); ROOT=Path('data/real-cctv'); OUT=Path('artifacts/real-cctv'); ROOT.mkdir(parents=True,exist_ok=True); OUT.mkdir(parents=True,exist_ok=True); cache=ROOT/'frames'; cache.mkdir(exist_ok=True)
 rows,card=inventory(ROOT); log(phase='inventory',dataset=card); download(rows,ROOT)
 train=[x for x in rows if x['split']=='train']; test=[x for x in rows if x['split']=='test']; tr,va=train_test_split(train,test_size=.15,random_state=a.seed,stratify=[x['label'] for x in train]);
 trL=DataLoader(Clips(tr,cache,True,a.frames,a.size),batch_size=a.batch_size,shuffle=True,num_workers=2); vaL=DataLoader(Clips(va,cache,False,a.frames,a.size),batch_size=a.batch_size,shuffle=False,num_workers=2); teL=DataLoader(Clips(test,cache,False,a.frames,a.size),batch_size=a.batch_size,shuffle=False,num_workers=2)
 dev=torch.device('cuda' if torch.cuda.is_available() else 'cpu'); m=Model().to(dev); weights=compute_class_weight('balanced',classes=np.array(LABELS),y=np.array([x['label'] for x in tr])); lossfn=nn.CrossEntropyLoss(weight=torch.tensor(weights,dtype=torch.float32,device=dev)); opt=torch.optim.AdamW(m.parameters(),lr=3e-4,weight_decay=1e-4); best=-1; bestep=0; hist=[]
 for ep in range(1,a.epochs+1):
  m.train(); total=0; n=0
  for bi,(x,y,_,_) in enumerate(trL,1):
   x=x.to(dev); y=y.to(dev); opt.zero_grad(set_to_none=True); z=m(x); loss=lossfn(z,y); loss.backward(); nn.utils.clip_grad_norm_(m.parameters(),2); opt.step(); total+=loss.item()*len(y); n+=len(y)
   if bi%20==0 or bi==len(trL): log(phase='train',epoch=ep,epochs=a.epochs,batch=bi,batches=len(trL),loss=round(loss.item(),4))
  vy,vp,_,_,_,_=infer(m,vaL,dev); vm=score([LABELS[i] for i in vy],[LABELS[i] for i in vp]); row={'epoch':ep,'train_loss':total/n,'val_accuracy':vm['accuracy'],'val_macro_f1':vm['macro_f1']}; hist.append(row); log(phase='validation',**row)
  if vm['macro_f1']>best: best=vm['macro_f1']; bestep=ep; torch.save({'state_dict':m.state_dict(),'labels':LABELS,'revision':REV,'best_epoch':ep},OUT/'best_model.pt')
 m.load_state_dict(torch.load(OUT/'best_model.pt',map_location=dev,weights_only=False)['state_dict']); yt,yp,prob,keys,paths,lat=infer(m,teL,dev); y=[LABELS[i] for i in yt]; p=[LABELS[i] for i in yp]; met=score(y,p); rid=str(uuid.uuid4()); config={'run_id':rid,'revision':REV,'doi':DOI,'model':'MobileNetV3-Small + 4-frame mean-logit','seed':a.seed,'device':str(dev),'best_epoch':bestep,'train':len(tr),'validation':len(va),'test':len(test),'completed_at':datetime.now(timezone.utc).isoformat(),'mean_model_ms_per_clip':float(np.mean(lat))}; met['run']=config; met['dataset']=card
 preds=[]; unsafe_ix=[i for i,l in enumerate(LABELS) if l in UNSAFE]
 for i in range(len(y)): preds.append({'clip_id':keys[i],'source_path':next(x['source_path'] for x in rows if x['id']==keys[i]),'truth':y[i],'prediction':p[i],'confidence':float(prob[i].max()),'unsafe_probability':float(prob[i,unsafe_ix].sum()),'correct':y[i]==p[i]})
 (OUT/'metrics.json').write_text(json.dumps(met,indent=2)); (OUT/'history.json').write_text(json.dumps(hist,indent=2)); pd.DataFrame(preds).to_csv(OUT/'predictions.csv',index=False)
 fig,ax=plt.subplots(figsize=(12,9)); im=ax.imshow(met['confusion_matrix']); fig.colorbar(im,ax=ax); ax.set_xticks(range(8),LABELS,rotation=45,ha='right'); ax.set_yticks(range(8),LABELS); ax.set_xlabel('Predicted'); ax.set_ylabel('Ground truth'); fig.tight_layout(); fig.savefig(OUT/'confusion_matrix.png',dpi=160); plt.close(fig)
 sql=pymysql.connect(host='127.0.0.1',port=3306,user='safeops',password='safeops_local_password',database='safeops_v3',autocommit=False)
 with sql.cursor() as c:
  c.execute('CREATE TABLE IF NOT EXISTS benchmark_runs (run_id VARCHAR(36) PRIMARY KEY, dataset_revision VARCHAR(64), dataset_doi VARCHAR(96), model VARCHAR(128), best_epoch INT, train_count INT, val_count INT, test_count INT, accuracy DOUBLE, balanced_accuracy DOUBLE, macro_f1 DOUBLE, unsafe_recall DOUBLE, completed_at VARCHAR(40)) ENGINE=InnoDB')
  c.execute('CREATE TABLE IF NOT EXISTS benchmark_predictions (run_id VARCHAR(36), clip_id VARCHAR(128), source_path VARCHAR(512), true_label VARCHAR(128), predicted_label VARCHAR(128), confidence DOUBLE, unsafe_probability DOUBLE, correct BOOLEAN, PRIMARY KEY(run_id,clip_id)) ENGINE=InnoDB')
  c.execute('INSERT INTO benchmark_runs VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)',(rid,REV,DOI,config['model'],bestep,len(tr),len(va),len(test),met['accuracy'],met['balanced_accuracy'],met['macro_f1'],met['unsafe_recall'],config['completed_at']))
  c.executemany('INSERT INTO benchmark_predictions VALUES (%s,%s,%s,%s,%s,%s,%s,%s)',[(rid,v['clip_id'],v['source_path'],v['truth'],v['prediction'],v['confidence'],v['unsafe_probability'],v['correct']) for v in preds])
 sql.commit(); sql.close(); (OUT/'benchmark-report.md').write_text('# SafeOps original CCTV benchmark\n\n'+json.dumps({'run':config,'metrics':{k:v for k,v in met.items() if k not in ('per_class','confusion_matrix','dataset')}},indent=2)+'\n\n## Per-class\n\n'+ '\n'.join('| '+k+' | '+str(v['precision'])+' | '+str(v['recall'])+' | '+str(v['f1'])+' | '+str(v['support'])+' |' for k,v in met['per_class'].items()))
 log(phase='complete',run_id=rid,accuracy=met['accuracy'],balanced_accuracy=met['balanced_accuracy'],macro_f1=met['macro_f1'],unsafe_recall=met['unsafe_recall'],test_clips=met['test_clips'])
if __name__=='__main__': main()