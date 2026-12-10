"""SafeOps full eight-class temporal video benchmark."""
from __future__ import annotations
import argparse, json, os, random, time, uuid
from pathlib import Path
import cv2, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np, pandas as pd, torch
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, precision_recall_fscore_support
from sklearn.model_selection import train_test_split
from torch import nn
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from torchvision.models.video import R3D_18_Weights, r3d_18
import benchmark_runner as source

LABELS, IDX, UNSAFE = source.LABELS, source.IDX, source.UNSAFE
UNSAFE_INDEX = np.asarray([int(x in UNSAFE) for x in LABELS], dtype=np.int64)
FAMILY_INDEX = np.asarray([i if i < 4 else i - 4 for i in range(8)], dtype=np.int64)
MEAN = np.asarray([0.43216, 0.394666, 0.37645], np.float32)
STD = np.asarray([0.22803, 0.22145, 0.216989], np.float32)

def seed_all(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def letterbox(frame, width, height):
    h, w = frame.shape[:2]
    scale = min(width / w, height / h)
    rw, rh = max(1, round(w * scale)), max(1, round(h * scale))
    resized = cv2.resize(frame, (rw, rh), interpolation=cv2.INTER_AREA)
    canvas = np.zeros((height, width, 3), dtype=np.uint8)
    x, y = (width-rw)//2, (height-rh)//2
    canvas[y:y+rh, x:x+rw] = resized
    return canvas

class VideoClips(Dataset):
    def __init__(self, rows, cache, frames=16, width=112, height=112, augment=False):
        self.rows = rows.reset_index(drop=True) if hasattr(rows, "reset_index") else list(rows)
        self.cache, self.frames, self.width, self.height = Path(cache), frames, width, height
        self.augment = augment
        self.cache.mkdir(parents=True, exist_ok=True)
    def __len__(self): return len(self.rows)
    def _decode(self, row):
        cap = cv2.VideoCapture(str(row["path"]))
        if not cap.isOpened(): raise RuntimeError("Cannot open clip: " + str(row["path"]))
        count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if count < 1:
            cap.release(); raise RuntimeError("No frames in clip: " + str(row["path"]))
        indices = np.linspace(0, count-1, self.frames, dtype=np.int64)
        frames, previous = [], None
        try:
            for idx in indices:
                cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
                ok, frame = cap.read()
                if ok and frame is not None: previous = frame.copy()
                elif previous is None: continue
                frame = previous.copy()
                frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                frames.append(letterbox(frame, self.width, self.height))
        finally: cap.release()
        if not frames: raise RuntimeError("No decodable frames: " + str(row["path"]))
        while len(frames) < self.frames: frames.append(frames[-1].copy())
        return np.stack(frames[:self.frames]).astype(np.uint8)
    def __getitem__(self, index):
        row = self.rows.iloc[index] if hasattr(self.rows, "iloc") else self.rows[index]
        path = self.cache / f'{row["id"]}_{self.frames}_{self.width}x{self.height}.npy'
        if not path.is_file():
            arr = self._decode(row)
            tmp = path.with_name(path.name + f".{os.getpid()}.tmp")
            with tmp.open("wb") as f: np.save(f, arr, allow_pickle=False)
            try: tmp.replace(path)
            except FileNotFoundError: pass
        frames = np.load(path, allow_pickle=False).astype(np.float32) / 255.0
        if self.augment:
            brightness = float(np.random.uniform(.88, 1.12))
            contrast = float(np.random.uniform(.90, 1.10))
            gains = np.random.uniform(.96, 1.04, size=(1,1,1,3)).astype(np.float32)
            mean = frames.mean(axis=(0,1,2), keepdims=True)
            frames = np.clip(((frames-mean)*contrast+mean)*brightness*gains, 0, 1)
        frames = (frames - MEAN.reshape(1,1,1,3)) / STD.reshape(1,1,1,3)
        clip = torch.from_numpy(frames).permute(3,0,1,2).contiguous()
        return clip, torch.tensor(IDX[str(row["label"])], dtype=torch.long), str(row["source_path"])

class SafeOpsR3D(nn.Module):
    architecture = "r3d_18_kinetics400_multitask_v1"
    def __init__(self):
        super().__init__()
        self.backbone = r3d_18(weights=R3D_18_Weights.DEFAULT)
        self.backbone.fc = nn.Identity()
        self.class_head = nn.Sequential(nn.Dropout(.35), nn.Linear(512,8))
        self.safety_head = nn.Sequential(nn.Dropout(.25), nn.Linear(512,2))
        self.family_head = nn.Sequential(nn.Dropout(.25), nn.Linear(512,4))
    def forward(self, clip):
        f = self.backbone(clip)
        return {"class_logits": self.class_head(f),
                "safety_logits": self.safety_head(f),
                "family_logits": self.family_head(f)}

def combined_logits(o, sw, fw):
    return (o["class_logits"]
        + sw * torch.log_softmax(o["safety_logits"],1)[:,torch.as_tensor(UNSAFE_INDEX,device=o["class_logits"].device)]
        + fw * torch.log_softmax(o["family_logits"],1)[:,torch.as_tensor(FAMILY_INDEX,device=o["class_logits"].device)])

def calc_metrics(y, p):
    pr, re, f1, sup = precision_recall_fscore_support(y,p,labels=LABELS,zero_division=0)
    cm = confusion_matrix(y,p,labels=LABELS)
    per = {lab:{"precision":float(pr[i]),"recall":float(re[i]),"f1":float(f1[i]),"support":int(sup[i])} for i,lab in enumerate(LABELS)}
    by, bp = np.asarray([int(v in UNSAFE) for v in y]), np.asarray([int(v in UNSAFE) for v in p])
    up, ur, uf, _ = precision_recall_fscore_support(by,bp,average="binary",zero_division=0)
    return {"sample_count":len(y),"accuracy":float(accuracy_score(y,p)),
      "balanced_accuracy":float(balanced_accuracy_score(y,p)),
      "macro_precision":float(pr.mean()),"macro_recall":float(re.mean()),"macro_f1":float(f1.mean()),
      "unsafe_binary_argmax":{"precision":float(up),"recall":float(ur),"f1":float(uf),"support":int(by.sum())},
      "per_class":per,"confusion_matrix":cm.tolist()}

@torch.inference_mode()
def predict(model, loader, device):
    model.eval(); chunks=[]
    for clips, labels, paths in loader:
        clips=clips.to(device,non_blocking=True)
        if device.type=="cuda": torch.cuda.synchronize(device)
        start=time.perf_counter(); o=model(clips)
        if device.type=="cuda": torch.cuda.synchronize(device)
        ms=(time.perf_counter()-start)*1000/max(len(paths),1)
        chunks.append({"labels":labels.numpy(),"paths":list(paths),
          "class":o["class_logits"].cpu().numpy(),"safety":o["safety_logits"].cpu().numpy(),
          "family":o["family_logits"].cpu().numpy(),"ms":ms})
    return chunks

def flatten(chunks, sw, fw):
    ys, ps, records=[],[],[]
    for c in chunks:
        device="cpu"
        score=(torch.as_tensor(c["class"])
            + sw*torch.log_softmax(torch.as_tensor(c["safety"]),1)[:,torch.as_tensor(UNSAFE_INDEX)]
            + fw*torch.log_softmax(torch.as_tensor(c["family"]),1)[:,torch.as_tensor(FAMILY_INDEX)])
        probs=torch.softmax(score,1).numpy(); safety=torch.softmax(torch.as_tensor(c["safety"]),1)[:,1].numpy()
        pred=probs.argmax(1)
        for i, lab in enumerate(c["labels"]):
            truth=LABELS[int(lab)]; guess=LABELS[int(pred[i])]
            ys.append(truth); ps.append(guess)
            records.append({"source_path":c["paths"][i],"label_true":truth,"label_pred":guess,
                "correct":truth==guess,"confidence":float(probs[i].max()),
                "unsafe_probability":float(safety[i]),"inference_ms_per_clip":float(c["ms"])})
    return ys,ps,records

def choose_fusion(chunks):
    options=[]
    for sw in (0,.25,.5,.75,1.0):
      for fw in (0,.25,.5,.75,1.0):
        y,p,_=flatten(chunks,sw,fw); m=calc_metrics(y,p)
        objective=.60*m["accuracy"]+.40*m["macro_f1"]
        options.append((objective,m["accuracy"],m["macro_f1"],sw,fw))
    b=max(options)
    return {"safety_weight":b[3],"family_weight":b[4],
            "validation_accuracy":b[1],"validation_macro_f1":b[2],"validation_score":b[0]}

def choose_threshold(chunks, target=.95):
    ys,probs=[],[]
    for c in chunks:
        p=torch.softmax(torch.as_tensor(c["safety"]),1)[:,1].numpy()
        probs.extend(p.tolist()); ys.extend([int(int(v)<4) for v in c["labels"]])
    y=np.asarray(ys,dtype=bool); p=np.asarray(probs,dtype=float); candidates=np.unique(np.r_[0,p,1])
    good=[]
    for t in candidates:
        pred=p>=t; tp=int((y&pred).sum()); fp=int((~y&pred).sum())
        rec=tp/max(int(y.sum()),1); prec=tp/max(tp+fp,1)
        if rec>=target: good.append((prec,float(t),rec,tp,fp))
    if not good: return {"threshold":0.0,"validation_recall":1.0,"validation_precision":float(y.mean()),"note":"All samples flagged"}
    b=max(good,key=lambda x:(x[0],x[1]))
    return {"threshold":b[1],"validation_recall":b[2],"validation_precision":b[0],"validation_tp":b[3],"validation_fp":b[4]}

def save_cm(matrix,path):
    fig,ax=plt.subplots(figsize=(12,10)); im=ax.imshow(np.asarray(matrix)); fig.colorbar(im,ax=ax)
    ax.set_xticks(range(8),LABELS,rotation=42,ha="right"); ax.set_yticks(range(8),LABELS)
    ax.set_xlabel("Predicted"); ax.set_ylabel("Ground truth"); ax.set_title("R3D-18 — official 8-class held-out test")
    lim=max(max(r) for r in matrix)/2
    for i,row in enumerate(matrix):
      for j,v in enumerate(row): ax.text(j,i,str(v),ha="center",va="center",color="white" if v>lim else "black",fontsize=8)
    fig.tight_layout(); fig.savefig(path,dpi=160); plt.close(fig)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--epochs",type=int,default=20); ap.add_argument("--batch-size",type=int,default=4)
    ap.add_argument("--frames",type=int,default=16); ap.add_argument("--width",type=int,default=112)
    ap.add_argument("--height",type=int,default=112); ap.add_argument("--seed",type=int,default=42)
    ap.add_argument("--workers",type=int,default=4); ap.add_argument("--patience",type=int,default=6)
    a=ap.parse_args()
    seed_all(a.seed); torch.set_num_threads(4)
    root=Path("data/real-cctv"); out=Path("artifacts/safeops-temporal"); cache=root/"r3d-cache"
    root.mkdir(parents=True,exist_ok=True)
    out.mkdir(parents=True,exist_ok=True)
    rows,card=source.inventory(root); source.download(rows,root)
    df=pd.DataFrame(rows); trainall=df[df.split=="train"].reset_index(drop=True); test=df[df.split=="test"].reset_index(drop=True)
    if len(df)!=691 or len(trainall)!=566 or len(test)!=125: raise SystemExit("Full original 566/125 split required.")
    train,val=train_test_split(trainall,test_size=.15,random_state=a.seed,stratify=trainall.label)
    train=train.reset_index(drop=True); val=val.reset_index(drop=True)
    train_ds=VideoClips(train,cache,a.frames,a.width,a.height,True)
    val_ds=VideoClips(val,cache,a.frames,a.width,a.height,False)
    test_ds=VideoClips(test,cache,a.frames,a.width,a.height,False)
    counts=train.label.value_counts().to_dict()
    w=[1.0/np.sqrt(float(counts[x])) for x in train.label]
    sampler=WeightedRandomSampler(torch.as_tensor(w,dtype=torch.double),len(w),replacement=True,
        generator=torch.Generator().manual_seed(a.seed))
    cuda=torch.cuda.is_available(); device=torch.device("cuda" if cuda else "cpu")
    opts={"num_workers":a.workers,"pin_memory":cuda,"persistent_workers":a.workers>0}
    tl=DataLoader(train_ds,batch_size=a.batch_size,sampler=sampler,**opts)
    vl=DataLoader(val_ds,batch_size=a.batch_size,shuffle=False,**opts)
    el=DataLoader(test_ds,batch_size=a.batch_size,shuffle=False,**opts)
    model=SafeOpsR3D().to(device)
    optimizer=torch.optim.AdamW([
        {"params":model.backbone.parameters(),"lr":1e-5},
        {"params":list(model.class_head.parameters())+list(model.safety_head.parameters())+list(model.family_head.parameters()),"lr":3e-4}
    ],weight_decay=1e-4)
    scheduler=torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer,mode="max",factor=.5,patience=2,min_lr=1e-6)
    scaler=torch.amp.GradScaler("cuda",enabled=cuda)
    ce=nn.CrossEntropyLoss(label_smoothing=.03); ce_aux=nn.CrossEntropyLoss()
    best=-1; best_epoch=0; stale=0; hist=[]; ckpt=out/"best_model.pt"
    print("SAFEOPS_TEMPORAL "+json.dumps({"phase":"start","device":str(device),"gpu":torch.cuda.get_device_name(0) if cuda else None,
      "train":len(train),"validation":len(val),"test":len(test),"architecture":SafeOpsR3D.architecture}),flush=True)
    for ep in range(1,a.epochs+1):
        model.train(); total=seen=0
        for bi,(clip,labels,_) in enumerate(tl,1):
            clip=clip.to(device,non_blocking=True); labels=labels.to(device,non_blocking=True)
            safety=(labels<4).long(); family=torch.where(labels<4,labels,labels-4)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type,enabled=cuda):
                o=model(clip); loss=ce(o["class_logits"],labels)+.40*ce_aux(o["safety_logits"],safety)+.30*ce_aux(o["family_logits"],family)
            scaler.scale(loss).backward(); scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(),2.0); scaler.step(optimizer); scaler.update()
            total+=float(loss.item())*len(labels); seen+=len(labels)
            if bi%20==0 or bi==len(tl):
                print("SAFEOPS_TEMPORAL "+json.dumps({"phase":"train_batch","epoch":ep,"epochs":a.epochs,"batch":bi,"batches":len(tl),"loss":round(float(loss.item()),5)}),flush=True)
        vc=predict(model,vl,device); fusion=choose_fusion(vc)
        vy,vp,_=flatten(vc,fusion["safety_weight"],fusion["family_weight"]); vm=calc_metrics(vy,vp)
        score=.60*vm["accuracy"]+.40*vm["macro_f1"]; scheduler.step(score)
        rec={"epoch":ep,"train_loss":total/max(seen,1),"validation_accuracy":vm["accuracy"],
             "validation_macro_f1":vm["macro_f1"],"selection_score":score,**fusion}
        hist.append(rec); print("SAFEOPS_TEMPORAL "+json.dumps({"phase":"validation",**rec}),flush=True)
        if score>best:
            best=score; best_epoch=ep; stale=0
            torch.save({"state_dict":model.state_dict(),"architecture":SafeOpsR3D.architecture,
              "labels":LABELS,"frames":a.frames,"width":a.width,"height":a.height,"best_epoch":ep,
              "fusion":fusion,"seed":a.seed},ckpt)
        else:
            stale+=1
            if stale>=a.patience:
                print("SAFEOPS_TEMPORAL "+json.dumps({"phase":"early_stop","epoch":ep}),flush=True); break
    if best_epoch==0: raise RuntimeError("Training failed to save a candidate checkpoint.")
    saved=torch.load(ckpt,map_location=device,weights_only=False); model.load_state_dict(saved["state_dict"])
    vc=predict(model,vl,device); fusion=choose_fusion(vc); threshold=choose_threshold(vc,.95)
    tc=predict(model,el,device); y,p,records=flatten(tc,fusion["safety_weight"],fusion["family_weight"])
    m=calc_metrics(y,p); correct=sum(a==b for a,b in zip(y,p))
    j=0
    for c in tc:
      sp=torch.softmax(torch.as_tensor(c["safety"]),1)[:,1].numpy()
      for prob in sp:
        records[j]["safety_decision"]="unsafe" if prob>=threshold["threshold"] else "safe"
        records[j]["unsafe_probability"]=float(prob); j+=1
    config={"run_id":str(uuid.uuid4()),"architecture":SafeOpsR3D.architecture,
      "pretrained_weights":"R3D_18_Weights.DEFAULT (Kinetics-400)","dataset_revision":card["revision"],
      "dataset_doi":card["doi"],"manifest_sha256":card["manifest_sha256"],"seed":a.seed,
      "device":str(device),"gpu":torch.cuda.get_device_name(0) if cuda else None,
      "epochs_requested":a.epochs,"best_epoch":best_epoch,"batch_size":a.batch_size,
      "frames_per_clip":a.frames,"input":[a.width,a.height],"train":len(train),"validation":len(val),"test":len(test),
      "validation_fusion":fusion,"unsafe_threshold_selected_on_validation":threshold,
      "completed_utc":time.strftime("%Y-%m-%dT%H:%M:%SZ",time.gmtime()),
      "warning":"Research candidate; all 125 official held-out clips evaluated. Cross-site production validity not established."}
    m["correct_clips"]=correct; m["incorrect_clips"]=len(y)-correct; m["run"]=config
    (out/"metrics.json").write_text(json.dumps(m,indent=2))
    (out/"training_history.json").write_text(json.dumps(hist,indent=2))
    pd.DataFrame(records).to_csv(out/"predictions.csv",index=False); save_cm(m["confusion_matrix"],out/"confusion_matrix.png")
    per="\n".join(f"| {k} | {v['precision']:.4f} | {v['recall']:.4f} | {v['f1']:.4f} | {v['support']} |" for k,v in m["per_class"].items())
    report=("# SafeOps R3D-18 temporal benchmark\n\n"
      f"- Eight-class accuracy: **{m['accuracy']*100:.2f}%** ({correct}/125)\n"
      f"- Balanced accuracy: {m['balanced_accuracy']*100:.2f}%\n"
      f"- Macro F1: {m['macro_f1']*100:.2f}%\n"
      f"- Unsafe binary recall (8-class argmax): {m['unsafe_binary_argmax']['recall']*100:.2f}%\n\n"
      "| Class | Precision | Recall | F1 | Support |\n|---|---:|---:|---:|---:|\n"+per+
      "\n\n## Run configuration\n\n"+json.dumps(config,indent=2)+"\n")
    (out/"benchmark-report.md").write_text(report)
    print("SAFEOPS_TEMPORAL_FINAL "+json.dumps({"accuracy_percent":round(m["accuracy"]*100,2),
      "correct":correct,"test_clips":len(y),"balanced_accuracy_percent":round(m["balanced_accuracy"]*100,2),
      "macro_f1_percent":round(m["macro_f1"]*100,2),"unsafe_recall":m["unsafe_binary_argmax"]["recall"],
      "class_recall":{k:v["recall"] for k,v in m["per_class"].items()},"artifact_dir":str(out)}),flush=True)

if __name__=="__main__": main()
