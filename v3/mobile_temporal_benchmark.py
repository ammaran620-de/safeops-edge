"""Efficient temporal MobileNet benchmark on the immutable SafeOps CCTV split."""
from __future__ import annotations
import argparse, json, os, random, time, uuid
from pathlib import Path
import cv2, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np, pandas as pd, torch
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, precision_recall_fscore_support, f1_score
from sklearn.model_selection import train_test_split
from torch import nn
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small
import benchmark_runner as source

LABELS, IDX, UNSAFE = source.LABELS, source.IDX, source.UNSAFE
UNSAFE_INDEX = np.asarray([int(x in UNSAFE) for x in LABELS], dtype=np.int64)
FAMILY_INDEX = np.asarray([i % 4 for i in range(8)], dtype=np.int64)
MEAN = np.asarray([0.485, 0.456, 0.406], np.float32)
STD = np.asarray([0.229, 0.224, 0.225], np.float32)

def seed_all(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def resize_letterbox(frame, size):
    h, w = frame.shape[:2]
    scale = min(size / max(w, 1), size / max(h, 1))
    rw, rh = max(1, round(w * scale)), max(1, round(h * scale))
    image = cv2.resize(frame, (rw, rh), interpolation=cv2.INTER_AREA)
    canvas = np.empty((size, size, 3), np.uint8)
    canvas[:] = (124, 116, 104)
    x, y = (size-rw)//2, (size-rh)//2
    canvas[y:y+rh, x:x+rw] = image
    return canvas

class VideoClips(Dataset):
    def __init__(self, rows, cache, frames=8, size=160, augment=False):
        self.rows = rows.reset_index(drop=True)
        self.cache = Path(cache); self.cache.mkdir(parents=True, exist_ok=True)
        self.frames, self.size, self.augment = frames, size, augment
    def __len__(self): return len(self.rows)
    def _decode(self, row):
        cap = cv2.VideoCapture(str(row["path"]))
        if not cap.isOpened(): raise RuntimeError("Cannot open video: " + str(row["path"]))
        count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if count < 1:
            cap.release(); raise RuntimeError("Video has no frames: " + str(row["path"]))
        positions = np.linspace(0, count-1, self.frames, dtype=np.int64)
        if self.augment and count > self.frames:
            step = max(1, count // (self.frames * 12))
            positions = np.clip(positions + np.random.randint(-step, step+1, self.frames), 0, count-1)
            positions = np.maximum.accumulate(positions)
        out, previous = [], None
        try:
            for pos in positions:
                cap.set(cv2.CAP_PROP_POS_FRAMES, int(pos))
                ok, frame = cap.read()
                if ok and frame is not None: previous = frame.copy()
                elif previous is None: continue
                frame = cv2.cvtColor(previous.copy(), cv2.COLOR_BGR2RGB)
                out.append(resize_letterbox(frame, self.size))
        finally: cap.release()
        if not out: raise RuntimeError("No decodable frames: " + str(row["path"]))
        while len(out) < self.frames: out.append(out[-1].copy())
        return np.stack(out[:self.frames])
    def __getitem__(self, i):
        row = self.rows.iloc[i]
        cache_path = self.cache / (str(row["id"]) + "_" + str(self.frames) + "_" + str(self.size) + ".npy")
        if not cache_path.is_file():
            arr = self._decode(row)
            tmp = cache_path.with_name(cache_path.name + "." + str(os.getpid()) + ".tmp")
            with tmp.open("wb") as f: np.save(f, arr, allow_pickle=False)
            try: tmp.replace(cache_path)
            except FileNotFoundError: pass
        frames = np.load(cache_path, allow_pickle=False).astype(np.float32) / 255.0
        if self.augment:
            if np.random.random() < .5: frames = np.flip(frames, axis=2).copy()
            brightness = float(np.random.uniform(.90, 1.10))
            contrast = float(np.random.uniform(.92, 1.08))
            center = frames.mean(axis=(0,1,2), keepdims=True)
            frames = np.clip((frames-center)*contrast+center, 0, 1)
            frames = np.clip(frames*brightness, 0, 1)
        frames = (frames - MEAN.reshape(1,1,1,3)) / STD.reshape(1,1,1,3)
        clip = torch.from_numpy(frames).permute(0,3,1,2).contiguous()
        return clip, torch.tensor(IDX[str(row["label"])], dtype=torch.long), str(row["source_path"])

class TemporalMobileNet(nn.Module):
    architecture = "mobilenet_v3_small_bigru_attention_multitask_v2"
    def __init__(self):
        super().__init__()
        base = mobilenet_v3_small(weights=MobileNet_V3_Small_Weights.DEFAULT)
        self.backbone = base.features
        feature_dim = int(base.classifier[0].in_features)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.temporal = nn.GRU(feature_dim, 160, num_layers=1, batch_first=True, bidirectional=True)
        dim = 320
        self.attention = nn.Sequential(nn.Linear(dim, 128), nn.Tanh(), nn.Linear(128, 1))
        self.fusion = nn.Sequential(nn.Linear(dim*3, 384), nn.ReLU(inplace=True), nn.Dropout(.35))
        self.class_head = nn.Linear(384, 8)
        self.safety_head = nn.Linear(384, 2)
        self.family_head = nn.Linear(384, 4)
    def forward(self, video):
        b, t, c, h, w = video.shape
        x = video.reshape(b*t, c, h, w)
        maps = self.backbone(x)
        features = self.pool(maps).flatten(1).reshape(b, t, -1)
        seq, _ = self.temporal(features)
        attn = torch.softmax(self.attention(seq).squeeze(-1), dim=1)
        pooled = torch.sum(seq * attn.unsqueeze(-1), dim=1)
        fused = self.fusion(torch.cat((pooled, seq.mean(1), seq.max(1).values), dim=1))
        return {"class": self.class_head(fused), "safety": self.safety_head(fused), "family": self.family_head(fused)}

def score_logits(outputs, y, sw, fw):
    cls = torch.as_tensor(outputs["class"])
    safe = torch.log_softmax(torch.as_tensor(outputs["safety"]), 1)[:, torch.as_tensor(UNSAFE_INDEX)]
    fam = torch.log_softmax(torch.as_tensor(outputs["family"]), 1)[:, torch.as_tensor(FAMILY_INDEX)]
    pred = (cls + sw*safe + fw*fam).argmax(1).numpy()
    truth = np.asarray(y, dtype=int)
    return pred, float(accuracy_score(truth, pred)), float(f1_score(truth, pred, labels=list(range(8)), average="macro", zero_division=0))

@torch.inference_mode()
def infer(model, loader, device):
    model.eval(); out={"class":[], "safety":[], "family":[]}; labels=[]; paths=[]
    for clips, y, p in loader:
        clips = clips.to(device, non_blocking=True)
        logits = model(clips)
        for k in out: out[k].extend(logits[k].cpu().numpy())
        labels.extend(y.numpy().tolist()); paths.extend(list(p))
    for k in out: out[k] = np.asarray(out[k], dtype=np.float32)
    return out, labels, paths

def choose_fusion(outputs, y):
    candidates=[]
    for sw in (0,.25,.5,.75,1.0):
        for fw in (0,.25,.5,.75,1.0):
            pred, acc, mf1 = score_logits(outputs, y, sw, fw)
            candidates.append((.60*acc+.40*mf1, acc, mf1, sw, fw))
    best=max(candidates)
    return {"safety_weight":best[3], "family_weight":best[4],
            "validation_accuracy":best[1], "validation_macro_f1":best[2]}

def choose_safety_threshold(safety_logits, labels, target=.95):
    probs = torch.softmax(torch.as_tensor(safety_logits),1)[:,1].numpy()
    truth = np.asarray([int(int(v) < 4) for v in labels], dtype=bool)
    candidates = np.unique(np.r_[0.0, probs, 1.0]); good=[]
    for threshold in candidates:
        pred = probs >= threshold
        tp = int((truth & pred).sum()); fp = int((~truth & pred).sum())
        recall = tp / max(int(truth.sum()), 1)
        precision = tp / max(tp+fp, 1)
        if recall >= target: good.append((precision, float(threshold), recall, tp, fp))
    if not good:
        return {"threshold":0.0, "validation_recall":1.0, "validation_precision":float(truth.mean()), "note":"All clips flagged unsafe"}
    best=max(good, key=lambda x:(x[0],x[1]))
    return {"threshold":best[1], "validation_recall":best[2], "validation_precision":best[0],
            "validation_tp":best[3], "validation_fp":best[4]}

def save_cm(matrix, path):
    fig, ax = plt.subplots(figsize=(12,10)); im=ax.imshow(np.asarray(matrix)); fig.colorbar(im, ax=ax)
    ax.set_xticks(range(8), LABELS, rotation=42, ha="right"); ax.set_yticks(range(8), LABELS)
    ax.set_xlabel("Predicted"); ax.set_ylabel("Ground truth"); ax.set_title("MobileNet temporal — original held-out test")
    limit=max(max(row) for row in matrix)/2
    for i,row in enumerate(matrix):
        for j,v in enumerate(row): ax.text(j,i,str(v),ha="center",va="center",color="white" if v>limit else "black",fontsize=8)
    fig.tight_layout(); fig.savefig(path,dpi=160); plt.close(fig)

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--epochs",type=int,default=24); parser.add_argument("--batch-size",type=int,default=6)
    parser.add_argument("--frames",type=int,default=8); parser.add_argument("--size",type=int,default=160)
    parser.add_argument("--workers",type=int,default=4); parser.add_argument("--patience",type=int,default=7)
    parser.add_argument("--seed",type=int,default=42)
    args=parser.parse_args()
    seed_all(args.seed); torch.set_num_threads(4)
    root=Path("data/real-cctv"); output=Path("artifacts/safeops-mobile-temporal"); cache=root/"mobilenet-frame-cache"
    root.mkdir(parents=True, exist_ok=True); output.mkdir(parents=True, exist_ok=True)
    rows, card=source.inventory(root); source.download(rows, root)
    frame=pd.DataFrame(rows); training=frame[frame.split=="train"].reset_index(drop=True)
    test=frame[frame.split=="test"].reset_index(drop=True)
    if len(frame)!=691 or len(training)!=566 or len(test)!=125: raise RuntimeError("Expected original 566/125 official split")
    train, val=train_test_split(training, test_size=.15, random_state=args.seed, stratify=training.label)
    train=train.reset_index(drop=True); val=val.reset_index(drop=True)
    train_ds=VideoClips(train,cache,args.frames,args.size,True)
    val_ds=VideoClips(val,cache,args.frames,args.size,False)
    test_ds=VideoClips(test,cache,args.frames,args.size,False)
    counts=train.label.value_counts().to_dict()
    weights=[1.0/np.sqrt(float(counts[x])) for x in train.label]
    sampler=WeightedRandomSampler(torch.as_tensor(weights,dtype=torch.double),len(weights),replacement=True,
                                  generator=torch.Generator().manual_seed(args.seed))
    cuda=torch.cuda.is_available(); device=torch.device("cuda" if cuda else "cpu")
    loader_args={"num_workers":args.workers,"pin_memory":cuda,"persistent_workers":args.workers>0}
    train_loader=DataLoader(train_ds,batch_size=args.batch_size,sampler=sampler,**loader_args)
    val_loader=DataLoader(val_ds,batch_size=args.batch_size,shuffle=False,**loader_args)
    test_loader=DataLoader(test_ds,batch_size=args.batch_size,shuffle=False,**loader_args)
    model=TemporalMobileNet().to(device)
    optimizer=torch.optim.AdamW([
        {"params":model.backbone.parameters(),"lr":2e-5},
        {"params":list(model.temporal.parameters())+list(model.attention.parameters())+
                  list(model.fusion.parameters())+list(model.class_head.parameters())+
                  list(model.safety_head.parameters())+list(model.family_head.parameters()),"lr":3e-4}
    ],weight_decay=1e-4)
    scheduler=torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer,mode="max",factor=.5,patience=2,min_lr=1e-6)
    scaler=torch.amp.GradScaler("cuda",enabled=cuda)
    class_loss=nn.CrossEntropyLoss(label_smoothing=.025)
    aux_loss=nn.CrossEntropyLoss()
    best_score=-1; best_epoch=0; stale=0; history=[]; checkpoint=output/"best_model.pt"
    print("SAFEOPS_MOBILE "+json.dumps({"phase":"start","device":str(device),"architecture":TemporalMobileNet.architecture,
          "train":len(train),"validation":len(val),"test":len(test),"frames":args.frames,"size":args.size}),flush=True)
    for epoch in range(1,args.epochs+1):
        model.train(); total=seen=0
        for batch,(clips,labels,_) in enumerate(train_loader,1):
            clips=clips.to(device,non_blocking=True); labels=labels.to(device,non_blocking=True)
            safety=(labels<4).long(); family=labels%4
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type,enabled=cuda):
                pred=model(clips)
                loss=class_loss(pred["class"],labels)+.35*aux_loss(pred["safety"],safety)+.20*aux_loss(pred["family"],family)
            scaler.scale(loss).backward(); scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(),2.0); scaler.step(optimizer); scaler.update()
            total+=float(loss.item())*len(labels); seen+=len(labels)
            if batch%20==0 or batch==len(train_loader):
                print("SAFEOPS_MOBILE "+json.dumps({"phase":"train_batch","epoch":epoch,"epochs":args.epochs,
                      "batch":batch,"batches":len(train_loader),"loss":round(float(loss.item()),5)}),flush=True)
        val_output,val_labels,_=infer(model,val_loader,device)
        fusion=choose_fusion(val_output,val_labels)
        val_pred,val_acc,val_f1=score_logits(val_output,val_labels,fusion["safety_weight"],fusion["family_weight"])
        score=.60*val_acc+.40*val_f1; scheduler.step(score)
        record={"epoch":epoch,"train_loss":total/max(seen,1),"validation_accuracy":val_acc,
                "validation_macro_f1":val_f1,"selection_score":score,**fusion}
        history.append(record); print("SAFEOPS_MOBILE "+json.dumps({"phase":"validation",**record}),flush=True)
        if score>best_score:
            best_score=score; best_epoch=epoch; stale=0
            torch.save({"state_dict":model.state_dict(),"architecture":TemporalMobileNet.architecture,
                "labels":LABELS,"frames":args.frames,"size":args.size,"seed":args.seed,
                "best_epoch":epoch,"fusion":fusion},checkpoint)
        else:
            stale+=1
            if stale>=args.patience:
                print("SAFEOPS_MOBILE "+json.dumps({"phase":"early_stop","epoch":epoch}),flush=True); break
    if best_epoch<1: raise RuntimeError("No best checkpoint was saved")
    saved=torch.load(checkpoint,map_location=device,weights_only=False); model.load_state_dict(saved["state_dict"])
    val_output,val_labels,_=infer(model,val_loader,device)
    fusion=choose_fusion(val_output,val_labels)
    threshold=choose_safety_threshold(val_output["safety"],val_labels,.95)
    test_output,test_labels,test_paths=infer(model,test_loader,device)
    test_pred,accuracy,macro_f1=score_logits(test_output,test_labels,fusion["safety_weight"],fusion["family_weight"])
    precision,recall,f1,support=precision_recall_fscore_support(test_labels,test_pred,labels=list(range(8)),zero_division=0)
    cm=confusion_matrix(test_labels,test_pred,labels=list(range(8)))
    safety_probs=torch.softmax(torch.as_tensor(test_output["safety"]),1)[:,1].numpy()
    class_probs=torch.softmax(torch.as_tensor(test_output["class"]),1).numpy()
    predictions=[]
    for i in range(len(test_labels)):
        predictions.append({"source_path":test_paths[i],"label_true":LABELS[int(test_labels[i])],
            "label_pred":LABELS[int(test_pred[i])],"correct":bool(test_labels[i]==test_pred[i]),
            "confidence":float(class_probs[i].max()),"unsafe_probability":float(safety_probs[i]),
            "safety_decision":"unsafe" if safety_probs[i]>=threshold["threshold"] else "safe"})
    per_class={LABELS[i]:{"precision":float(precision[i]),"recall":float(recall[i]),
               "f1":float(f1[i]),"support":int(support[i])} for i in range(8)}
    correct=int((np.asarray(test_labels)==test_pred).sum())
    metrics={"sample_count":len(test_labels),"correct_clips":correct,"incorrect_clips":len(test_labels)-correct,
        "accuracy":float(accuracy),"balanced_accuracy":float(balanced_accuracy_score(test_labels,test_pred)),
        "macro_f1":float(macro_f1),"per_class":per_class,"confusion_matrix":cm.tolist(),
        "unsafe_binary_argmax":{"precision":float(precision_recall_fscore_support(
            np.asarray(test_labels)<4,np.asarray(test_pred)<4,average="binary",zero_division=0)[0]),
            "recall":float(precision_recall_fscore_support(np.asarray(test_labels)<4,np.asarray(test_pred)<4,
            average="binary",zero_division=0)[1])}}
    run={"run_id":str(uuid.uuid4()),"architecture":TemporalMobileNet.architecture,
        "pretrained":"MobileNet_V3_Small_Weights.DEFAULT","dataset_revision":card["revision"],
        "dataset_doi":card["doi"],"manifest_sha256":card["manifest_sha256"],"seed":args.seed,
        "device":str(device),"epochs_requested":args.epochs,"best_epoch":best_epoch,
        "batch_size":args.batch_size,"frames_per_clip":args.frames,"image_size":args.size,
        "train":len(train),"validation":len(val),"test":len(test),"fusion":fusion,
        "unsafe_threshold_selected_on_validation":threshold,
        "completed_utc":time.strftime("%Y-%m-%dT%H:%M:%SZ",time.gmtime())}
    metrics["run"]=run
    (output/"metrics.json").write_text(json.dumps(metrics,indent=2))
    (output/"training_history.json").write_text(json.dumps(history,indent=2))
    pd.DataFrame(predictions).to_csv(output/"predictions.csv",index=False)
    save_cm(cm,output/"confusion_matrix.png")
    per="\\n".join("| "+k+" | "+str(round(v["precision"],4))+" | "+str(round(v["recall"],4))+" | "+str(round(v["f1"],4))+" | "+str(v["support"])+" |" for k,v in per_class.items())
    report="# SafeOps MobileNet temporal benchmark\\n\\n"
    report+=f"- Eight-class accuracy: **{accuracy*100:.2f}%** ({correct}/125)\\n"
    report+=f"- Balanced accuracy: **{metrics['balanced_accuracy']*100:.2f}%**\\n"
    report+=f"- Macro F1: **{macro_f1*100:.2f}%**\\n\\n"
    report+="| Class | Precision | Recall | F1 | Support |\\n|---|---:|---:|---:|---:|\\n"+per+"\\n"
    report+="\\n## Run configuration\\n\\n"+json.dumps(run,indent=2)+"\\n"
    (output/"benchmark-report.md").write_text(report)
    print("SAFEOPS_MOBILE_FINAL "+json.dumps({"accuracy_percent":round(accuracy*100,2),
        "correct":correct,"test_clips":len(test_labels),"balanced_accuracy_percent":round(metrics["balanced_accuracy"]*100,2),
        "macro_f1_percent":round(macro_f1*100,2),"best_epoch":best_epoch,
        "per_class_recall":{k:v["recall"] for k,v in per_class.items()},"artifact_dir":str(output)}),flush=True)

if __name__=="__main__": main()
