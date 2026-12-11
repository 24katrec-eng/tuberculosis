from __future__ import annotations

import argparse, json, random
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader
from sklearn.model_selection import GroupShuffleSplit, train_test_split
from tqdm import tqdm

from .data import read_manifest, CoughDataset
from .models import build_model
from .metrics import save_metrics


def split_frame(df, seed, official=False):
    if official:
        if "split" not in df: raise ValueError("--official-splits needs a split column.")
        vals = df["split"].astype(str).str.lower()
        if not {"train", "val"}.issubset(set(vals)):
            raise ValueError("Official split column must include train and val; test is optional when officially supplied.")
        test = df[vals == "test"]
        return df[vals == "train"], df[vals == "val"], (test if len(test) else None)
    if "subject_id" in df and df.subject_id.notna().all():
        groups = df.subject_id.astype(str)
        a, b = next(GroupShuffleSplit(n_splits=1, test_size=0.30, random_state=seed).split(df, groups=groups))
        rest, test = df.iloc[a], df.iloc[b]
        c, d = next(GroupShuffleSplit(n_splits=1, test_size=0.50, random_state=seed).split(rest, groups=rest.subject_id.astype(str)))
        return rest.iloc[c], rest.iloc[d], test
    train, rest = train_test_split(df, test_size=0.30, random_state=seed, stratify=df.label)
    val, test = train_test_split(rest, test_size=0.50, random_state=seed, stratify=rest.label)
    return train, val, test


def main():
    p=argparse.ArgumentParser(description="Train a cough-audio classification experiment from a labeled manifest.")
    p.add_argument("--manifest", required=True); p.add_argument("--model", default="capsnet", choices=["cnn","vgg16","resnet50","capsnet"])
    p.add_argument("--epochs", type=int, default=40); p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--lr", type=float, default=3e-4); p.add_argument("--patience", type=int, default=8)
    p.add_argument("--num-workers", type=int, default=0); p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", default="models/checkpoints"); p.add_argument("--official-splits", action="store_true")
    p.add_argument("--resume", default=None, help="Checkpoint file created by this project")
    p.add_argument("--overwrite", action="store_true", help="Allow replacing existing checkpoint/final outputs")
    p.add_argument("--positive-label", default=None, help="Actual positive class label for sensitivity/specificity/ROC-AUC")
    p.add_argument("--sample-rate", type=int, default=16000); p.add_argument("--duration", type=float, default=4.0)
    args=p.parse_args()
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(args.seed)
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}" + (f" | GPU: {torch.cuda.get_device_name(0)} | VRAM: {torch.cuda.get_device_properties(0).total_memory/1024**3:.1f} GiB" if device.type=="cuda" else ""))
    df=read_manifest(args.manifest)
    labels=sorted(df.label.unique().tolist()); label_map={label:i for i,label in enumerate(labels)}
    if len(labels)<2: raise ValueError("Need at least two real classes in the manifest.")
    train, val, test=split_frame(df,args.seed,args.official_splits)
    if args.official_splits:
        if "split" not in df or not {"train", "val"}.issubset(set(df["split"].dropna().astype(str).str.lower())):
            raise ValueError("--official-splits needs a split column containing train and val; test is optional.")
    print(f"Rows: train={len(train)}, val={len(val)}, test={len(test)}; labels={label_map}")
    cfg=dict(sample_rate=args.sample_rate,duration_seconds=args.duration,n_fft=1024,hop_length=256,n_mels=128)
    def loader(frame, shuffle):
        ds=CoughDataset(frame, label_map, cfg)
        return DataLoader(ds,batch_size=args.batch_size,shuffle=shuffle,num_workers=args.num_workers,pin_memory=device.type=="cuda")
    loaders={k:loader(v,k=="train") for k,v in [("train",train),("val",val)]}
    if test is not None: loaders["test"]=loader(test,False)
    model=build_model(args.model,len(labels)).to(device)
    optimizer=torch.optim.Adam(model.parameters(),lr=args.lr,weight_decay=1e-4)
    scheduler=torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer,mode="min",patience=2,factor=0.5)
    criterion=nn.CrossEntropyLoss(); out=Path(args.out); out.mkdir(parents=True,exist_ok=True)
    final_dir=Path("models/final")
    if not args.resume and not args.overwrite and ((out/"best_model.pth").exists() or (final_dir/"model_weights.pth").exists()):
        raise FileExistsError("Existing model output found. Use a new --out path, --resume, or explicitly pass --overwrite.")
    best=float("inf"); stale=0; history=[]; start_epoch=1
    if args.resume:
        saved=torch.load(args.resume,map_location=device,weights_only=False)
        if saved.get("architecture") != args.model or saved.get("label_mapping") != label_map or saved.get("audio_config") != cfg:
            raise ValueError("Resume checkpoint architecture, labels, or audio configuration do not match this run.")
        model.load_state_dict(saved["model_state_dict"]); optimizer.load_state_dict(saved["optimizer_state_dict"])
        best=float(saved.get("best_val_loss",float("inf"))); start_epoch=int(saved.get("epoch",0))+1
        hist_path=out/"training_history.json"
        if hist_path.exists(): history=json.loads(hist_path.read_text(encoding="utf-8"))
        print(f"Resuming at epoch {start_epoch}; prior best val loss={best:.4f}")
    for epoch in range(start_epoch,args.epochs+1):
        row={"epoch":epoch}
        for phase in ("train","val"):
            model.train(phase=="train"); running=0.0; count=0; correct=0
            for x,y in tqdm(loaders[phase],desc=f"{phase} {epoch}/{args.epochs}",leave=False):
                x,y=x.to(device,non_blocking=True),y.to(device,non_blocking=True)
                optimizer.zero_grad(set_to_none=True)
                try:
                    with torch.set_grad_enabled(phase=="train"):
                        logits=model(x); loss=criterion(logits,y)
                        correct += int((logits.argmax(1)==y).sum().item())
                        if phase=="train": loss.backward(); optimizer.step()
                except torch.cuda.OutOfMemoryError:
                    if device.type == "cuda": torch.cuda.empty_cache()
                    raise RuntimeError("CUDA ran out of memory. Stop this run and retry with a smaller --batch-size.")
                running += float(loss.item())*len(y); count += len(y)
            row[phase+"_loss"]=running/max(count,1)
            row[phase+"_accuracy"]=correct/max(count,1)
        scheduler.step(row["val_loss"]); history.append(row)
        print(f"epoch {epoch}: train_loss={row['train_loss']:.4f} val_loss={row['val_loss']:.4f}")
        state={"model_state_dict":model.state_dict(),"optimizer_state_dict":optimizer.state_dict(),"epoch":epoch,
               "best_val_loss":min(best,row["val_loss"]),"architecture":args.model,"num_classes":len(labels),
               "label_mapping":label_map,"audio_config":cfg,"input_shape":[1,128,256]}
        torch.save(state,out/"last_checkpoint.pth")
        if row["val_loss"] < best:
            best=row["val_loss"]; stale=0; state["best_val_loss"]=best; torch.save(state,out/"best_model.pth")
        else: stale+=1
        if device.type=="cuda": print(f"  GPU allocated: {torch.cuda.memory_allocated()/1024**3:.2f} GiB")
        if stale>=args.patience: print("Early stopping."); break
    (out/"training_history.json").write_text(json.dumps(history,indent=2),encoding="utf-8")
    Path("outputs/reports").mkdir(parents=True,exist_ok=True)
    import matplotlib.pyplot as plt
    hist=pd.DataFrame(history)
    for metric, title in (("loss","Loss"),("accuracy","Accuracy")):
        plt.figure(); plt.plot(hist.epoch,hist[f"train_{metric}"],label="train"); plt.plot(hist.epoch,hist[f"val_{metric}"],label="validation")
        plt.xlabel("Epoch"); plt.ylabel(title); plt.legend(); plt.tight_layout(); plt.savefig(f"outputs/reports/{metric}_curves.png",dpi=160); plt.close()
    best_state=torch.load(out/"best_model.pth",map_location=device,weights_only=False)
    model.load_state_dict(best_state["model_state_dict"]); model.eval()
    if "test" in loaders:
        truth=[]; pred=[]; probs=[]
        with torch.no_grad():
            for x,y in tqdm(loaders["test"],desc="test"):
                logits=model(x.to(device)); p=logits.softmax(1).cpu().numpy()
                truth.extend(y.numpy()); pred.extend(p.argmax(1)); probs.extend(p)
        result=save_metrics(np.array(truth),np.array(pred),np.array(probs),labels,"outputs/reports","test",args.positive_label)
        print(json.dumps({k:v for k,v in result.items() if k!="classification_report"},indent=2))
    else:
        print("No official test partition supplied; test metrics were not computed.")
    final_dir.mkdir(parents=True,exist_ok=True)
    torch.save(best_state["model_state_dict"],"models/final/model_weights.pth")
    Path("models/final/model_config.json").write_text(json.dumps({"architecture":args.model,"num_classes":len(labels),"label_mapping":label_map,"input_shape":[1,128,256]},indent=2),encoding="utf-8")
    Path("models/final/preprocessing_config.json").write_text(json.dumps(cfg,indent=2),encoding="utf-8")

if __name__=="__main__": main()

