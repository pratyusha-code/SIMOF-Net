#!/usr/bin/env python3
"""Matched seven-class unconditioned/conditioned token-SIMOF on egoEMOTION."""
from __future__ import annotations

import argparse, csv, json, random
from copy import deepcopy
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import GroupKFold, GroupShuffleSplit
from torch.utils.data import DataLoader, TensorDataset

CONFIGS = {
    "wearable": ["ecg", "eda", "rr"],
    "egocentric": ["pupils", "intensity", "gaze", "lbptop", "ppg_nose", "imu_right"],
    "all": ["ecg", "eda", "rr", "pupils", "intensity", "gaze", "lbptop", "ppg_nose", "imu_right"],
}
SHARED = [0, 1, 3, 4, 5, 6, 8]
LABEL_MAP = {value: index for index, value in enumerate(SHARED)}

class ReverseGradient(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight): ctx.weight = weight; return x.view_as(x)
    @staticmethod
    def backward(ctx, gradient): return -ctx.weight * gradient, None

def supcon(features, labels, temperature=0.1):
    features = F.normalize(features.float(), dim=1)
    logits = features @ features.T / temperature
    eye = torch.eye(len(labels), dtype=torch.bool, device=labels.device)
    positive = labels[:, None].eq(labels[None, :]) & ~eye
    logits = logits.masked_fill(eye, -1e4)
    log_prob = logits - torch.logsumexp(logits, dim=1, keepdim=True)
    valid = positive.sum(1) > 0
    return (-(log_prob * positive).sum(1)[valid] / positive.sum(1)[valid]).mean() if valid.any() else logits.sum() * 0

class ConditionedTokenSIMOF(nn.Module):
    def __init__(self, dimensions, n_subjects, conditioned, dim=32):
        super().__init__(); self.names = list(dimensions); self.conditioned = conditioned
        self.encoders = nn.ModuleDict({name: nn.Sequential(nn.LayerNorm(width), nn.Linear(width, dim), nn.GELU(), nn.Linear(dim, dim)) for name, width in dimensions.items()})
        token_count = len(self.names) * (3 if conditioned else 1)
        self.cls = nn.Parameter(torch.zeros(1, 1, dim))
        self.positions = nn.Parameter(torch.randn(1, token_count + 1, dim) * .02)
        layer = nn.TransformerEncoderLayer(dim, 4, dim * 2, .25, batch_first=True, activation="gelu", norm_first=True)
        self.transformer = nn.TransformerEncoder(layer, 1)
        self.emotion = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, 7))
        self.reconstruct = nn.ModuleList([nn.Linear(dim, dim) for _ in range(token_count)])
        self.subject = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, n_subjects))
    def forward(self, target, reference, mask_probability, grl):
        tokens = []
        for name in self.names:
            target_token = self.encoders[name](target[name]); tokens.append(target_token)
            if self.conditioned:
                reference_token = self.encoders[name](reference[name])
                tokens.extend([reference_token, target_token - reference_token])
        originals = torch.stack(tokens, 1)
        mask = torch.rand(originals.shape[:2], device=originals.device) < mask_probability
        visible = originals.masked_fill(mask.unsqueeze(-1), 0)
        sequence = torch.cat([self.cls.expand(len(visible), -1, -1), visible], 1) + self.positions
        encoded = self.transformer(sequence); representation = encoded[:, 0]
        reconstructed = torch.stack([head(encoded[:, i + 1]) for i, head in enumerate(self.reconstruct)], 1)
        return self.emotion(representation), representation, reconstructed, originals, mask, self.subject(ReverseGradient.apply(representation, grl))

def seed_all(seed): random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)

def load(cache_root, configuration, session):
    data = np.load(cache_root / configuration / f"session_{session}" / "aligned_samples.npz")
    keep = np.isin(data["y"], SHARED)
    arrays = {name: data[f"X__{name}"][keep].astype(np.float32) for name in CONFIGS[configuration]}
    labels = np.array([LABEL_MAP[int(x)] for x in data["y"][keep]], dtype=np.int64)
    return arrays, labels, data["subjects"][keep].astype(str)

def prepare(a, a_subjects, b, b_subjects, train):
    targets, references, stats = {}, {}, {}
    for name in b:
        mean = b[name][train].mean(0); std = b[name][train].std(0); std[std < 1e-6] = 1
        target = ((b[name] - mean) / std).astype(np.float32)
        ref_data = ((a[name] - mean) / std).astype(np.float32)
        prototypes = {subject: ref_data[a_subjects == subject].mean(0) for subject in np.unique(a_subjects)}
        targets[name] = target; references[name] = np.stack([prototypes[s] for s in b_subjects]).astype(np.float32)
        stats[name] = {"mean": mean.tolist(), "std": std.tolist()}
    return targets, references, stats

def make_loader(target, reference, labels, subject_ids, indices, batch, shuffle):
    values = [torch.from_numpy(target[name][indices]) for name in target]
    values += [torch.from_numpy(reference[name][indices]) for name in target]
    values += [torch.from_numpy(labels[indices]), torch.from_numpy(subject_ids[indices])]
    return DataLoader(TensorDataset(*values), batch_size=batch, shuffle=shuffle)

@torch.no_grad()
def evaluate(model, loader, names, device):
    model.eval(); truth, prediction, rows = [], [], []
    n = len(names)
    for batch in loader:
        target = {name: batch[i].to(device) for i, name in enumerate(names)}
        reference = {name: batch[n+i].to(device) for i, name in enumerate(names)}
        labels, subjects = batch[-2].to(device), batch[-1]
        logits, *_ = model(target, reference, 0, 0); predicted = logits.argmax(1)
        truth += labels.cpu().tolist(); prediction += predicted.cpu().tolist()
        rows += [{"subject_index": int(s), "target": int(y), "prediction": int(p)} for s,y,p in zip(subjects, labels.cpu(), predicted.cpu())]
    return {"accuracy": accuracy_score(truth, prediction), "macro_f1": f1_score(truth, prediction, labels=list(range(7)), average="macro", zero_division=0)}, rows

def train_one(a, a_subjects, b, labels, b_subjects, subject_ids, train, test, variant, seed, fold, args, device, output):
    target, reference, stats = prepare(a, a_subjects, b, b_subjects, train)
    inner = GroupShuffleSplit(1, test_size=.2, random_state=seed + fold)
    fit_local, val_local = next(inner.split(train, labels[train], b_subjects[train])); fit, val = train[fit_local], train[val_local]
    names = list(target); loaders = [make_loader(target, reference, labels, subject_ids, idx, args.batch_size, shuffle) for idx, shuffle in [(fit,True),(val,False),(test,False)]]
    train_subjects = np.unique(subject_ids[fit]); mapping = torch.full((len(np.unique(subject_ids)),), -1, dtype=torch.long, device=device)
    for local, global_id in enumerate(train_subjects): mapping[int(global_id)] = local
    seed_all(seed * 100 + fold + (10000 if variant == "conditioned" else 0))
    model = ConditionedTokenSIMOF({name: target[name].shape[1] for name in names}, len(train_subjects), variant == "conditioned").to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=2e-3)
    scaler = torch.cuda.amp.GradScaler(enabled=torch.cuda.is_available()); best, best_epoch, best_f1, stale, history = None, 0, -1., 0, []
    n = len(names)
    for epoch in range(1, args.epochs + 1):
        model.train(); losses=[]; auxiliary = epoch > args.warmup
        for batch in loaders[0]:
            x={name:batch[i].to(device) for i,name in enumerate(names)}; p={name:batch[n+i].to(device) for i,name in enumerate(names)}
            y=batch[-2].to(device); sid=batch[-1].to(device); optimizer.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast(enabled=torch.cuda.is_available()):
                logits,h,recon,original,mask,subject_logits=model(x,p,.2 if auxiliary else 0,.05 if auxiliary else 0)
                loss=F.cross_entropy(logits,y,label_smoothing=.05)
                if auxiliary:
                    reconstruction=(recon-original.detach()).pow(2).mean(2); mask_loss=reconstruction[mask].mean() if mask.any() else reconstruction.mean()*0
                    loss=loss+.1*mask_loss+.03*F.cross_entropy(subject_logits,mapping[sid])+.05*supcon(h,y)
            scaler.scale(loss).backward(); scaler.unscale_(optimizer); torch.nn.utils.clip_grad_norm_(model.parameters(),5); scaler.step(optimizer); scaler.update(); losses.append(float(loss.detach().cpu()))
        metric,_=evaluate(model,loaders[1],names,device); history.append({"epoch":epoch,"loss":float(np.mean(losses)),**metric})
        if metric["macro_f1"] > best_f1 + 1e-6: best_f1=metric["macro_f1"]; best_epoch=epoch; best=deepcopy({k:v.cpu() for k,v in model.state_dict().items()}); stale=0
        else:
            stale+=1
            if stale>=args.patience: break
    model.load_state_dict(best); model.to(device); validation,_=evaluate(model,loaders[1],names,device); test_metric,rows=evaluate(model,loaders[2],names,device)
    output.mkdir(parents=True,exist_ok=True); torch.save({"state":best,"stats":stats},output/"best_model.pt")
    with (output/"history.csv").open("w",newline="") as f: w=csv.DictWriter(f,fieldnames=history[0]);w.writeheader();w.writerows(history)
    with (output/"test_predictions.csv").open("w",newline="") as f: w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    summary={"model":"token SIMOF-Net","variant":variant,"configuration":args.configuration,"classes":7,"seed":seed,"fold":fold,"best_epoch":best_epoch,"validation":validation,"test":test_metric,"test_subjects":np.unique(b_subjects[test]).tolist()}
    (output/"summary.json").write_text(json.dumps(summary,indent=2)+"\n"); print(json.dumps(summary),flush=True)

def aggregate(root, variants, seeds):
    final=[]
    for variant in variants:
        seed_rows=[]
        for seed in seeds:
            rows=[json.loads(p.read_text()) for p in sorted((root/variant/f"seed_{seed}").glob("fold_*/summary.json"))]
            if len(rows)==5: seed_rows.append({"seed":seed,"accuracy":float(np.mean([x["test"]["accuracy"] for x in rows])),"macro_f1":float(np.mean([x["test"]["macro_f1"] for x in rows]))})
        if len(seed_rows)==len(seeds): final.append({"variant":variant,"accuracy_mean":float(np.mean([x["accuracy"] for x in seed_rows])),"accuracy_std":float(np.std([x["accuracy"] for x in seed_rows],ddof=1)),"macro_f1_mean":float(np.mean([x["macro_f1"] for x in seed_rows])),"macro_f1_std":float(np.std([x["macro_f1"] for x in seed_rows],ddof=1)),"per_seed":seed_rows})
    (root/"aggregate.json").write_text(json.dumps(final,indent=2)+"\n"); print(json.dumps(final,indent=2))

def main():
    p=argparse.ArgumentParser();p.add_argument("--cache-root",type=Path,default=Path("table4_aligned_cache"));p.add_argument("--output-root",type=Path,required=True);p.add_argument("--configuration",choices=CONFIGS,default="all");p.add_argument("--variants",nargs="+",default=["unconditioned","conditioned"]);p.add_argument("--seeds",nargs="+",type=int,default=[7,21,42,84,123]);p.add_argument("--epochs",type=int,default=100);p.add_argument("--patience",type=int,default=15);p.add_argument("--warmup",type=int,default=5);p.add_argument("--batch-size",type=int,default=32);p.add_argument("--gpu",type=int,default=0);args=p.parse_args()
    a,_,a_subjects=load(args.cache_root,args.configuration,"A");b,y,b_subjects=load(args.cache_root,args.configuration,"B");subjects=sorted(np.unique(b_subjects));subject_ids=np.array([subjects.index(s) for s in b_subjects]);outer=GroupKFold(5);device=torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu");root=args.output_root/args.configuration
    dummy=np.arange(len(subjects))
    for variant in args.variants:
        for seed in args.seeds:
            for fold,(train_pos,test_pos) in enumerate(outer.split(dummy,groups=subjects)):
                destination=root/variant/f"seed_{seed}"/f"fold_{fold}"
                if (destination/"summary.json").exists():continue
                train=np.flatnonzero(np.isin(b_subjects,np.array(subjects)[train_pos]));test=np.flatnonzero(np.isin(b_subjects,np.array(subjects)[test_pos]))
                train_one(a,a_subjects,b,y,b_subjects,subject_ids,train,test,variant,seed,fold,args,device,destination)
    aggregate(root,args.variants,args.seeds)
if __name__=="__main__":main()
