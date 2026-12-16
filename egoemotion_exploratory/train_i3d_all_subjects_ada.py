# import os
# import cv2
# import random
# import warnings
# from pathlib import Path
# from collections import defaultdict

# import numpy as np
# import torch
# import torch.nn as nn
# import torch.nn.functional as F

# from torch.utils.data import Dataset, DataLoader
# from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix
# from tqdm.auto import tqdm

# warnings.filterwarnings("ignore")

# # =========================================================
# # CONFIG
# # =========================================================

# CFG = {
#     # ADA root where all prepared subject folders are stored
#     "data_root": "/path/to/work_dir/Research_Experiments_Codes-EgoEmotion/experiment1_codes/prepared_emotion_only_with_metadata_all_subjects",

#     # inside each subject folder
#     "emotion_subdir": "emotion_only",

#     # video stream
#     "video_stream": "pov.mp4",

#     "clip_len": 64,
#     "frame_size": 224,

#     "batch_size": 4,
#     "num_workers": 4,
#     "epochs": 30,
#     "lr": 1e-4,
#     "weight_decay": 1e-4,

#     "device": "cuda" if torch.cuda.is_available() else "cpu",
#     "seed": 42,

#     # subject split
#     "train_ratio": 0.70,
#     "val_ratio": 0.15,
#     "test_ratio": 0.15,

#     "save_path": "best_i3d_all_subjects_ada.pth",
# }

# # =========================================================
# # SEED
# # =========================================================

# def set_seed(seed=42):
#     random.seed(seed)
#     np.random.seed(seed)
#     torch.manual_seed(seed)
#     torch.cuda.manual_seed_all(seed)

# set_seed(CFG["seed"])

# # =========================================================
# # DISCOVER ALL SUBJECT SAMPLES
# # =========================================================

# def list_all_subject_samples(data_root, emotion_subdir="emotion_only", video_stream="pov.mp4"):
#     rows = []
#     root = Path(data_root)

#     print("Checking ADA root:", root)
#     print("Exists:", root.exists())

#     if not root.exists():
#         raise FileNotFoundError(f"Data root not found: {root}")

#     subject_dirs = sorted([p for p in root.iterdir() if p.is_dir()])

#     print("Found subject folders:", len(subject_dirs))

#     for subject_dir in tqdm(subject_dirs, desc="Scanning subjects"):
#         subject_id = subject_dir.name

#         emotion_root = subject_dir / emotion_subdir

#         if not emotion_root.exists():
#             print(f"[WARN] Missing emotion folder: {emotion_root}")
#             continue

#         task_dirs = sorted([
#             p for p in emotion_root.iterdir()
#             if p.is_dir() and p.name.startswith("video_")
#         ])

#         for task_dir in task_dirs:
#             vid_path = task_dir / video_stream

#             if not vid_path.exists():
#                 print(f"[WARN] Missing {video_stream}: {task_dir}")
#                 continue

#             label_name = task_dir.name.replace("video_", "")

#             rows.append({
#                 "subject": subject_id,
#                 "task": task_dir.name,
#                 "label_name": label_name,
#                 "video_path": str(vid_path),
#             })

#     return rows


# all_samples = list_all_subject_samples(
#     CFG["data_root"],
#     CFG["emotion_subdir"],
#     CFG["video_stream"]
# )

# print("\nTotal samples:", len(all_samples))

# if len(all_samples) == 0:
#     raise ValueError("No samples found. Check ADA folder path and structure.")

# # =========================================================
# # LABEL MAPPING
# # =========================================================

# classes = sorted(list(set([x["label_name"] for x in all_samples])))

# label2id = {c: i for i, c in enumerate(classes)}
# id2label = {i: c for c, i in label2id.items()}

# for s in all_samples:
#     s["label"] = label2id[s["label_name"]]

# print("\nClasses:", classes)
# print("Number of classes:", len(classes))
# print("label2id:", label2id)

# # =========================================================
# # SUBJECT-LEVEL SPLIT
# # =========================================================

# subjects = sorted(list(set([x["subject"] for x in all_samples])))
# random.shuffle(subjects)

# n_total = len(subjects)
# n_train = int(CFG["train_ratio"] * n_total)
# n_val = int(CFG["val_ratio"] * n_total)

# train_subjects = set(subjects[:n_train])
# val_subjects = set(subjects[n_train:n_train + n_val])
# test_subjects = set(subjects[n_train + n_val:])

# train_samples = [x for x in all_samples if x["subject"] in train_subjects]
# val_samples = [x for x in all_samples if x["subject"] in val_subjects]
# test_samples = [x for x in all_samples if x["subject"] in test_subjects]

# print("\nSubject split:")
# print("Train subjects:", sorted(train_subjects))
# print("Val subjects  :", sorted(val_subjects))
# print("Test subjects :", sorted(test_subjects))

# print("\nSample split:")
# print("Train samples:", len(train_samples))
# print("Val samples  :", len(val_samples))
# print("Test samples :", len(test_samples))

# # =========================================================
# # OPTIONAL: CHECK CLASS DISTRIBUTION
# # =========================================================

# def print_distribution(samples, name):
#     counter = defaultdict(int)
#     for s in samples:
#         counter[s["label_name"]] += 1

#     print(f"\n{name} distribution:")
#     for k in sorted(counter.keys()):
#         print(f"{k:15s}: {counter[k]}")

# print_distribution(train_samples, "Train")
# print_distribution(val_samples, "Val")
# print_distribution(test_samples, "Test")



# using POV only 

import os
import cv2
import random
import warnings
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix
from tqdm.auto import tqdm

warnings.filterwarnings("ignore")

# =========================================================
# CONFIG
# =========================================================

CFG = {
    "ada_root": "/path/to/work_dir/Research_Experiments_Codes-EgoEmotion/experiment1_codes/prepared_emotion_only_with_metadata_all_subjects",

    "video_stream": "pov.mp4",

    "clip_len": 64,
    "frame_size": 224,

    "batch_size": 2,
    "num_workers": 4,
    "epochs": 15,
    "lr": 1e-4,
    "weight_decay": 1e-4,

    "device": "cuda" if torch.cuda.is_available() else "cpu",
    "seed": 42,

    "save_dir": "i3d_all_subjects_results",
}

os.makedirs(CFG["save_dir"], exist_ok=True)

LOG_PATH = os.path.join(CFG["save_dir"], "training_accuracies.txt")


# =========================================================
# SEED
# =========================================================

def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


set_seed(CFG["seed"])


# =========================================================
# LOGGING
# =========================================================

def log_text(text):
    print(text)
    with open(LOG_PATH, "a") as f:
        f.write(str(text) + "\n")


with open(LOG_PATH, "w") as f:
    f.write("I3D All Subjects Training Log\n")
    f.write("=" * 60 + "\n\n")


# =========================================================
# DISCOVER ALL SUBJECT SAMPLES
# =========================================================

def list_all_subject_samples(ada_root, video_stream="pov.mp4"):
    rows = []
    root = Path(ada_root)

    log_text(f"\nChecking ADA root: {ada_root}")
    log_text(f"Exists: {root.exists()}")

    if not root.exists():
        return rows

    subject_dirs = sorted([
        p for p in root.iterdir()
        if p.is_dir() and p.name.startswith("subject_")
    ])

    log_text(f"Found subject folders: {len(subject_dirs)}")

    for subj_dir in tqdm(subject_dirs, desc="Scanning subjects"):
        emotion_root = subj_dir / "emotion_only"

        if not emotion_root.exists():
            log_text(f"[WARN] Missing emotion_only: {emotion_root}")
            continue

        task_dirs = sorted([
            p for p in emotion_root.iterdir()
            if p.is_dir() and p.name.startswith("video_")
        ])

        for task_dir in task_dirs:
            vid_path = task_dir / video_stream

            if vid_path.exists():
                label_name = task_dir.name.replace("video_", "")

                rows.append({
                    "subject": subj_dir.name,
                    "task": task_dir.name,
                    "label_name": label_name,
                    "video_path": str(vid_path),
                })
            else:
                log_text(f"[WARN] Missing {video_stream}: {task_dir}")

    return rows


samples = list_all_subject_samples(CFG["ada_root"], CFG["video_stream"])

log_text(f"\nTotal samples: {len(samples)}")

if len(samples) == 0:
    raise ValueError("No video samples found. Check ADA root and video file names.")


# =========================================================
# LABELS
# =========================================================

classes = sorted(list(set([x["label_name"] for x in samples])))
label2id = {c: i for i, c in enumerate(classes)}
id2label = {i: c for c, i in label2id.items()}

for s in samples:
    s["label"] = label2id[s["label_name"]]

log_text(f"\nClasses: {classes}")
log_text(f"Number of classes: {len(classes)}")
log_text(f"label2id: {label2id}")


# =========================================================
# SUBJECT-INDEPENDENT SPLIT
# =========================================================

subjects = sorted(list(set([x["subject"] for x in samples])))

random.seed(CFG["seed"])
random.shuffle(subjects)

n_total = len(subjects)
n_train = int(0.70 * n_total)
n_val = int(0.15 * n_total)

train_subjects = sorted(subjects[:n_train])
val_subjects = sorted(subjects[n_train:n_train + n_val])
test_subjects = sorted(subjects[n_train + n_val:])

train_samples = [s for s in samples if s["subject"] in train_subjects]
val_samples = [s for s in samples if s["subject"] in val_subjects]
test_samples = [s for s in samples if s["subject"] in test_subjects]

log_text("\nSubject split:")
log_text(f"Train subjects: {train_subjects}")
log_text(f"Val subjects  : {val_subjects}")
log_text(f"Test subjects : {test_subjects}")

log_text("\nSample split:")
log_text(f"Train samples: {len(train_samples)}")
log_text(f"Val samples  : {len(val_samples)}")
log_text(f"Test samples : {len(test_samples)}")


def print_distribution(name, data):
    log_text(f"\n{name} distribution:")
    for c in classes:
        count = sum(1 for x in data if x["label_name"] == c)
        log_text(f"{c:15s}: {count}")


print_distribution("Train", train_samples)
print_distribution("Val", val_samples)
print_distribution("Test", test_samples)


# =========================================================
# DATASET
# =========================================================

class EmotionVideoDataset(Dataset):
    def __init__(self, samples, clip_len=64, frame_size=224):
        self.samples = samples
        self.clip_len = clip_len
        self.frame_size = frame_size

    def __len__(self):
        return len(self.samples)

    def _read_video_cv2(self, video_path):
        cap = cv2.VideoCapture(video_path)
        frames = []

        while True:
            ret, frame = cap.read()
            if not ret or frame is None:
                break

            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frame = cv2.resize(frame, (self.frame_size, self.frame_size))
            frames.append(frame)

        cap.release()

        if len(frames) == 0:
            raise ValueError(f"Empty or unreadable video: {video_path}")

        return np.stack(frames, axis=0)

    def _sample_frames(self, video_np):
        T = video_np.shape[0]

        if T >= self.clip_len:
            idx = np.linspace(0, T - 1, num=self.clip_len).astype(int)
        else:
            idx = np.linspace(0, T - 1, num=self.clip_len).astype(int)
            idx = np.clip(idx, 0, T - 1)

        return video_np[idx]

    def __getitem__(self, idx):
        item = self.samples[idx]

        video_np = self._read_video_cv2(item["video_path"])
        clip = self._sample_frames(video_np)

        clip = torch.from_numpy(clip).float() / 255.0
        clip = clip.permute(3, 0, 1, 2)

        mean = torch.tensor([0.5, 0.5, 0.5]).view(3, 1, 1, 1)
        std = torch.tensor([0.5, 0.5, 0.5]).view(3, 1, 1, 1)

        clip = (clip - mean) / std

        return {
            "video": clip,
            "label": torch.tensor(item["label"], dtype=torch.long),
            "subject": item["subject"],
            "task": item["task"],
            "video_path": item["video_path"],
        }


train_ds = EmotionVideoDataset(train_samples, CFG["clip_len"], CFG["frame_size"])
val_ds = EmotionVideoDataset(val_samples, CFG["clip_len"], CFG["frame_size"])
test_ds = EmotionVideoDataset(test_samples, CFG["clip_len"], CFG["frame_size"])

train_loader = DataLoader(
    train_ds,
    batch_size=CFG["batch_size"],
    shuffle=True,
    num_workers=CFG["num_workers"],
    pin_memory=True,
)

val_loader = DataLoader(
    val_ds,
    batch_size=CFG["batch_size"],
    shuffle=False,
    num_workers=CFG["num_workers"],
    pin_memory=True,
)

test_loader = DataLoader(
    test_ds,
    batch_size=CFG["batch_size"],
    shuffle=False,
    num_workers=CFG["num_workers"],
    pin_memory=True,
)


# =========================================================
# I3D MODEL
# =========================================================

class MaxPool3dSamePadding(nn.MaxPool3d):
    def compute_pad(self, dim, s):
        stride = self.stride if isinstance(self.stride, tuple) else (self.stride,) * 3
        kernel = self.kernel_size if isinstance(self.kernel_size, tuple) else (self.kernel_size,) * 3

        if s % stride[dim] == 0:
            return max(kernel[dim] - stride[dim], 0)
        else:
            return max(kernel[dim] - (s % stride[dim]), 0)

    def forward(self, x):
        batch, channel, t, h, w = x.size()

        pad_t = self.compute_pad(0, t)
        pad_h = self.compute_pad(1, h)
        pad_w = self.compute_pad(2, w)

        pad_t_f = pad_t // 2
        pad_t_b = pad_t - pad_t_f
        pad_h_f = pad_h // 2
        pad_h_b = pad_h - pad_h_f
        pad_w_f = pad_w // 2
        pad_w_b = pad_w - pad_w_f

        pad = (pad_w_f, pad_w_b, pad_h_f, pad_h_b, pad_t_f, pad_t_b)
        x = F.pad(x, pad)

        return super(MaxPool3dSamePadding, self).forward(x)


class Unit3D(nn.Module):
    def __init__(
        self,
        in_channels,
        output_channels,
        kernel_shape=(1, 1, 1),
        stride=(1, 1, 1),
        padding=0,
        activation_fn=F.relu,
        use_batch_norm=True,
        use_bias=False,
        name="unit_3d"
    ):
        super(Unit3D, self).__init__()

        self._output_channels = output_channels
        self._kernel_shape = kernel_shape
        self._stride = stride
        self._use_batch_norm = use_batch_norm
        self._activation_fn = activation_fn
        self._use_bias = use_bias
        self.name = name
        self.padding = padding

        self.conv3d = nn.Conv3d(
            in_channels=in_channels,
            out_channels=self._output_channels,
            kernel_size=self._kernel_shape,
            stride=self._stride,
            padding=0,
            bias=self._use_bias
        )

        if self._use_batch_norm:
            self.bn = nn.BatchNorm3d(
                self._output_channels,
                eps=0.001,
                momentum=0.01
            )

    def compute_pad(self, dim, s):
        if s % self._stride[dim] == 0:
            return max(self._kernel_shape[dim] - self._stride[dim], 0)
        else:
            return max(self._kernel_shape[dim] - (s % self._stride[dim]), 0)

    def forward(self, x):
        batch, channel, t, h, w = x.size()

        pad_t = self.compute_pad(0, t)
        pad_h = self.compute_pad(1, h)
        pad_w = self.compute_pad(2, w)

        pad_t_f = pad_t // 2
        pad_t_b = pad_t - pad_t_f
        pad_h_f = pad_h // 2
        pad_h_b = pad_h - pad_h_f
        pad_w_f = pad_w // 2
        pad_w_b = pad_w - pad_w_f

        pad = (pad_w_f, pad_w_b, pad_h_f, pad_h_b, pad_t_f, pad_t_b)

        x = F.pad(x, pad)
        x = self.conv3d(x)

        if self._use_batch_norm:
            x = self.bn(x)

        if self._activation_fn is not None:
            x = self._activation_fn(x)

        return x


class InceptionModule(nn.Module):
    def __init__(self, in_channels, out_channels, name):
        super(InceptionModule, self).__init__()

        self.b0 = Unit3D(
            in_channels=in_channels,
            output_channels=out_channels[0],
            kernel_shape=(1, 1, 1),
            name=name + "/Branch_0/Conv3d_0a_1x1"
        )

        self.b1a = Unit3D(
            in_channels=in_channels,
            output_channels=out_channels[1],
            kernel_shape=(1, 1, 1),
            name=name + "/Branch_1/Conv3d_0a_1x1"
        )

        self.b1b = Unit3D(
            in_channels=out_channels[1],
            output_channels=out_channels[2],
            kernel_shape=(3, 3, 3),
            name=name + "/Branch_1/Conv3d_0b_3x3"
        )

        self.b2a = Unit3D(
            in_channels=in_channels,
            output_channels=out_channels[3],
            kernel_shape=(1, 1, 1),
            name=name + "/Branch_2/Conv3d_0a_1x1"
        )

        self.b2b = Unit3D(
            in_channels=out_channels[3],
            output_channels=out_channels[4],
            kernel_shape=(3, 3, 3),
            name=name + "/Branch_2/Conv3d_0b_3x3"
        )

        self.b3a = MaxPool3dSamePadding(
            kernel_size=(3, 3, 3),
            stride=(1, 1, 1),
            padding=0
        )

        self.b3b = Unit3D(
            in_channels=in_channels,
            output_channels=out_channels[5],
            kernel_shape=(1, 1, 1),
            name=name + "/Branch_3/Conv3d_0b_1x1"
        )

    def forward(self, x):
        b0 = self.b0(x)
        b1 = self.b1b(self.b1a(x))
        b2 = self.b2b(self.b2a(x))
        b3 = self.b3b(self.b3a(x))

        return torch.cat([b0, b1, b2, b3], dim=1)


class InceptionI3d(nn.Module):
    VALID_ENDPOINTS = (
        "Conv3d_1a_7x7",
        "MaxPool3d_2a_3x3",
        "Conv3d_2b_1x1",
        "Conv3d_2c_3x3",
        "MaxPool3d_3a_3x3",
        "Mixed_3b",
        "Mixed_3c",
        "MaxPool3d_4a_3x3",
        "Mixed_4b",
        "Mixed_4c",
        "Mixed_4d",
        "Mixed_4e",
        "Mixed_4f",
        "MaxPool3d_5a_2x2",
        "Mixed_5b",
        "Mixed_5c",
        "Logits",
        "Predictions",
    )

    def __init__(
        self,
        num_classes=400,
        spatial_squeeze=True,
        final_endpoint="Logits",
        name="inception_i3d",
        in_channels=3,
        dropout_keep_prob=0.5
    ):
        if final_endpoint not in self.VALID_ENDPOINTS:
            raise ValueError(f"Unknown final endpoint {final_endpoint}")

        super(InceptionI3d, self).__init__()

        self._num_classes = num_classes
        self._spatial_squeeze = spatial_squeeze
        self._final_endpoint = final_endpoint
        self.logits = None

        self.end_points = {}

        self.end_points["Conv3d_1a_7x7"] = Unit3D(
            in_channels=in_channels,
            output_channels=64,
            kernel_shape=(7, 7, 7),
            stride=(2, 2, 2),
            name=name + "Conv3d_1a_7x7"
        )

        self.end_points["MaxPool3d_2a_3x3"] = MaxPool3dSamePadding(
            kernel_size=(1, 3, 3),
            stride=(1, 2, 2),
            padding=0
        )

        self.end_points["Conv3d_2b_1x1"] = Unit3D(
            in_channels=64,
            output_channels=64,
            kernel_shape=(1, 1, 1),
            name=name + "Conv3d_2b_1x1"
        )

        self.end_points["Conv3d_2c_3x3"] = Unit3D(
            in_channels=64,
            output_channels=192,
            kernel_shape=(3, 3, 3),
            name=name + "Conv3d_2c_3x3"
        )

        self.end_points["MaxPool3d_3a_3x3"] = MaxPool3dSamePadding(
            kernel_size=(1, 3, 3),
            stride=(1, 2, 2),
            padding=0
        )

        self.end_points["Mixed_3b"] = InceptionModule(
            192,
            [64, 96, 128, 16, 32, 32],
            name + "Mixed_3b"
        )

        self.end_points["Mixed_3c"] = InceptionModule(
            256,
            [128, 128, 192, 32, 96, 64],
            name + "Mixed_3c"
        )

        self.end_points["MaxPool3d_4a_3x3"] = MaxPool3dSamePadding(
            kernel_size=(3, 3, 3),
            stride=(2, 2, 2),
            padding=0
        )

        self.end_points["Mixed_4b"] = InceptionModule(
            480,
            [192, 96, 208, 16, 48, 64],
            name + "Mixed_4b"
        )

        self.end_points["Mixed_4c"] = InceptionModule(
            512,
            [160, 112, 224, 24, 64, 64],
            name + "Mixed_4c"
        )

        self.end_points["Mixed_4d"] = InceptionModule(
            512,
            [128, 128, 256, 24, 64, 64],
            name + "Mixed_4d"
        )

        self.end_points["Mixed_4e"] = InceptionModule(
            512,
            [112, 144, 288, 32, 64, 64],
            name + "Mixed_4e"
        )

        self.end_points["Mixed_4f"] = InceptionModule(
            528,
            [256, 160, 320, 32, 128, 128],
            name + "Mixed_4f"
        )

        self.end_points["MaxPool3d_5a_2x2"] = MaxPool3dSamePadding(
            kernel_size=(2, 2, 2),
            stride=(2, 2, 2),
            padding=0
        )

        self.end_points["Mixed_5b"] = InceptionModule(
            832,
            [256, 160, 320, 32, 128, 128],
            name + "Mixed_5b"
        )

        self.end_points["Mixed_5c"] = InceptionModule(
            832,
            [384, 192, 384, 48, 128, 128],
            name + "Mixed_5c"
        )

        self.avg_pool = nn.AvgPool3d(kernel_size=(2, 7, 7), stride=(1, 1, 1))
        self.dropout = nn.Dropout(dropout_keep_prob)

        self.logits = Unit3D(
            in_channels=1024,
            output_channels=self._num_classes,
            kernel_shape=(1, 1, 1),
            activation_fn=None,
            use_batch_norm=False,
            use_bias=True,
            name="logits"
        )

        self.build()

    def build(self):
        for k in self.end_points.keys():
            self.add_module(k, self.end_points[k])

    def forward(self, x):
        for end_point in self.VALID_ENDPOINTS:
            if end_point in self.end_points:
                x = self._modules[end_point](x)

        x = self.avg_pool(x)
        x = self.dropout(x)
        x = self.logits(x)

        if self._spatial_squeeze:
            x = x.squeeze(4).squeeze(3)

        x = x.mean(dim=2)

        return x


# =========================================================
# MODEL
# =========================================================

model = InceptionI3d(num_classes=len(classes), in_channels=3)
model = model.to(CFG["device"])

criterion = nn.CrossEntropyLoss()

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=CFG["lr"],
    weight_decay=CFG["weight_decay"]
)

log_text(f"\nUsing device: {CFG['device']}")
log_text(f"Model initialized with {len(classes)} classes.")


# =========================================================
# TRAIN / EVAL
# =========================================================

def train_one_epoch(model, loader, optimizer, criterion, device):
    model.train()

    total_loss = 0.0
    y_true, y_pred = [], []

    for batch in tqdm(loader, desc="Train", leave=False):
        x = batch["video"].to(device, non_blocking=True)
        y = batch["label"].to(device, non_blocking=True)

        optimizer.zero_grad()

        logits = model(x)
        loss = criterion(logits, y)

        loss.backward()
        optimizer.step()

        total_loss += loss.item() * y.size(0)

        preds = logits.argmax(dim=1)

        y_true.extend(y.detach().cpu().tolist())
        y_pred.extend(preds.detach().cpu().tolist())

    avg_loss = total_loss / len(loader.dataset)
    acc = accuracy_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred, average="macro")

    return avg_loss, acc, f1


@torch.no_grad()
def evaluate(model, loader, criterion, device, desc="Eval"):
    model.eval()

    total_loss = 0.0
    y_true, y_pred = [], []

    for batch in tqdm(loader, desc=desc, leave=False):
        x = batch["video"].to(device, non_blocking=True)
        y = batch["label"].to(device, non_blocking=True)

        logits = model(x)
        loss = criterion(logits, y)

        total_loss += loss.item() * y.size(0)

        preds = logits.argmax(dim=1)

        y_true.extend(y.detach().cpu().tolist())
        y_pred.extend(preds.detach().cpu().tolist())

    avg_loss = total_loss / len(loader.dataset)
    acc = accuracy_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred, average="macro")

    return avg_loss, acc, f1, y_true, y_pred


# =========================================================
# TRAINING LOOP
# =========================================================

best_val_f1 = -1.0
history = []

for epoch in tqdm(range(1, CFG["epochs"] + 1), desc="Epochs"):

    tr_loss, tr_acc, tr_f1 = train_one_epoch(
        model,
        train_loader,
        optimizer,
        criterion,
        CFG["device"]
    )

    val_loss, val_acc, val_f1, val_true, val_pred = evaluate(
        model,
        val_loader,
        criterion,
        CFG["device"],
        desc="Validation"
    )

    row = {
        "epoch": epoch,
        "train_loss": tr_loss,
        "train_acc": tr_acc,
        "train_macro_f1": tr_f1,
        "val_loss": val_loss,
        "val_acc": val_acc,
        "val_macro_f1": val_f1,
    }

    history.append(row)

    log_text("\n" + "-" * 60)
    log_text(f"Epoch {epoch}/{CFG['epochs']}")
    log_text(f"Train Loss     : {tr_loss:.4f}")
    log_text(f"Train Accuracy : {tr_acc:.4f}")
    log_text(f"Train Macro F1 : {tr_f1:.4f}")
    log_text(f"Val Loss       : {val_loss:.4f}")
    log_text(f"Val Accuracy   : {val_acc:.4f}")
    log_text(f"Val Macro F1   : {val_f1:.4f}")

    if val_f1 > best_val_f1:
        best_val_f1 = val_f1

        checkpoint = {
            "epoch": epoch,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "classes": classes,
            "label2id": label2id,
            "id2label": id2label,
            "train_subjects": train_subjects,
            "val_subjects": val_subjects,
            "test_subjects": test_subjects,
            "best_val_f1": best_val_f1,
            "cfg": CFG,
        }

        torch.save(
            checkpoint,
            os.path.join(CFG["save_dir"], "best_i3d_model.pt")
        )

        log_text("Saved best model.")


# =========================================================
# FINAL TEST EVALUATION
# =========================================================

log_text("\n" + "=" * 60)
log_text("FINAL TEST EVALUATION")
log_text("=" * 60)

checkpoint = torch.load(
    os.path.join(CFG["save_dir"], "best_i3d_model.pt"),
    map_location=CFG["device"]
)

model.load_state_dict(checkpoint["model"])

test_loss, test_acc, test_f1, y_true, y_pred = evaluate(
    model,
    test_loader,
    criterion,
    CFG["device"],
    desc="Test"
)

log_text(f"\nBest Validation Epoch: {checkpoint['epoch']}")
log_text(f"Best Validation Macro F1: {checkpoint['best_val_f1']:.4f}")
log_text(f"Test Loss       : {test_loss:.4f}")
log_text(f"Test Accuracy   : {test_acc:.4f}")
log_text(f"Test Macro F1   : {test_f1:.4f}")

report = classification_report(
    y_true,
    y_pred,
    target_names=classes,
    zero_division=0
)

cm = confusion_matrix(y_true, y_pred)

log_text("\nClassification Report:")
log_text(report)

log_text("\nConfusion Matrix:")
log_text(cm)

np.save(os.path.join(CFG["save_dir"], "history.npy"), np.array(history, dtype=object))
np.save(os.path.join(CFG["save_dir"], "test_y_true.npy"), np.array(y_true))
np.save(os.path.join(CFG["save_dir"], "test_y_pred.npy"), np.array(y_pred))
np.save(os.path.join(CFG["save_dir"], "confusion_matrix.npy"), cm)

log_text("\nSaved files:")
log_text(f"Best model: {os.path.join(CFG['save_dir'], 'best_i3d_model.pt')}")
log_text(f"Accuracy log: {LOG_PATH}")
log_text(f"History: {os.path.join(CFG['save_dir'], 'history.npy')}")