# fusion code for early, mid & late

import os
import cv2
import json
import random
import argparse
import warnings
from pathlib import Path
from datetime import datetime

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix
from tqdm.auto import tqdm

warnings.filterwarnings("ignore")


# =========================================================
# ARGUMENTS
# =========================================================

parser = argparse.ArgumentParser()
parser.add_argument("--fusion", type=str, required=True, choices=["early", "mid", "late"])
parser.add_argument("--seed", type=int, default=42)
args = parser.parse_args()


# =========================================================
# CONFIG
# =========================================================

CFG = {
    "ada_root": "/path/to/work_dir/Research_Experiments_Codes-EgoEmotion/experiment1_codes/prepared_emotion_only_with_metadata_all_subjects",
    "bbox_root": "/path/to/work_dir/Research_Experiments_Codes-EgoEmotion/experiment1_codes/webcam_face_bboxes_all_subjects",

    "video_stream": "webcam.mp4",
    "bbox_file": "webcam_face_bboxes.json",

    "sensor_files": [
        "ecg_90fps.npy",
        "eda_90fps.npy",
        "gaze_90fps.npy",
        "pupils_90fps.npy",
        "rr_90fps.npy",
        "ppg_ear_90fps.npy",
        "ppg_nose_90fps.npy",
        "imu_right_90fps.npy",
        "intensity_90fps.npy",
    ],

    "clip_len": 64,
    "frame_size": 224,
    "metadata_len": 256,

    "batch_size": 2,
    "num_workers": 4,
    "epochs": 15,
    "lr": 1e-4,
    "weight_decay": 1e-4,

    "hidden_dim": 128,
    "dropout": 0.3,

    "device": "cuda" if torch.cuda.is_available() else "cpu",
    "seed": args.seed,
    "fusion": args.fusion,

    "save_dir": f"fusion_{args.fusion}_webcam_face_metadata_results",
}

os.makedirs(CFG["save_dir"], exist_ok=True)


# =========================================================
# SAVE PATHS
# =========================================================

LOG_PATH = os.path.join(CFG["save_dir"], "training_accuracies.txt")

BEST_MODEL_PATH = os.path.join(
    CFG["save_dir"],
    f"best_{CFG['fusion']}_fusion_model.pt"
)

LAST_CKPT_PATH = os.path.join(
    CFG["save_dir"],
    f"last_{CFG['fusion']}_checkpoint.pt"
)

HISTORY_CSV_PATH = os.path.join(CFG["save_dir"], "history.csv")
FINAL_METRICS_JSON_PATH = os.path.join(CFG["save_dir"], "final_test_metrics.json")
CLASSIFICATION_REPORT_PATH = os.path.join(CFG["save_dir"], "classification_report.txt")
CONFUSION_MATRIX_PATH = os.path.join(CFG["save_dir"], "confusion_matrix.npy")
TEST_TRUE_PATH = os.path.join(CFG["save_dir"], "test_y_true.npy")
TEST_PRED_PATH = os.path.join(CFG["save_dir"], "test_y_pred.npy")


# =========================================================
# UTILS
# =========================================================

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def log_text(text):
    print(text)
    with open(LOG_PATH, "a") as f:
        f.write(str(text) + "\n")


def safe_torch_save(obj, path):
    """
    Atomic/safe checkpoint save.
    First saves to a temporary file and then replaces the target.
    This helps avoid corrupted checkpoints if a job dies during saving.
    """
    tmp_path = path + ".tmp"
    torch.save(obj, tmp_path)
    os.replace(tmp_path, path)


def save_history_csv(history, path):
    if len(history) > 0:
        pd.DataFrame(history).to_csv(path, index=False)


def save_json(obj, path):
    with open(path, "w") as f:
        json.dump(obj, f, indent=4)


def to_jsonable_dict(d):
    """
    Converts numpy/scalar values to JSON-friendly values.
    """
    out = {}
    for k, v in d.items():
        if isinstance(v, (np.integer,)):
            out[k] = int(v)
        elif isinstance(v, (np.floating,)):
            out[k] = float(v)
        elif isinstance(v, np.ndarray):
            out[k] = v.tolist()
        else:
            out[k] = v
    return out


set_seed(CFG["seed"])

with open(LOG_PATH, "a") as f:
    f.write("\n\n")
    f.write("=" * 60 + "\n")
    f.write(f"New/Resume Run | Fusion: {CFG['fusion']}\n")
    f.write(f"Started at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
    f.write("=" * 60 + "\n\n")


# =========================================================
# DATA HELPERS
# =========================================================

def to_2d_time_feature(arr):
    arr = np.asarray(arr)

    if arr.ndim == 1:
        arr = arr[:, None]
    elif arr.ndim == 2:
        pass
    else:
        T = arr.shape[0]
        arr = arr.reshape(T, -1)

    return arr.astype(np.float32)


def zscore_per_feature(x):
    mean = x.mean(axis=0, keepdims=True)
    std = x.std(axis=0, keepdims=True)
    std[std < 1e-6] = 1.0
    return (x - mean) / std


def resample_time_series(x, target_len):
    T, D = x.shape

    if T == target_len:
        return x

    if T <= 1:
        return np.repeat(x, target_len, axis=0)

    old_idx = np.linspace(0, T - 1, num=T)
    new_idx = np.linspace(0, T - 1, num=target_len)

    out = np.zeros((target_len, D), dtype=np.float32)

    for d in range(D):
        out[:, d] = np.interp(new_idx, old_idx, x[:, d])

    return out


def list_samples(cfg):
    rows = []

    ada_root = Path(cfg["ada_root"])
    bbox_root = Path(cfg["bbox_root"])

    log_text(f"Checking data root: {ada_root}")
    log_text(f"Exists: {ada_root.exists()}")

    log_text(f"Checking bbox root: {bbox_root}")
    log_text(f"Exists: {bbox_root.exists()}")

    subject_dirs = sorted([
        p for p in ada_root.iterdir()
        if p.is_dir() and p.name.startswith("subject_")
    ])

    log_text(f"Found subject folders: {len(subject_dirs)}")

    for subject_dir in tqdm(subject_dirs, desc="Scanning subjects"):
        subject_name = subject_dir.name
        emotion_root = subject_dir / "emotion_only"

        if not emotion_root.exists():
            log_text(f"[WARN] Missing emotion_only: {emotion_root}")
            continue

        task_dirs = sorted([
            p for p in emotion_root.iterdir()
            if p.is_dir() and p.name.startswith("video_")
        ])

        for task_dir in task_dirs:
            task_name = task_dir.name
            label_name = task_name.replace("video_", "")

            video_path = task_dir / cfg["video_stream"]

            bbox_path = (
                bbox_root
                / subject_name
                / "emotion_only"
                / task_name
                / cfg["bbox_file"]
            )

            if not video_path.exists():
                log_text(f"[WARN] Missing webcam: {video_path}")
                continue

            if not bbox_path.exists():
                log_text(f"[WARN] Missing bbox json: {bbox_path}")
                continue

            sensor_paths = {}
            missing_sensor = False

            for sensor_file in cfg["sensor_files"]:
                p = task_dir / sensor_file
                if not p.exists():
                    log_text(f"[WARN] Missing sensor {sensor_file}: {task_dir}")
                    missing_sensor = True
                    break
                sensor_paths[sensor_file] = str(p)

            if missing_sensor:
                continue

            rows.append({
                "subject": subject_name,
                "task": task_name,
                "label_name": label_name,
                "video_path": str(video_path),
                "bbox_path": str(bbox_path),
                "sensor_paths": sensor_paths,
            })

    return rows


# =========================================================
# SCAN DATA
# =========================================================

samples = list_samples(CFG)

log_text(f"\nTotal samples: {len(samples)}")

if len(samples) == 0:
    raise ValueError("No valid samples found.")

classes = sorted(list(set([x["label_name"] for x in samples])))
label2id = {c: i for i, c in enumerate(classes)}
id2label = {i: c for c, i in label2id.items()}

for s in samples:
    s["label"] = label2id[s["label_name"]]

log_text(f"\nClasses: {classes}")
log_text(f"Number of classes: {len(classes)}")
log_text(f"label2id: {label2id}")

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

class FusionDataset(Dataset):
    def __init__(self, samples, cfg):
        self.samples = samples
        self.cfg = cfg

    def __len__(self):
        return len(self.samples)

    def _safe_crop(self, frame, box):
        if box is None:
            return frame

        H, W = frame.shape[:2]
        x1, y1, x2, y2 = box

        x1 = max(0, min(int(x1), W - 1))
        x2 = max(1, min(int(x2), W))
        y1 = max(0, min(int(y1), H - 1))
        y2 = max(1, min(int(y2), H))

        if x2 <= x1 or y2 <= y1:
            return frame

        return frame[y1:y2, x1:x2]

    def _read_face_video(self, video_path, bbox_path):
        with open(bbox_path, "r") as f:
            bbox_data = json.load(f)

        cap = cv2.VideoCapture(str(video_path))

        if not cap.isOpened():
            raise ValueError(f"Could not open video: {video_path}")

        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        if total_frames <= 0:
            raise ValueError(f"Invalid video frame count: {video_path}")

        frame_indices = np.linspace(
            0,
            total_frames - 1,
            num=self.cfg["clip_len"]
        ).astype(int)

        frames = []
        last_box = None

        for frame_idx in frame_indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(frame_idx))
            ret, frame = cap.read()

            if not ret or frame is None:
                continue

            box = None
            if frame_idx < len(bbox_data):
                box = bbox_data[frame_idx].get("bbox", None)

            if box is None:
                box = last_box
            else:
                last_box = box

            frame = self._safe_crop(frame, box)
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frame = cv2.resize(frame, (self.cfg["frame_size"], self.cfg["frame_size"]))

            frames.append(frame)

        cap.release()

        if len(frames) == 0:
            raise ValueError(f"No readable frames: {video_path}")

        while len(frames) < self.cfg["clip_len"]:
            frames.append(frames[-1])

        video_np = np.stack(frames, axis=0)

        video = torch.from_numpy(video_np).float() / 255.0
        video = video.permute(3, 0, 1, 2)

        mean = torch.tensor([0.5, 0.5, 0.5]).view(3, 1, 1, 1)
        std = torch.tensor([0.5, 0.5, 0.5]).view(3, 1, 1, 1)

        video = (video - mean) / std

        return video

    def _read_metadata(self, item):
        feature_list = []

        for sensor_name in self.cfg["sensor_files"]:
            path = item["sensor_paths"][sensor_name]

            arr = np.load(path, allow_pickle=True)
            arr = to_2d_time_feature(arr)
            arr = zscore_per_feature(arr)
            arr = resample_time_series(arr, self.cfg["metadata_len"])

            feature_list.append(arr)

        x = np.concatenate(feature_list, axis=1).astype(np.float32)
        x = torch.from_numpy(x).transpose(0, 1)

        return x

    def __getitem__(self, idx):
        item = self.samples[idx]

        video = self._read_face_video(item["video_path"], item["bbox_path"])
        metadata = self._read_metadata(item)

        return {
            "video": video,
            "metadata": metadata,
            "label": torch.tensor(item["label"], dtype=torch.long),
            "subject": item["subject"],
            "task": item["task"],
        }


train_ds = FusionDataset(train_samples, CFG)
val_ds = FusionDataset(val_samples, CFG)
test_ds = FusionDataset(test_samples, CFG)

sample0 = train_ds[0]
metadata_dim = sample0["metadata"].shape[0]

log_text(f"\nMetadata input channels: {metadata_dim}")
log_text(f"Metadata input length  : {sample0['metadata'].shape[1]}")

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
# I3D MODEL CLASSES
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
            self.bn = nn.BatchNorm3d(self._output_channels, eps=0.001, momentum=0.01)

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

        self.b0 = Unit3D(in_channels, out_channels[0], kernel_shape=(1, 1, 1), name=name + "/Branch_0/Conv3d_0a_1x1")
        self.b1a = Unit3D(in_channels, out_channels[1], kernel_shape=(1, 1, 1), name=name + "/Branch_1/Conv3d_0a_1x1")
        self.b1b = Unit3D(out_channels[1], out_channels[2], kernel_shape=(3, 3, 3), name=name + "/Branch_1/Conv3d_0b_3x3")
        self.b2a = Unit3D(in_channels, out_channels[3], kernel_shape=(1, 1, 1), name=name + "/Branch_2/Conv3d_0a_1x1")
        self.b2b = Unit3D(out_channels[3], out_channels[4], kernel_shape=(3, 3, 3), name=name + "/Branch_2/Conv3d_0b_3x3")
        self.b3a = MaxPool3dSamePadding(kernel_size=(3, 3, 3), stride=(1, 1, 1), padding=0)
        self.b3b = Unit3D(in_channels, out_channels[5], kernel_shape=(1, 1, 1), name=name + "/Branch_3/Conv3d_0b_1x1")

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

        self.end_points = {}

        self.end_points["Conv3d_1a_7x7"] = Unit3D(in_channels, 64, kernel_shape=(7, 7, 7), stride=(2, 2, 2), name=name + "Conv3d_1a_7x7")
        self.end_points["MaxPool3d_2a_3x3"] = MaxPool3dSamePadding(kernel_size=(1, 3, 3), stride=(1, 2, 2), padding=0)
        self.end_points["Conv3d_2b_1x1"] = Unit3D(64, 64, kernel_shape=(1, 1, 1), name=name + "Conv3d_2b_1x1")
        self.end_points["Conv3d_2c_3x3"] = Unit3D(64, 192, kernel_shape=(3, 3, 3), name=name + "Conv3d_2c_3x3")
        self.end_points["MaxPool3d_3a_3x3"] = MaxPool3dSamePadding(kernel_size=(1, 3, 3), stride=(1, 2, 2), padding=0)

        self.end_points["Mixed_3b"] = InceptionModule(192, [64, 96, 128, 16, 32, 32], name + "Mixed_3b")
        self.end_points["Mixed_3c"] = InceptionModule(256, [128, 128, 192, 32, 96, 64], name + "Mixed_3c")
        self.end_points["MaxPool3d_4a_3x3"] = MaxPool3dSamePadding(kernel_size=(3, 3, 3), stride=(2, 2, 2), padding=0)

        self.end_points["Mixed_4b"] = InceptionModule(480, [192, 96, 208, 16, 48, 64], name + "Mixed_4b")
        self.end_points["Mixed_4c"] = InceptionModule(512, [160, 112, 224, 24, 64, 64], name + "Mixed_4c")
        self.end_points["Mixed_4d"] = InceptionModule(512, [128, 128, 256, 24, 64, 64], name + "Mixed_4d")
        self.end_points["Mixed_4e"] = InceptionModule(512, [112, 144, 288, 32, 64, 64], name + "Mixed_4e")
        self.end_points["Mixed_4f"] = InceptionModule(528, [256, 160, 320, 32, 128, 128], name + "Mixed_4f")
        self.end_points["MaxPool3d_5a_2x2"] = MaxPool3dSamePadding(kernel_size=(2, 2, 2), stride=(2, 2, 2), padding=0)

        self.end_points["Mixed_5b"] = InceptionModule(832, [256, 160, 320, 32, 128, 128], name + "Mixed_5b")
        self.end_points["Mixed_5c"] = InceptionModule(832, [384, 192, 384, 48, 128, 128], name + "Mixed_5c")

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

    def forward_features(self, x):
        for end_point in self.VALID_ENDPOINTS:
            if end_point in self.end_points:
                x = self._modules[end_point](x)

        x = self.avg_pool(x)

        if self._spatial_squeeze:
            x = x.squeeze(4).squeeze(3)

        x = x.mean(dim=2)

        return x

    def forward(self, x):
        feat = self.forward_features(x)

        x = feat[:, :, None, None, None]
        x = self.dropout(x)
        x = self.logits(x)

        if self._spatial_squeeze:
            x = x.squeeze(4).squeeze(3)

        x = x.mean(dim=2)

        return x


class MetadataCNNEncoder(nn.Module):
    def __init__(self, input_dim, hidden_dim=128, dropout=0.3):
        super().__init__()

        self.encoder = nn.Sequential(
            nn.Conv1d(input_dim, 64, kernel_size=7, padding=3),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2),

            nn.Conv1d(64, 128, kernel_size=5, padding=2),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2),

            nn.Conv1d(128, hidden_dim, kernel_size=3, padding=1),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
        )

        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        feat = self.encoder(x)
        feat = feat.mean(dim=2)
        feat = self.dropout(feat)
        return feat


class EarlyFusionModel(nn.Module):
    def __init__(self, metadata_dim, num_classes):
        super().__init__()
        self.i3d = InceptionI3d(num_classes=num_classes, in_channels=3 + metadata_dim)

    def forward(self, video, metadata):
        B, C, T, H, W = video.shape

        meta_t = F.interpolate(
            metadata,
            size=T,
            mode="linear",
            align_corners=False
        )

        meta_t = meta_t.unsqueeze(-1).unsqueeze(-1)
        meta_t = meta_t.expand(-1, -1, -1, H, W)

        x = torch.cat([video, meta_t], dim=1)

        logits = self.i3d(x)
        return logits


class MidFusionModel(nn.Module):
    def __init__(self, metadata_dim, num_classes, hidden_dim=128, dropout=0.3):
        super().__init__()

        self.video_branch = InceptionI3d(num_classes=num_classes, in_channels=3)
        self.meta_branch = MetadataCNNEncoder(input_dim=metadata_dim, hidden_dim=hidden_dim, dropout=dropout)

        self.classifier = nn.Sequential(
            nn.Linear(1024 + hidden_dim, 512),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(512, num_classes)
        )

    def forward(self, video, metadata):
        video_feat = self.video_branch.forward_features(video)
        meta_feat = self.meta_branch(metadata)

        fused = torch.cat([video_feat, meta_feat], dim=1)

        logits = self.classifier(fused)
        return logits


class LateFusionModel(nn.Module):
    def __init__(self, metadata_dim, num_classes, hidden_dim=128, dropout=0.3):
        super().__init__()

        self.video_branch = InceptionI3d(num_classes=num_classes, in_channels=3)
        self.meta_encoder = MetadataCNNEncoder(input_dim=metadata_dim, hidden_dim=hidden_dim, dropout=dropout)
        self.meta_classifier = nn.Linear(hidden_dim, num_classes)

        self.alpha = nn.Parameter(torch.tensor(0.5))

    def forward(self, video, metadata):
        video_logits = self.video_branch(video)

        meta_feat = self.meta_encoder(metadata)
        meta_logits = self.meta_classifier(meta_feat)

        alpha = torch.sigmoid(self.alpha)

        logits = alpha * video_logits + (1.0 - alpha) * meta_logits
        return logits


# =========================================================
# MODEL / OPTIMIZER / SCHEDULER
# =========================================================

if CFG["fusion"] == "early":
    model = EarlyFusionModel(metadata_dim=metadata_dim, num_classes=len(classes))
elif CFG["fusion"] == "mid":
    model = MidFusionModel(
        metadata_dim=metadata_dim,
        num_classes=len(classes),
        hidden_dim=CFG["hidden_dim"],
        dropout=CFG["dropout"]
    )
elif CFG["fusion"] == "late":
    model = LateFusionModel(
        metadata_dim=metadata_dim,
        num_classes=len(classes),
        hidden_dim=CFG["hidden_dim"],
        dropout=CFG["dropout"]
    )
else:
    raise ValueError("Unknown fusion mode")

model = model.to(CFG["device"])

criterion = nn.CrossEntropyLoss()

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=CFG["lr"],
    weight_decay=CFG["weight_decay"]
)

scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
    optimizer,
    T_max=CFG["epochs"]
)

log_text(f"\nUsing device: {CFG['device']}")
log_text(f"Fusion mode: {CFG['fusion']}")
log_text(str(model))


# =========================================================
# TRAIN / EVAL FUNCTIONS
# =========================================================

def train_one_epoch(model, loader, optimizer, criterion, device):
    model.train()

    total_loss = 0.0
    y_true, y_pred = [], []

    for batch in tqdm(loader, desc="Train", leave=False):
        video = batch["video"].to(device, non_blocking=True)
        metadata = batch["metadata"].to(device, non_blocking=True)
        y = batch["label"].to(device, non_blocking=True)

        optimizer.zero_grad()

        logits = model(video, metadata)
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
        video = batch["video"].to(device, non_blocking=True)
        metadata = batch["metadata"].to(device, non_blocking=True)
        y = batch["label"].to(device, non_blocking=True)

        logits = model(video, metadata)
        loss = criterion(logits, y)

        total_loss += loss.item() * y.size(0)

        preds = logits.argmax(dim=1)

        y_true.extend(y.detach().cpu().tolist())
        y_pred.extend(preds.detach().cpu().tolist())

    avg_loss = total_loss / len(loader.dataset)
    acc = accuracy_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred, average="macro")

    return avg_loss, acc, f1, y_true, y_pred


def build_checkpoint(
    checkpoint_type,
    epoch,
    model,
    optimizer,
    scheduler,
    best_val_f1,
    history,
    extra=None
):
    ckpt = {
        "checkpoint_type": checkpoint_type,
        "fusion": CFG["fusion"],
        "epoch": epoch,
        "next_epoch": epoch + 1,

        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict() if scheduler is not None else None,

        "classes": classes,
        "label2id": label2id,
        "id2label": id2label,

        "train_subjects": train_subjects,
        "val_subjects": val_subjects,
        "test_subjects": test_subjects,

        "best_val_f1": float(best_val_f1),
        "history": history,
        "cfg": CFG,
        "saved_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }

    if extra is not None:
        ckpt.update(extra)

    return ckpt


# =========================================================
# RESUME LOGIC
# =========================================================

best_val_f1 = -1.0
history = []
start_epoch = 1

resume_path = None

if os.path.exists(LAST_CKPT_PATH):
    resume_path = LAST_CKPT_PATH
    log_text(f"\nFound last checkpoint: {LAST_CKPT_PATH}")

elif os.path.exists(BEST_MODEL_PATH):
    resume_path = BEST_MODEL_PATH
    log_text(f"\nLast checkpoint not found.")
    log_text(f"Found best checkpoint: {BEST_MODEL_PATH}")

else:
    log_text("\nNo checkpoint found. Starting from epoch 1.")

if resume_path is not None:
    checkpoint = torch.load(resume_path, map_location=CFG["device"])

    model.load_state_dict(checkpoint["model"])

    if "optimizer" in checkpoint:
        optimizer.load_state_dict(checkpoint["optimizer"])

    if "scheduler" in checkpoint and checkpoint["scheduler"] is not None:
        scheduler.load_state_dict(checkpoint["scheduler"])

    best_val_f1 = checkpoint.get("best_val_f1", -1.0)
    history = checkpoint.get("history", [])
    start_epoch = checkpoint["epoch"] + 1

    log_text(f"Resuming from checkpoint: {resume_path}")
    log_text(f"Resuming from epoch {start_epoch}")
    log_text(f"Best Val F1 so far: {best_val_f1:.4f}")

# =========================================================
# TRAINING LOOP
# =========================================================

if start_epoch > CFG["epochs"]:
    log_text(f"\nTraining already completed up to epoch {start_epoch - 1}.")
    log_text("Skipping training and moving to final test evaluation.")
else:
    for epoch in tqdm(range(start_epoch, CFG["epochs"] + 1), desc="Epochs"):

        log_text("\n" + "=" * 60)
        log_text(f"Starting Epoch {epoch}/{CFG['epochs']}")
        log_text("=" * 60)

        try:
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

            scheduler.step()

            current_lr = optimizer.param_groups[0]["lr"]

            row = {
                "epoch": int(epoch),
                "train_loss": float(tr_loss),
                "train_acc": float(tr_acc),
                "train_macro_f1": float(tr_f1),
                "val_loss": float(val_loss),
                "val_acc": float(val_acc),
                "val_macro_f1": float(val_f1),
                "lr": float(current_lr),
                "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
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
            log_text(f"LR             : {current_lr:.8f}")

            # Save history after every epoch
            save_history_csv(history, HISTORY_CSV_PATH)
            log_text(f"Saved history CSV: {HISTORY_CSV_PATH}")

            # Save last/resumable checkpoint after every epoch
            last_checkpoint = build_checkpoint(
                checkpoint_type="last_resumable",
                epoch=epoch,
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                best_val_f1=best_val_f1,
                history=history,
                extra={
                    "last_epoch_train_loss": float(tr_loss),
                    "last_epoch_train_acc": float(tr_acc),
                    "last_epoch_train_macro_f1": float(tr_f1),
                    "last_epoch_val_loss": float(val_loss),
                    "last_epoch_val_acc": float(val_acc),
                    "last_epoch_val_macro_f1": float(val_f1),
                }
            )

            safe_torch_save(last_checkpoint, LAST_CKPT_PATH)
            log_text(f"Saved last/resumable checkpoint: {LAST_CKPT_PATH}")

            # Save best checkpoint separately
            if val_f1 > best_val_f1:
                best_val_f1 = val_f1

                best_checkpoint = build_checkpoint(
                    checkpoint_type="best_validation",
                    epoch=epoch,
                    model=model,
                    optimizer=optimizer,
                    scheduler=scheduler,
                    best_val_f1=best_val_f1,
                    history=history,
                    extra={
                        "best_val_loss": float(val_loss),
                        "best_val_acc": float(val_acc),
                        "best_val_macro_f1": float(val_f1),
                    }
                )

                safe_torch_save(best_checkpoint, BEST_MODEL_PATH)
                log_text(f"Saved best model: {BEST_MODEL_PATH}")
                log_text(f"New best Val Macro F1: {best_val_f1:.4f}")

        except KeyboardInterrupt:
            log_text("\n[INTERRUPTED] KeyboardInterrupt received.")
            log_text("A resumable checkpoint is saved only after a full epoch finishes.")
            log_text(f"Last available checkpoint path: {LAST_CKPT_PATH}")
            raise

        except Exception as e:
            log_text(f"\n[ERROR] Epoch {epoch} failed with error:")
            log_text(str(e))
            raise


# =========================================================
# FINAL TEST EVALUATION
# =========================================================

log_text("\n" + "=" * 60)
log_text("FINAL TEST EVALUATION")
log_text("=" * 60)

if not os.path.exists(BEST_MODEL_PATH):
    raise FileNotFoundError(f"No best model found at: {BEST_MODEL_PATH}")

checkpoint = torch.load(BEST_MODEL_PATH, map_location=CFG["device"])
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

# Save all final artifacts
save_history_csv(history, HISTORY_CSV_PATH)

np.save(TEST_TRUE_PATH, np.array(y_true))
np.save(TEST_PRED_PATH, np.array(y_pred))
np.save(CONFUSION_MATRIX_PATH, cm)

with open(CLASSIFICATION_REPORT_PATH, "w") as f:
    f.write(report)

final_metrics = {
    "fusion": CFG["fusion"],
    "best_validation_epoch": int(checkpoint["epoch"]),
    "best_validation_macro_f1": float(checkpoint["best_val_f1"]),
    "test_loss": float(test_loss),
    "test_accuracy": float(test_acc),
    "test_macro_f1": float(test_f1),
    "classes": classes,
    "label2id": label2id,
    "train_subjects": train_subjects,
    "val_subjects": val_subjects,
    "test_subjects": test_subjects,
    "num_train_samples": len(train_samples),
    "num_val_samples": len(val_samples),
    "num_test_samples": len(test_samples),
    "saved_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
}

save_json(final_metrics, FINAL_METRICS_JSON_PATH)

log_text("\nSaved files:")
log_text(f"Best model              : {BEST_MODEL_PATH}")
log_text(f"Last/resume checkpoint  : {LAST_CKPT_PATH}")
log_text(f"Accuracy log            : {LOG_PATH}")
log_text(f"History CSV             : {HISTORY_CSV_PATH}")
log_text(f"Final metrics JSON      : {FINAL_METRICS_JSON_PATH}")
log_text(f"Classification report   : {CLASSIFICATION_REPORT_PATH}")
log_text(f"Confusion matrix        : {CONFUSION_MATRIX_PATH}")
log_text(f"Test y true             : {TEST_TRUE_PATH}")
log_text(f"Test y pred             : {TEST_PRED_PATH}")

log_text("\nDone.")
