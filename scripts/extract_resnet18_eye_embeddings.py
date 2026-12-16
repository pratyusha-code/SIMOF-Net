#!/usr/bin/env python3
"""Extract fixed ImageNet ResNet-18 frame embeddings for cached eye clips."""
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import resnet18


IMAGE_CACHE = Path("/path/to/work_dir/et_image_cnn_cache/session_A")
OUT = Path("/path/to/work_dir/simof_net_cache/session_A_resnet18")


@torch.no_grad()
def main():
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    network = resnet18(pretrained=True)
    encoder = nn.Sequential(*list(network.children())[:-1]).to(device).eval()
    OUT.mkdir(parents=True, exist_ok=True)
    summaries = []

    for path in sorted(IMAGE_CACHE.glob("subject_*.npz")):
        sid = path.stem.replace("subject_", "")
        data = np.load(path, allow_pickle=True)
        clips = data["clips"]
        outputs = []
        for start in range(0, len(clips), 8):
            x = torch.from_numpy(clips[start:start + 8]).float().to(device) / 255.0
            batch, timesteps, height, width = x.shape
            x = x.reshape(batch * timesteps, 1, height, width).repeat(1, 3, 1, 1)
            x = F.interpolate(x, size=(112, 224), mode="bilinear", align_corners=False)
            mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
            std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)
            features = encoder((x - mean) / std).flatten(1)
            outputs.append(features.reshape(batch, timesteps, 512).cpu().numpy().astype(np.float16))

        embeddings = np.concatenate(outputs, axis=0)
        out_path = OUT / f"subject_{sid}.npz"
        np.savez_compressed(
            out_path,
            image_embeddings=embeddings,
            labels=data["labels"].astype(np.int64),
            windows=data["windows"].astype(np.int64),
            subject=np.asarray([sid] * len(embeddings)),
        )
        summaries.append({"subject": sid, "shape": list(embeddings.shape), "path": str(out_path)})
        print(sid, embeddings.shape, flush=True)

    (OUT / "embedding_summary.json").write_text(json.dumps(summaries, indent=2))
    print(f"Saved embeddings for {len(summaries)} subjects to {OUT}")


if __name__ == "__main__":
    main()
