# import cv2
# import json
# from pathlib import Path
# from tqdm.auto import tqdm
# from ultralytics import YOLO
# from huggingface_hub import hf_hub_download

# # =========================================================
# # CONFIG
# # =========================================================

# DATA_ROOT = Path(
#     "/path/to/work_dir/Research_Experiments_Codes-EgoEmotion/experiment1_codes/prepared_emotion_only_with_metadata_all_subjects"
# )

# BBOX_ROOT = Path(
#     "/path/to/work_dir/Research_Experiments_Codes-EgoEmotion/experiment1_codes/webcam_face_bboxes_all_subjects"
# )

# VIDEO_NAME = "webcam.mp4"
# OUT_NAME = "webcam_face_bboxes.json"

# CONF = 0.25
# IMGSZ = 640
# MARGIN = 0.30
# SMOOTH_ALPHA = 0.75
# SKIP_IF_EXISTS = True

# BBOX_ROOT.mkdir(parents=True, exist_ok=True)

# # =========================================================
# # DOWNLOAD YOLO FACE WEIGHTS
# # =========================================================

# print("Downloading YOLOv8 face model weights...")

# WEIGHTS_PATH = hf_hub_download(
#     repo_id="arnabdhar/YOLOv8-Face-Detection",
#     filename="model.pt"
# )

# print("Weights path:", WEIGHTS_PATH)

# model = YOLO(WEIGHTS_PATH)


# # =========================================================
# # HELPERS
# # =========================================================

# def expand_box(x1, y1, x2, y2, W, H, margin=0.30):
#     bw = x2 - x1
#     bh = y2 - y1

#     mx = int(margin * bw)
#     my = int(margin * bh)

#     x1 = max(0, int(x1 - mx))
#     y1 = max(0, int(y1 - my))
#     x2 = min(W, int(x2 + mx))
#     y2 = min(H, int(y2 + my))

#     return [x1, y1, x2, y2]


# def smooth_box(prev_box, new_box, alpha=0.75):
#     if prev_box is None:
#         return new_box
#     if new_box is None:
#         return prev_box

#     return [
#         int(alpha * p + (1 - alpha) * n)
#         for p, n in zip(prev_box, new_box)
#     ]


# def detect_face_bboxes_for_video(video_path, save_path, subject_name, task_name):
#     cap = cv2.VideoCapture(str(video_path))

#     if not cap.isOpened():
#         print("[WARN] Cannot open:", video_path)
#         return 0

#     total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

#     bboxes = []
#     last_box = None
#     frame_idx = 0

#     pbar = tqdm(
#         total=total_frames,
#         desc=f"{subject_name}/{task_name}",
#         leave=False
#     )

#     while True:
#         ret, frame = cap.read()

#         if not ret or frame is None:
#             break

#         H, W = frame.shape[:2]

#         results = model.predict(
#             frame,
#             imgsz=IMGSZ,
#             conf=CONF,
#             verbose=False
#         )

#         boxes = results[0].boxes.xyxy.cpu().numpy()

#         best_box = None
#         best_area = 0

#         for box in boxes:
#             x1, y1, x2, y2 = box[:4]
#             area = (x2 - x1) * (y2 - y1)

#             if area > best_area:
#                 best_area = area
#                 best_box = expand_box(
#                     x1, y1, x2, y2,
#                     W, H,
#                     margin=MARGIN
#                 )

#         if best_box is None:
#             best_box = last_box
#         else:
#             best_box = smooth_box(
#                 last_box,
#                 best_box,
#                 alpha=SMOOTH_ALPHA
#             )
#             last_box = best_box

#         bboxes.append({
#             "frame_idx": frame_idx,
#             "bbox": best_box
#         })

#         frame_idx += 1
#         pbar.update(1)

#     pbar.close()
#     cap.release()

#     save_path.parent.mkdir(parents=True, exist_ok=True)

#     with open(save_path, "w") as f:
#         json.dump(bboxes, f)

#     return len(bboxes)


# # =========================================================
# # MAIN
# # =========================================================

# def main():
#     print("Checking DATA_ROOT:", DATA_ROOT)
#     print("Exists:", DATA_ROOT.exists())

#     print("Saving bbox JSONs to:", BBOX_ROOT)

#     subject_dirs = sorted([
#         p for p in DATA_ROOT.iterdir()
#         if p.is_dir() and p.name.startswith("subject_")
#     ])

#     print("Found subjects:", len(subject_dirs))

#     total_videos = 0
#     processed = 0
#     skipped = 0
#     missing = 0

#     for subject_dir in tqdm(subject_dirs, desc="Subjects"):
#         subject_name = subject_dir.name
#         emotion_root = subject_dir / "emotion_only"

#         if not emotion_root.exists():
#             print("[WARN] Missing emotion_only:", emotion_root)
#             continue

#         task_dirs = sorted([
#             p for p in emotion_root.iterdir()
#             if p.is_dir() and p.name.startswith("video_")
#         ])

#         for task_dir in task_dirs:
#             task_name = task_dir.name

#             video_path = task_dir / VIDEO_NAME

#             save_path = (
#                 BBOX_ROOT
#                 / subject_name
#                 / "emotion_only"
#                 / task_name
#                 / OUT_NAME
#             )

#             if not video_path.exists():
#                 print("[WARN] Missing webcam:", video_path)
#                 missing += 1
#                 continue

#             total_videos += 1

#             if SKIP_IF_EXISTS and save_path.exists():
#                 skipped += 1
#                 continue

#             n = detect_face_bboxes_for_video(
#                 video_path,
#                 save_path,
#                 subject_name,
#                 task_name
#             )

#             processed += 1
#             print("Saved:", save_path, "| frames:", n)

#     print("\nDone.")
#     print("Total webcam videos:", total_videos)
#     print("Processed:", processed)
#     print("Skipped existing:", skipped)
#     print("Missing webcam:", missing)
#     print("BBox root:", BBOX_ROOT)


# if __name__ == "__main__":
#     main()



# ############## majority frames dumped but the node connection got closed so skipping the already done ones

import cv2
import json
from pathlib import Path
from tqdm.auto import tqdm
from ultralytics import YOLO
from huggingface_hub import hf_hub_download

# =========================================================
# CONFIG
# =========================================================

DATA_ROOT = Path(
    "/path/to/work_dir/Research_Experiments_Codes-EgoEmotion/experiment1_codes/prepared_emotion_only_with_metadata_all_subjects"
)

BBOX_ROOT = Path(
    "/path/to/work_dir/Research_Experiments_Codes-EgoEmotion/experiment1_codes/webcam_face_bboxes_all_subjects"
)

VIDEO_NAME = "webcam.mp4"
OUT_NAME = "webcam_face_bboxes.json"

CONF = 0.25
IMGSZ = 640
MARGIN = 0.30
SMOOTH_ALPHA = 0.75

# =========================================================
# RESUME / CHECKPOINT SETTINGS
# =========================================================
# If JSON exists, that video will be skipped.
# This allows the script to resume after SSH disconnects.
# =========================================================

SKIP_IF_EXISTS = True

# Save partial JSON every N frames.
# This prevents losing an entire video if connection/node dies.
SAVE_EVERY_N_FRAMES = 500

BBOX_ROOT.mkdir(parents=True, exist_ok=True)

# =========================================================
# DOWNLOAD YOLO FACE WEIGHTS
# =========================================================

print("Downloading YOLOv8 face model weights...")

WEIGHTS_PATH = hf_hub_download(
    repo_id="arnabdhar/YOLOv8-Face-Detection",
    filename="model.pt"
)

print("Weights path:", WEIGHTS_PATH)

model = YOLO(WEIGHTS_PATH)


# =========================================================
# HELPERS
# =========================================================

def expand_box(x1, y1, x2, y2, W, H, margin=0.30):
    bw = x2 - x1
    bh = y2 - y1

    mx = int(margin * bw)
    my = int(margin * bh)

    x1 = max(0, int(x1 - mx))
    y1 = max(0, int(y1 - my))
    x2 = min(W, int(x2 + mx))
    y2 = min(H, int(y2 + my))

    return [x1, y1, x2, y2]


def smooth_box(prev_box, new_box, alpha=0.75):
    if prev_box is None:
        return new_box

    if new_box is None:
        return prev_box

    return [
        int(alpha * p + (1 - alpha) * n)
        for p, n in zip(prev_box, new_box)
    ]


def save_json(save_path, bboxes):
    save_path.parent.mkdir(parents=True, exist_ok=True)

    with open(save_path, "w") as f:
        json.dump(bboxes, f)


def is_valid_existing_json(save_path):
    if not save_path.exists():
        return False

    try:
        with open(save_path, "r") as f:
            data = json.load(f)

        if isinstance(data, list) and len(data) > 0:
            return True

    except Exception:
        return False

    return False


def detect_face_bboxes_for_video(video_path, save_path, subject_name, task_name):
    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        print("[WARN] Cannot open:", video_path)
        return 0

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    bboxes = []
    last_box = None
    frame_idx = 0

    pbar = tqdm(
        total=total_frames,
        desc=f"{subject_name}/{task_name}",
        leave=False
    )

    while True:
        ret, frame = cap.read()

        if not ret or frame is None:
            break

        H, W = frame.shape[:2]

        results = model.predict(
            frame,
            imgsz=IMGSZ,
            conf=CONF,
            verbose=False
        )

        boxes = results[0].boxes.xyxy.cpu().numpy()

        best_box = None
        best_area = 0

        for box in boxes:
            x1, y1, x2, y2 = box[:4]
            area = (x2 - x1) * (y2 - y1)

            if area > best_area:
                best_area = area
                best_box = expand_box(
                    x1, y1, x2, y2,
                    W,
                    H,
                    margin=MARGIN
                )

        if best_box is None:
            best_box = last_box
        else:
            best_box = smooth_box(
                last_box,
                best_box,
                alpha=SMOOTH_ALPHA
            )
            last_box = best_box

        bboxes.append({
            "frame_idx": frame_idx,
            "bbox": best_box
        })

        frame_idx += 1
        pbar.update(1)

        # =================================================
        # PARTIAL SAVE
        # =================================================
        # Saves intermediate progress every SAVE_EVERY_N_FRAMES.
        # If SSH disconnects, the already-detected frames remain saved.
        # =================================================

        if frame_idx % SAVE_EVERY_N_FRAMES == 0:
            save_json(save_path, bboxes)

    pbar.close()
    cap.release()

    # =====================================================
    # FINAL SAVE
    # =====================================================
    # Saves complete bbox list after full video processing.
    # =====================================================

    save_json(save_path, bboxes)

    return len(bboxes)


# =========================================================
# MAIN
# =========================================================

def main():
    print("Checking DATA_ROOT:", DATA_ROOT)
    print("Exists:", DATA_ROOT.exists())

    print("Saving bbox JSONs to:", BBOX_ROOT)

    existing_jsons = list(BBOX_ROOT.rglob("*.json"))

    print("\n======================================")
    print("Existing JSONs :", len(existing_jsons))
    print("Resume mode    :", SKIP_IF_EXISTS)
    print("Partial save   : every", SAVE_EVERY_N_FRAMES, "frames")
    print("======================================\n")

    subject_dirs = sorted([
        p for p in DATA_ROOT.iterdir()
        if p.is_dir() and p.name.startswith("subject_")
    ])

    print("Found subjects:", len(subject_dirs))

    total_videos = 0
    processed = 0
    skipped = 0
    missing = 0
    failed = 0

    for subject_dir in tqdm(subject_dirs, desc="Subjects"):
        subject_name = subject_dir.name
        emotion_root = subject_dir / "emotion_only"

        if not emotion_root.exists():
            print("[WARN] Missing emotion_only:", emotion_root)
            continue

        task_dirs = sorted([
            p for p in emotion_root.iterdir()
            if p.is_dir() and p.name.startswith("video_")
        ])

        for task_dir in task_dirs:
            task_name = task_dir.name
            video_path = task_dir / VIDEO_NAME

            save_path = (
                BBOX_ROOT
                / subject_name
                / "emotion_only"
                / task_name
                / OUT_NAME
            )

            if not video_path.exists():
                print("[WARN] Missing webcam:", video_path)
                missing += 1
                continue

            total_videos += 1

            # =================================================
            # SKIP IF JSON ALREADY EXISTS
            # =================================================
            # This is the resume logic.
            # If a valid JSON already exists, that video is skipped.
            # =================================================

            if SKIP_IF_EXISTS and is_valid_existing_json(save_path):
                skipped += 1
                continue

            try:
                n = detect_face_bboxes_for_video(
                    video_path,
                    save_path,
                    subject_name,
                    task_name
                )

                processed += 1
                print("Saved:", save_path, "| frames:", n)

            except Exception as e:
                failed += 1
                print("[ERROR] Failed:", video_path)
                print("Reason:", repr(e))

    print("\nDone.")
    print("Total webcam videos:", total_videos)
    print("Processed:", processed)
    print("Skipped existing:", skipped)
    print("Missing webcam:", missing)
    print("Failed:", failed)
    print("BBox root:", BBOX_ROOT)


if __name__ == "__main__":
    main()
