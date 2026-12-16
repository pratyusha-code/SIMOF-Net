# exp2_webcam_i3d

Run order:

1. One subject cache
   python3 01_cache_one_subject_faces.py --subject 005

2. Audit + visual PNG contact sheets
   python3 02_audit_cached_faces.py

3. All subjects
   python3 03_cache_all_subjects_faces.py

4. Audit again
   python3 02_audit_cached_faces.py

5. I3D webcam-only training
   pip install pytorchvideo fvcore iopath
   CUDA_VISIBLE_DEVICES=0 python3 04_train_webcam_i3d.py --batch-size 4 --num-workers 4
