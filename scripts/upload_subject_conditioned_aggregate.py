#!/usr/bin/env python3
import json
from pathlib import Path

import wandb


path = Path(
    "/path/to/work_dir/hybrid_simof_results/"
    "subject_conditioned_session_B/subject_conditioned__5seed_summary.json"
)
summary = json.loads(path.read_text())
run = wandb.init(
    entity="YOUR_WANDB_ENTITY",
    project="egoemotion-simof-net-icvgip",
    name="subject_conditioned_simof__5seed_summary",
    job_type="multi-seed-summary",
    tags=["ICVGIP", "SIMOF-Net", "subject-conditioning", "five-seed"],
    config={"method": summary["method"], "seeds": summary["seeds"]},
)
for group in [
    "baseline_mean", "baseline_sample_std", "subject_conditioned_mean",
    "subject_conditioned_sample_std", "improvement_percentage_points",
]:
    for key, value in summary[group].items():
        run.summary[f"{group}/{key}"] = value
artifact = wandb.Artifact(
    "subject-conditioned-simof-5seed",
    type="multi-seed-evaluation",
    metadata=summary,
)
artifact.add_file(str(path))
run.log_artifact(artifact)
run.finish()
