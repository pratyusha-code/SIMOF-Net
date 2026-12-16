#!/usr/bin/env python3
import json
from pathlib import Path

import wandb


path = Path(
    "/path/to/work_dir/hybrid_simof_results/"
    "session_A_grouped_cv/descriptor_mlp__5seed_summary.json"
)
summary = json.loads(path.read_text())
run = wandb.init(
    entity="YOUR_WANDB_ENTITY",
    project="egoemotion-simof-net-icvgip",
    name="hybrid_descriptor_mlp__5seed_grouped_cv_summary",
    job_type="multi-seed-summary",
    tags=["ICVGIP", "hybrid-SIMOF", "five-seed", "grouped-CV"],
    config={"method": summary["method"], "seeds": summary["seeds"]},
)
for group in ["mean", "sample_std"]:
    for key, value in summary[group].items():
        run.summary[f"{group}/{key}"] = value
for key, value in summary["comparison_ml_grouped_cv"].items():
    if isinstance(value, (int, float)):
        run.summary[f"comparison/{key}"] = value
artifact = wandb.Artifact(
    "hybrid-descriptor-mlp-5seed-grouped-cv",
    type="multi-seed-evaluation",
    metadata=summary,
)
artifact.add_file(str(path))
run.log_artifact(artifact)
run.finish()
