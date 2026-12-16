#!/usr/bin/env python3
import json
from pathlib import Path

import wandb


path = Path(
    "/path/to/work_dir/hybrid_simof_results/"
    "table4_subject_conditioned/table4_simof__5seed_summary.json"
)
summary = json.loads(path.read_text())
run = wandb.init(
    entity="YOUR_WANDB_ENTITY",
    project="egoemotion-simof-net-icvgip",
    name="table4_simof__three_configurations__5seed",
    job_type="table4-multi-seed-summary",
    tags=["ICVGIP", "SIMOF-Net", "Table-4", "five-seed"],
    config={
        "protocol": summary["protocol"],
        "fisherface_status": summary["fisherface_status"],
    },
)
for configuration, values in summary["configurations"].items():
    for key, value in values.items():
        if isinstance(value, (int, float)):
            run.summary[f"{configuration}/{key}"] = value
artifact = wandb.Artifact(
    "table4-simof-three-configurations-5seed",
    type="multi-seed-evaluation",
    metadata=summary,
)
artifact.add_file(str(path))
run.log_artifact(artifact)
run.finish()
