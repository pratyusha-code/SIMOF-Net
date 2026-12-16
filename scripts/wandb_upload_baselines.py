#!/usr/bin/env python3
import hashlib
import json
from pathlib import Path

import wandb


RESULTS_ROOT = Path(
    "/path/to/work_dir/fixed_subject_split_results_sessionA"
)
ENTITY = "YOUR_WANDB_ENTITY"
PROJECT = "egoemotion-icvgip-baselines-sessionA"


def main():
    summaries = sorted(RESULTS_ROOT.glob("*/summary.json"))
    if not summaries:
        raise SystemExit(f"No baseline summaries found under {RESULTS_ROOT}")

    print(f"Found {len(summaries)} baseline runs")
    uploaded = 0

    for index, summary_path in enumerate(summaries, start=1):
        run_dir = summary_path.parent
        config = json.loads(summary_path.read_text())
        run_name = run_dir.name
        run_id = "baseline-" + hashlib.sha1(run_name.encode()).hexdigest()[:16]

        metrics = {
            "test/accuracy": config["accuracy"],
            "test/macro_f1": config["macro_f1"],
            "test/balanced_accuracy": config["balanced_accuracy"],
            "data/n_train_samples": config["n_train_samples"],
            "data/n_val_samples": config["n_val_samples"],
            "data/n_test_samples": config["n_test_samples"],
            "data/n_raw_features": config["n_raw_features"],
            "data/n_used_features": config["n_used_features"],
        }

        run = wandb.init(
            entity=ENTITY,
            project=PROJECT,
            id=run_id,
            name=run_name,
            job_type="baseline-import",
            tags=[
                "baseline",
                "session-A",
                "subject-disjoint",
                config["classifier"],
                config["experiment"],
            ],
            config=config,
            resume="allow",
            reinit=True,
        )
        run.log(metrics)

        artifact = wandb.Artifact(
            name=f"{run_name}-evaluation",
            type="evaluation",
            metadata={
                "experiment": config["experiment"],
                "classifier": config["classifier"],
                "session": config["session"],
                "protocol": config["protocol"],
            },
        )
        for filename in (
            "summary.json",
            "predictions.csv",
            "confusion_matrix.csv",
            "classification_report.txt",
        ):
            path = run_dir / filename
            if path.exists():
                artifact.add_file(str(path), name=filename)
        run.log_artifact(artifact)
        run.finish()

        uploaded += 1
        print(f"[{index}/{len(summaries)}] uploaded {run_name}")

    print(f"Uploaded {uploaded} baseline runs to {ENTITY}/{PROJECT}")


if __name__ == "__main__":
    main()
