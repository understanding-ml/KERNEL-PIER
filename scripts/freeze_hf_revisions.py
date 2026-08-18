from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

from huggingface_hub import HfApi


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from kernel_isqed.contracts import PEERS, TARGETS, TASKS
from kernel_isqed.io import write_json


def checked_sha(repo_id: str, sha: str | None) -> str:
    value = str(sha or "")
    if re.fullmatch(r"[0-9a-fA-F]{40}", value) is None:
        raise RuntimeError("Hugging Face did not return a commit SHA for %s" % repo_id)
    return value


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Resolve and freeze the Hugging Face repository revisions"
    )
    parser.add_argument(
        "--output", type=Path, default=PROJECT_ROOT / "configs/llm_revisions.json",
    )
    args = parser.parse_args()
    if args.output.exists():
        raise RuntimeError(
            "revision lock already exists; archive the current run before replacing it"
        )

    api = HfApi()
    models = {
        model.model_id: checked_sha(model.model_id, api.model_info(model.model_id).sha)
        for model in PEERS + TARGETS
    }
    datasets = {
        task.dataset_id: checked_sha(
            task.dataset_id, api.dataset_info(task.dataset_id).sha
        )
        for task in TASKS
    }
    write_json(args.output, {"models": models, "datasets": datasets})
    print("frozen revisions:", args.output)
    for repo_id, revision in models.items():
        print("model  ", revision, repo_id)
    for repo_id, revision in datasets.items():
        print("dataset", revision, repo_id)


if __name__ == "__main__":
    main()
