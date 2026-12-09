"""可信评测工作进程；目标代码仍只由原Docker沙箱执行。"""

import json
import os
import re
import signal
import sys
from pathlib import Path

from agents.cli import run
from configs.settings import Settings


def main() -> None:
    label = sys.argv[2]
    if not re.fullmatch(r"[0-9a-f]{64}", label):
        raise SystemExit("非法评测样本标识")
    os.environ["CODING_AGENT_EVAL_JOB_ID"] = label

    def interrupted(signum, frame):
        raise TimeoutError("评测父进程期限到达")

    signal.signal(signal.SIGTERM, interrupted)
    job = json.loads(Path(sys.argv[1]).read_text())
    image = job.get("image_digest")
    if image is not None:
        if not re.fullmatch(r"sha256:[0-9a-f]{64}", image):
            raise SystemExit("非法镜像摘要")
        os.environ["CODING_AGENT_EVAL_IMAGE_DIGEST"] = image
    try:
        if job.get("benchmark") == "swebench":
            from evaluation.swebench_adapter import load_instances, run_repair

            setup = job["swe"]
            instance = load_instances(
                Path(job["task_path"]), setup["swe_dataset_revision"], [job["instance_id"]]
            )[0]
            run_repair(
                instance,
                Settings.model_validate(job["settings"]),
                repository=Path(setup["swe_repositories"][job["repo"]]),
                source_paths=setup["swe_source_paths"][job["instance_id"]],
                visible_command=setup["swe_visible_commands"][job["instance_id"]],
                official_checkout=Path(setup["swe_official_checkout"]),
                dataset_path=Path(job["task_path"]),
                output=Path(job["output"]),
                task_repo=Path(setup["swe_task_repo"]) if setup["swe_task_repo"] else None,
                paid_authorized=True,
                expected_image_digest=image,
                image_audit_path=Path(setup["swe_image_audit_path"])
                if setup.get("swe_image_audit_path")
                else None,
            )
        else:
            run(
                Settings.model_validate(job["settings"]),
                Path(job["task_path"]),
                Path(job["output"]),
            )
    except Exception as exc:
        result_path = Path(job["output"]) / "result.json"
        if not result_path.exists():
            result_path.parent.mkdir(parents=True, exist_ok=True)
            result_path.write_text(
                json.dumps(
                    {
                        "status": "error",
                        "error_type": type(exc).__name__,
                        "error": str(exc),
                        "budget": {},
                    }
                )
            )
        raise SystemExit(2) from None


if __name__ == "__main__":
    main()
