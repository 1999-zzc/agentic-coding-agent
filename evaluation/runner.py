"""任务级进程隔离、受控并发与已完成样本断点续跑；不恢复Agent内部状态。"""

from __future__ import annotations

import fcntl
import hashlib
import importlib.metadata
import json
import os
import random
import re
import shutil
import signal
import subprocess
import sys
import time
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from evaluation.contracts import EvaluationRecord, ExperimentConfig, fingerprint
from evaluation.task_loader import load_task
from sandbox.docker import SandboxError, bounded_run

# 第一阶段任务未进入后续目录；固定完整契约与规范化源码摘要，仅保留原开发协议。
# 不能以目录位置代替身份校验，否则同路径新增 task.json 会获得开发集身份。
_LEGACY_TASK_PATH = Path(__file__).with_name("tasks") / "off_by_one"
_LEGACY_TASK_HASH = "d52987a23bcf016875f0b750592c8b39441664e50fa1087dc37fabc206cee1a4"
_LEGACY_SOURCE_HASH = "e2e93467564115e7746aa660af84868e274dc964c1f86a1a411d2d4f30c99b4c"


def _normalized_source_hash(sources: dict[str, str]) -> str:
    """对齐目录的基础变体检查：文件改名或空白变化不能取消已有分区身份。"""
    return fingerprint(sorted(re.sub(r"\s+", "", text) for text in sources.values()))


def prepare_plan(config: ExperimentConfig) -> dict[str, Any]:
    """加载文本/hash，不运行目标代码、不构建镜像、不调用模型。"""
    from evaluation.catalog import CatalogTask, load_catalog

    rows = load_catalog()
    catalog = {row.path.resolve(): row for row in rows}
    by_id = {row.task_id: row for row in rows}
    specifications = {row.task_id: load_task(row.path) for row in rows}
    by_source: dict[str, list[CatalogTask]] = {}
    for row in rows:
        by_source.setdefault(
            _normalized_source_hash(specifications[row.task_id].sources), []
        ).append(row)
    tasks: list[dict[str, Any]] = []
    for supplied in config.tasks if config.benchmark == "local" else []:
        path = Path(supplied).resolve()
        task = load_task(path)
        manifest_path = path / "task.json" if path.is_dir() else path
        source_hash = _normalized_source_hash(task.sources)
        catalog_row = catalog.get(manifest_path) or by_id.get(task.task_id)
        source_matches = by_source.get(source_hash, [])
        candidates = ([catalog_row] if catalog_row else []) + source_matches
        if candidates:
            if any(row.split != config.split for row in candidates):
                raise ValueError("实验声明分区与已知任务身份/源码不一致，禁止重新标记分区")
            if catalog_row is None:
                catalog_row = next(
                    (row for row in source_matches if task == specifications[row.task_id]), None
                )
            if catalog_row is None or task != specifications[catalog_row.task_id]:
                raise ValueError("目录任务内容或标识已变更，不能作为新任务绕过固定评测契约")
        elif (
            task.task_id == "off_by_one"
            or source_hash == _LEGACY_SOURCE_HASH
            or manifest_path == _LEGACY_TASK_PATH.resolve() / "task.json"
        ):
            if config.split != "dev":
                raise ValueError("第一阶段任务固定为开发分区，禁止重新标记分区")
            if fingerprint(task.model_dump()) != _LEGACY_TASK_HASH:
                raise ValueError("第一阶段任务不匹配可信完整契约，拒绝路径白名单放行")
        elif config.split != "external":
            raise ValueError("未知任务必须显式使用external（外部）分区")
        tasks.append(
            {
                "path": str(path),
                "task_id": task.task_id,
                "version": task.version,
                "task_hash": fingerprint(task.model_dump()),
                "image": task.image,
                "catalog": catalog_row.model_dump(mode="json", exclude={"path"})
                if catalog_row
                else None,
            }
        )
    if config.benchmark == "swebench":
        from evaluation.swebench_pipeline import prepare_swe_tasks

        tasks = prepare_swe_tasks(config)
    if len({task["task_id"] for task in tasks}) != len(tasks):
        raise ValueError("同一矩阵中任务标识必须唯一")
    code_root = Path(__file__).resolve().parents[1]
    sources = {
        str(path.relative_to(code_root)): fingerprint(path.read_text())
        for folder in (
            "agents",
            "algorithms",
            "memory",
            "sandbox",
            "evaluation",
            "configs",
            "harness",
        )
        for path in (code_root / folder).rglob("*.py")
    }
    image_digests = {}
    docker = shutil.which("docker")
    for image in sorted({task["image"] for task in tasks}):
        digest = None
        if docker:
            try:
                code, value = bounded_run(
                    [docker, "image", "inspect", "--format", "{{.Id}}", image], 10
                )
                if code == 0 and re.fullmatch(r"sha256:[0-9a-f]{64}", value.strip()):
                    digest = value.strip()
            except SandboxError:
                pass
        image_digests[image] = digest
    supplemental_inputs = {}
    if config.swe_image_audit_path and Path(config.swe_image_audit_path).is_file():
        supplemental_inputs[config.swe_image_audit_path] = hashlib.sha256(
            Path(config.swe_image_audit_path).read_bytes()
        ).hexdigest()
    body = {
        "config": config.model_dump(mode="json"),
        "tasks": tasks,
        "implementation_hash": fingerprint(sources),
        "runtime_versions": {
            name: importlib.metadata.version(name)
            for name in (
                "deepagents",
                "langgraph",
                "langchain",
                "langchain-core",
                "langchain-openai",
                "pydantic",
            )
        },
        "python_version": sys.version,
        "image_digests": image_digests,
        "supplemental_input_hashes": supplemental_inputs,
    }
    jobs = len(tasks) * len(config.variants) * config.repeats
    calls = jobs * config.settings.max_model_calls
    output = calls * config.settings.max_output_tokens
    estimate = None
    if all(
        value is not None
        for value in (
            config.input_tokens_per_call_estimate,
            config.input_usd_per_million_estimate,
            config.output_usd_per_million_estimate,
        )
    ):
        estimate = (
            calls
            * (
                (config.input_tokens_per_call_estimate or 0)
                * (config.input_usd_per_million_estimate or 0)
                + config.settings.max_output_tokens * (config.output_usd_per_million_estimate or 0)
            )
            / 1_000_000
        )
    return {
        **body,
        "fingerprint": fingerprint(body),
        "dry_run": True,
        "forecast": {
            "task_count": len(tasks),
            "job_count": jobs,
            "model_calls_limit": calls,
            "tool_calls_limit": jobs * config.settings.max_tool_calls,
            "output_tokens_limit": output,
            "total_tokens_target": None
            if config.settings.max_total_tokens is None
            else jobs * config.settings.max_total_tokens,
            "input_tokens_per_call_assumption": config.input_tokens_per_call_estimate,
            "cost_usd_scenario_estimate": estimate,
            "cost_is_hard_cap": False,
            "missing_cost_reason": "需要用户提供型号对应单价及输入词元估计"
            if estimate is None
            else None,
        },
    }


def _cleanup_containers(job_key: str) -> None:
    docker = shutil.which("docker")
    if not docker:
        return
    code, output = bounded_run(
        [docker, "ps", "-aq", "--filter", f"label=org.agentic-coding-agent.eval-job={job_key}"], 10
    )
    if code:
        raise SandboxError(f"评测容器查询失败：{output}")
    ids = output.split()
    if ids:
        if any(not identifier.isalnum() for identifier in ids):
            raise SandboxError("容器标识无效")
        code, output = bounded_run([docker, "rm", "--force", *ids], 10)
        if code:
            raise SandboxError(f"评测容器清理失败：{output}")


def _events(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def execute_job(job: dict[str, Any], config: ExperimentConfig, root: Path) -> EvaluationRecord:
    """每个样本全新工作进程和输出目录，超时终止进程组并清理带标签的容器。"""
    started = time.monotonic()
    attempts = root / "jobs" / job["key"]
    attempts.mkdir(parents=True, exist_ok=True)
    count = len(list(attempts.glob("attempt_*")))
    directory = attempts / f"attempt_{count:04d}"
    directory.mkdir()
    container_label = fingerprint([job["key"], str(directory.resolve()), uuid.uuid4().hex])
    output = directory / "agent"
    settings = job["variant"].settings(config.settings)
    request = directory / "job.json"
    request.write_text(
        json.dumps(
            {
                "settings": settings.model_dump(),
                "task_path": job["task"]["path"],
                "output": str(output),
                "image_digest": job["task"].get("image_digest"),
                "benchmark": config.benchmark,
                "instance_id": job["task"]["task_id"],
                "swe": config.model_dump(
                    include={
                        "swe_dataset_revision",
                        "swe_official_checkout",
                        "swe_repositories",
                        "swe_source_paths",
                        "swe_visible_commands",
                        "swe_task_repo",
                        "swe_image_audit_path",
                    }
                ),
                "repo": job["task"].get("repo"),
                "container_label": container_label,
            }
        )
    )
    error = None
    status = None
    cleanup_error = None
    try:
        with (directory / "worker.log").open("wb") as log:
            process = subprocess.Popen(
                [sys.executable, "-m", "evaluation.worker", str(request), container_label],
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
                env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
            )
            try:
                code = process.wait(timeout=config.task_timeout_seconds)
            except subprocess.TimeoutExpired:
                status, error = "timeout", "任务墙钟期限到达"
                os.killpg(process.pid, signal.SIGTERM)
                try:
                    process.wait(timeout=16)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGKILL)
                    process.wait(timeout=2)
                code = process.returncode
            except BaseException:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait(timeout=2)
                raise
        if code and not (output / "result.json").exists():
            diagnostic = f"工作进程退出码 {code}，未产生结构化结果"
            error = f"{error}；{diagnostic}" if error else diagnostic
    except SandboxError as exc:
        error = str(exc)
        status = "timeout" if "超时" in error else "error"
    finally:
        try:
            _cleanup_containers(container_label)
        except Exception as exc:
            cleanup_error = str(exc)
    result = (
        json.loads((output / "result.json").read_text())
        if (output / "result.json").exists()
        else {}
    )
    raw_result = result
    if config.benchmark == "swebench" and isinstance(result.get("algorithm_result"), dict):
        result = {**result["algorithm_result"], "budget": result.get("budget", {})}
    events = _events(output / "trajectory.jsonl")
    budget = result.get("budget", {})
    if status is None:
        status = result.get("status", "error")
    error = error or result.get("error")
    environment_valid = result.get("error_type") not in {
        "AuthenticationError",
        "PermissionDeniedError",
        "NotFoundError",
    } and not any(
        marker in (error or "").lower()
        for marker in (
            "未找到 docker",
            "cannot connect to the docker daemon",
            "no such image",
            "authenticationerror",
            "未安装官方",
            "镜像隐藏材料",
            "无docker",
            "缺少可选datasets",
            "镜像不可用",
            "官方源码版本",
            "官方依赖",
            "没有指定的真实base_commit",
        )
    )
    if not environment_valid:
        status = "environment_error"
    if cleanup_error:
        error = f"{error or ''}；资源回收失败：{cleanup_error}"
        if status == "passed":
            status = "cleanup_error"
    versions = set()
    for event in events:
        message = event.get("message")
        if event.get("kind") == "model_end" and isinstance(message, dict):
            metadata = message.get("response_metadata") or {}
            version = (
                metadata.get("model_name") or metadata.get("model") or metadata.get("model_version")
            )
            if isinstance(version, str):
                versions.add(version)
    if config.model_version and (not versions or versions != {config.model_version}):
        if budget.get("model_calls", 0):
            environment_valid = False
            if status == "passed":
                status = "model_version_mismatch"
            mismatch = "供应商实际模型版本缺失或不匹配冻结版本"
            error = f"{error}；{mismatch}" if error else mismatch
    final = result.get("final_verification") or {}
    passed_match = re.search(r"(\d+) passed", str(final.get("output", "")))
    failed_match = re.search(r"(\d+) failed", str(final.get("output", "")))
    passed_tests = int(passed_match[1]) if passed_match else None
    total_tests = None
    if passed_match or failed_match:
        total_tests = int(passed_match[1]) if passed_match else 0
        total_tests += int(failed_match[1]) if failed_match else 0
    if config.benchmark == "swebench":
        official_report = ((raw_result.get("official") or {}).get("reports") or {}).get(
            job["task"]["task_id"]
        ) or {}
        statuses = official_report.get("tests_status") or {}
        # 只统计官方 F2P/P2P 判据；缺失或异常集合不能被补成零次测试。
        required = [statuses.get(name) for name in ("FAIL_TO_PASS", "PASS_TO_PASS")]
        if all(
            isinstance(group, dict)
            and all(
                isinstance(group.get(state), list)
                and all(isinstance(test, str) for test in group[state])
                for state in ("success", "failure")
            )
            for group in required
        ):
            groups = [group for group in required if isinstance(group, dict)]
            passed_tests = sum(len(group["success"]) for group in groups)
            total_tests = passed_tests + sum(len(group["failure"]) for group in groups)
    reflections = sum(event.get("kind") == "reflection_start" for event in events)
    replans = sum(
        event.get("kind") == "algorithm_phase" and event.get("phase") == "replanning"
        for event in events
    )
    classification = None
    if status != "passed":
        from algorithms.failure_classifier import classify_failure

        classification = classify_failure(
            {
                **final,
                "error": error,
                "error_type": result.get("error_type"),
                "budget_exhausted": status == "budget_exhausted",
                "timed_out": status == "timeout",
                "environment_error": not environment_valid,
            }
        )
        if classification.failure_type == "unknown" and not final:
            for observation in reversed(result.get("observations", [])):
                previous = observation.get("classification")
                if isinstance(previous, dict):
                    from algorithms.failure_classifier import FailureClassification

                    classification = FailureClassification.model_validate(previous)
                    break
    # 使用真实决策/失败事件定义恢复资格，普通工具中的自发修正不计独立恢复。
    eligible = False
    initial_seen = False
    tool_names = {}
    for event in events:
        if event.get("kind") == "initial_verification":
            initial_seen = True
        if event.get("kind") == "tool_start":
            tool_names[event.get("call_id")] = event.get("name")
        if (
            initial_seen
            and event.get("kind") == "visible_verification"
            and event.get("exit_code") == 1
        ):
            eligible = True
        if (
            initial_seen
            and event.get("kind") == "tool_end"
            and tool_names.get(event.get("call_id")) == "run_tests"
        ):
            raw = event.get("output", {})
            try:
                raw = (
                    json.loads(raw.get("content", "{}"))
                    if isinstance(raw, dict)
                    else json.loads(raw)
                )
                eligible = eligible or raw.get("exit_code") == 1
            except (ValueError, TypeError, AttributeError):
                pass
    record = EvaluationRecord(
        key=job["key"],
        task_id=job["task"]["task_id"],
        task_version=job["task"]["version"],
        strategy=settings.strategy,
        variant=job["variant"].name,
        repeat=job["repeat"],
        status=status,
        resolved=status == "passed",
        environment_valid=environment_valid,
        elapsed_seconds=time.monotonic() - started,
        artifact_dir=str(directory),
        model_calls=budget.get("model_calls"),
        tool_calls=budget.get("tool_calls"),
        input_tokens=budget.get("input_tokens"),
        output_tokens=budget.get("output_tokens"),
        total_tokens=budget.get("total_tokens"),
        reflection_count=reflections if events and result else None,
        replanning_count=replans if events and result else None,
        recovery_eligible=eligible if events else None,
        recovered=(status == "passed") if eligible else None,
        passed_tests=passed_tests,
        total_tests=total_tests,
        error_message=error,
        error_type=result.get("error_type"),
        benchmark="swebench_subset" if config.benchmark == "swebench" else config.benchmark,
        failure_type=classification.failure_type if classification else None,
        metadata={
            "task_hash": job["task"]["task_hash"],
            "provider_model_versions": sorted(versions),
            "expected_model_version": config.model_version,
            "official": raw_result.get("official") if config.benchmark == "swebench" else None,
            "base_commit": job["task"].get("base_commit"),
            "official_commit": job["task"].get("official_commit"),
            "image_reference": job["task"]["image"],
            "image_digest": job["task"].get("image_digest"),
            "execution_kind": "agent_run",
            "cleanup_error": cleanup_error,
            "container_label": container_label,
            "failure_evidence": classification.evidence if classification else [],
            **(
                {key: job["task"]["catalog"][key] for key in ("difficulty", "category", "split")}
                if job["task"].get("catalog")
                else {}
            ),
            "family_id": (job["task"].get("catalog") or {}).get("family"),
        },
    )
    for filename, target in (
        ("trajectory.jsonl", root / "trajectory" / (job["key"] + ".jsonl")),
        ("final.patch", root / "patches" / (job["key"] + ".patch")),
    ):
        if (output / filename).exists():
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(output / filename, target)
            record.metadata.setdefault("artifact_sha256", {})[str(target.relative_to(root))] = (
                hashlib.sha256(target.read_bytes()).hexdigest()
            )
    return record


def run_experiment(
    config: ExperimentConfig,
    output: Path,
    *,
    authorization: str | None = None,
    executor: Any = None,
) -> list[EvaluationRecord]:
    plan = prepare_plan(config)
    if executor is None:
        if authorization != plan["fingerprint"]:
            raise PermissionError("正式评测需要针对当前预检指纹的明确付费授权")
        if not all(plan["image_digests"].values()):
            raise PermissionError("沙箱镜像摘要缺失，不能启动未冻结环境的付费评测")
        if config.settings.max_total_tokens is None:
            raise PermissionError("累计词元目标缺失，先明确预算后再授权")
        if config.model_version is None:
            raise PermissionError("模型版本未冻结，需填写供应商快照版本后重新预检授权")
        if plan["forecast"]["cost_usd_scenario_estimate"] is None:
            raise PermissionError("费用估计缺失，先补充用户提供的单价和输入用量假设再授权")
    elif authorization != "test_fixture":
        raise PermissionError("注入执行器仅允许明确的工程测试，不是正式成绩")
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    with (output / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        manifest = output / "experiment_config.json"
        if manifest.exists():
            old = json.loads(manifest.read_text())
            kind = "test_fixture" if executor is not None else "agent_run"
            if old["fingerprint"] != plan["fingerprint"]:
                raise ValueError("配置或任务内容变化，禁止复用原结果目录")
            if old.get("execution_kind") != kind and not old.get("dry_run"):
                raise ValueError("工程测试和正式实验不能共用结果目录")
            if old.get("dry_run"):
                if (output / "results.jsonl").exists() and (
                    output / "results.jsonl"
                ).stat().st_size:
                    raise ValueError("预检目录意外存在结果，拒绝覆盖")
                manifest.write_text(
                    json.dumps(
                        {**plan, "dry_run": False, "execution_kind": kind},
                        ensure_ascii=False,
                        indent=2,
                    )
                )
        else:
            manifest.write_text(
                json.dumps(
                    {
                        **plan,
                        "dry_run": False,
                        "execution_kind": "test_fixture" if executor is not None else "agent_run",
                    },
                    ensure_ascii=False,
                    indent=2,
                )
            )
        results_file = output / "results.jsonl"
        completed: dict[str, EvaluationRecord] = {}
        if results_file.exists():
            for line in results_file.read_text().splitlines():
                if not line.strip():
                    continue
                record = EvaluationRecord.model_validate_json(line)
                if record.key in completed:
                    raise ValueError("结果存在重复key，禁止静默覆盖")
                completed[record.key] = record
        rows_dir = output / "records"
        rows_dir.mkdir(exist_ok=True)
        for entry in rows_dir.glob("*.json"):
            record = EvaluationRecord.model_validate_json(entry.read_text())
            if record.key != entry.stem:
                raise ValueError("持久化结果标识损坏")
            if record.key in completed and record != completed[record.key]:
                raise ValueError("JSONL与原子结果文件冲突，禁止静默改写结果")
            completed[record.key] = record
        jobs: list[dict[str, Any]] = []
        expected_jobs: dict[str, dict[str, Any]] = {}
        for task in plan["tasks"]:
            task = {**task, "image_digest": plan["image_digests"].get(task["image"])}
            for variant in config.variants:
                for repeat in range(config.repeats):
                    key = fingerprint([plan["fingerprint"], task["task_id"], variant.name, repeat])
                    expected_jobs[key] = {"task": task, "variant": variant, "repeat": repeat}
                    if key in completed:
                        saved = completed[key]
                        for relative, digest in saved.metadata.get("artifact_sha256", {}).items():
                            artifact = (output / relative).resolve()
                            if not artifact.is_relative_to(output) or not artifact.is_file():
                                raise ValueError("已完成样本的审计产物缺失或越界")
                            if hashlib.sha256(artifact.read_bytes()).hexdigest() != digest:
                                raise ValueError("已完成样本的审计产物摘要不匹配")
                        if (
                            saved.task_id != task["task_id"]
                            or saved.task_version != task["version"]
                            or saved.variant != variant.name
                            or saved.repeat != repeat
                        ):
                            raise ValueError("已完成记录与实验样本身份不匹配")
                    if key not in completed:
                        jobs.append(
                            {"key": key, "task": task, "variant": variant, "repeat": repeat}
                        )
        if not set(completed) <= set(expected_jobs):
            raise ValueError("结果包含不属于当前实验的样本")
        random.Random(config.seed).shuffle(jobs)
        with ThreadPoolExecutor(max_workers=config.workers) as pool:
            futures = {
                pool.submit(executor or execute_job, job, config, output): job for job in jobs
            }
            for future in as_completed(futures):
                job = futures[future]
                try:
                    record = future.result()
                except Exception as exc:
                    record = EvaluationRecord(
                        key=job["key"],
                        task_id=job["task"]["task_id"],
                        task_version=job["task"]["version"],
                        strategy=job["variant"].strategy,
                        variant=job["variant"].name,
                        repeat=job["repeat"],
                        status="environment_error" if isinstance(exc, OSError) else "error",
                        environment_valid=not isinstance(exc, OSError),
                        elapsed_seconds=None,
                        error_type=type(exc).__name__,
                        error_message=str(exc),
                        artifact_dir=str(output / "jobs" / job["key"]),
                        benchmark="swebench_subset" if config.benchmark == "swebench" else "local",
                        failure_type="environment_error" if isinstance(exc, OSError) else "unknown",
                        metadata={
                            "execution_kind": "agent_run" if executor is None else "test_fixture",
                            "task_hash": job["task"]["task_hash"],
                        },
                    )
                record = EvaluationRecord.model_validate(record)
                if (
                    record.key != job["key"]
                    or record.task_id != job["task"]["task_id"]
                    or record.variant != job["variant"].name
                    or record.repeat != job["repeat"]
                ):
                    raise ValueError("执行器返回的样本身份无效")
                if executor is not None:
                    record.metadata["execution_kind"] = "test_fixture"
                temp_row = rows_dir / (record.key + ".tmp")
                with temp_row.open("w") as stream:
                    stream.write(record.model_dump_json())
                    stream.flush()
                    os.fsync(stream.fileno())
                temp_row.replace(rows_dir / (record.key + ".json"))
                completed[record.key] = record
                temp_results = output / "results.jsonl.tmp"
                temp_results.write_text(
                    "".join(
                        row.model_dump_json() + "\n"
                        for row in sorted(completed.values(), key=lambda row: row.key)
                    )
                )
                temp_results.replace(results_file)
        final_rows = sorted(completed.values(), key=lambda item: item.key)
        rebuilt = output / "results.jsonl.tmp"
        rebuilt.write_text("".join(row.model_dump_json() + "\n" for row in final_rows))
        rebuilt.replace(results_file)
        return final_rows
