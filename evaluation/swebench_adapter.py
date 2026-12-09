"""SWE-bench（软件修复基准）控制器适配：公开任务、隔离源码与官方终局裁判。"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
from datetime import datetime
from pathlib import Path, PurePosixPath
from typing import Any
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field

from configs.settings import Settings
from sandbox.docker import DockerSandbox, bounded_run

OFFICIAL_COMMIT = "490635b2e9e775dca1e1d6b40ce9dbcff91e780f"
DATASET = "SWE-bench/SWE-bench_Verified"
DATASET_REVISION = "78f471bf655a3137b2e8a75af1501690ec009ec3"
_SHA = re.compile(r"^[0-9a-f]{40}$")
_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")


class SWEAdapterError(RuntimeError):
    """版本、数据或官方评测前提不满足；不得回退到自建裁判。"""


class SWEInstance(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    instance_id: str = Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")
    repo: str = Field(pattern=r"^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$")
    base_commit: str = Field(pattern=r"^[0-9a-f]{40}$")
    problem_statement: str = Field(min_length=1)
    image: str = Field(min_length=1)
    version: str = ""
    # 仅控制器保留，默认序列化、repr与模型公开视图都不含答案或裁判。
    official_data: dict[str, Any] = Field(exclude=True, repr=False)
    dataset_revision: str = Field(pattern=r"^[0-9a-f]{40}$")

    @classmethod
    def from_row(cls, row: dict[str, Any], revision: str) -> SWEInstance:
        fields = {
            name: row[name]
            for name in ("instance_id", "repo", "base_commit", "problem_statement", "image")
        }
        return cls(
            **fields,
            version=str(row.get("version", "")),
            official_data=dict(row),
            dataset_revision=revision,
        )

    def public(self) -> dict[str, Any]:
        return self.model_dump()


def load_instances(
    path: Path, dataset_revision: str, instance_ids: list[str] | None = None
) -> list[SWEInstance]:
    """读取真实本地JSON/JSONL；数据下载与隐藏标签只属于控制器。"""
    if not _SHA.fullmatch(dataset_revision):
        raise SWEAdapterError("数据集必须指定真实40位版本摘要，不能使用main/latest")
    rows = (
        json.loads(path.read_text())
        if path.suffix == ".json"
        else [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    )
    if not isinstance(rows, list):
        raise SWEAdapterError("任务数据必须为对象列表或JSONL")
    instances = [SWEInstance.from_row(row, dataset_revision) for row in rows]
    by_id = {item.instance_id: item for item in instances}
    if len(by_id) != len(instances):
        raise SWEAdapterError("真实数据包含重复instance_id")
    if instance_ids is not None:
        if len(instance_ids) != len(set(instance_ids)) or not set(instance_ids) <= set(by_id):
            raise SWEAdapterError("子集ID重复或不在该数据版本内")
        return [by_id[name] for name in instance_ids]
    return sorted(instances, key=lambda item: item.instance_id)


def load_hf_instances(
    *, revision: str = DATASET_REVISION, instance_ids: list[str] | None = None
) -> list[SWEInstance]:
    if not _SHA.fullmatch(revision):
        raise SWEAdapterError("必须固定数据集版本")
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise SWEAdapterError("缺少可选datasets依赖；请在独立官方评测环境安装") from exc
    rows = list(load_dataset(DATASET, split="test", revision=revision))
    instances = [SWEInstance.from_row(dict(row), revision) for row in rows]
    by_id = {item.instance_id: item for item in instances}
    if len(by_id) != len(instances):
        raise SWEAdapterError("数据集标识重复")
    if instance_ids is not None:
        if len(set(instance_ids)) != len(instance_ids) or not set(instance_ids) <= set(by_id):
            raise SWEAdapterError("子集ID重复或缺失")
        return [by_id[name] for name in instance_ids]
    return sorted(instances, key=lambda item: item.instance_id)


def freeze_subsets(instances: list[SWEInstance], output: Path) -> dict[str, Any]:
    """预先按ID排序取5+20，选择不读取patch、测试标签或修复结果。"""
    if len(instances) < 25 or len({item.instance_id for item in instances}) != len(instances):
        raise SWEAdapterError("冻结调试与正式子集至少需要25个唯一真实实例")
    revisions = {item.dataset_revision for item in instances}
    if len(revisions) != 1:
        raise SWEAdapterError("不能混合数据版本")
    chosen = sorted(instances, key=lambda item: item.instance_id)[:25]
    value = {
        "dataset": DATASET,
        "dataset_revision": revisions.pop(),
        "official_commit": OFFICIAL_COMMIT,
        "selection_rule": "输入快照按instance_id排序，前5调试、后20正式；不按结果选择",
        "debug": [item.instance_id for item in chosen[:5]],
        "formal": [item.instance_id for item in chosen[5:]],
        "instances": [item.public() | {"problem_statement": None} for item in chosen],
    }
    output.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    return value


def preflight(
    official_checkout: Path | None = None, *, safe_final_only: bool = False
) -> dict[str, Any]:
    blockers = (
        []
        if safe_final_only
        else [
            "官方5.0.2创建SYS_ADMIN容器，与本项目隔离基线冲突；需独立隔离VM或安全流程适配验收",
            "官方实例镜像的隐藏材料尚未在真实Docker中审计",
        ]
    )
    docker = shutil.which("docker")
    if docker is None:
        blockers.append("未找到Docker命令，禁止宿主执行目标代码")
    elif bounded_run([docker, "info", "--format", "{{.ServerVersion}}"], 10)[0]:
        blockers.append("Docker服务不可用")
    if official_checkout is None:
        blockers.append("未提供固定版本官方评测源码目录")
    else:
        code, head = bounded_run(["git", "-C", str(official_checkout), "rev-parse", "HEAD"], 10)
        if code or head.strip() != OFFICIAL_COMMIT:
            blockers.append("官方源码版本与已核查提交不一致")
        else:
            dirty_code, _ = bounded_run(
                ["git", "-C", str(official_checkout), "diff", "--quiet", "HEAD"], 10
            )
            status_code, status = bounded_run(
                ["git", "-C", str(official_checkout), "status", "--porcelain"], 10
            )
            if dirty_code or status_code or status.strip():
                blockers.append("官方源码有未提交或未跟踪变更，拒绝执行漂移版本")
    if importlib.util.find_spec("swebench") is None:
        blockers.append("未安装官方swebench依赖")
    return {
        "ready": not blockers,
        "blockers": blockers,
        "docker": docker,
        "official_commit": OFFICIAL_COMMIT,
        "dataset_revision": DATASET_REVISION,
        "platform": sys.platform,
        "machine": os.uname().machine,
        "arm_note": "ARM为官方实验支持，实际兼容性须通过任务镜像构建验证",
    }


def official_command(
    *,
    official_checkout: Path,
    dataset_path: Path,
    predictions_path: Path,
    run_id: str,
    instance_ids: list[str],
    workers: int = 1,
    timeout: int = 1800,
    task_repo: Path | None = None,
) -> list[str]:
    if not _ID.fullmatch(run_id) or not instance_ids or len(set(instance_ids)) != len(instance_ids):
        raise SWEAdapterError("评测标识或固定子集非法")
    if any(not _ID.fullmatch(name) for name in instance_ids) or not 1 <= workers <= 4:
        raise SWEAdapterError("实例标识或并发数非法")
    if not 1 <= timeout <= 7200 or predictions_path.name == "gold":
        raise SWEAdapterError("禁止正确补丁模式或不受控超时")
    # 使用官方固定源码入口；不调用infer、cloud、submit或gold。
    launcher = (
        f"import sys; sys.path.insert(0, {str(official_checkout.resolve())!r}); "
        "from swebench.cli.cli import main; main()"
    )
    command = [
        sys.executable,
        "-c",
        launcher,
        "eval",
        str(dataset_path.resolve()),
        "-p",
        str(predictions_path.resolve()),
        "--run-id",
        run_id,
        "-j",
        str(workers),
        "-t",
        str(timeout),
    ]
    for instance_id in instance_ids:
        command += ["-i", instance_id]
    if task_repo is not None:
        command += ["--task-repo", str(task_repo.resolve())]
    return command


def run_official(
    *,
    official_checkout: Path,
    dataset_path: Path,
    predictions_path: Path,
    output: Path,
    instance_ids: list[str],
    workers: int = 1,
    timeout: int = 1800,
    task_repo: Path | None = None,
    execute: bool = False,
) -> dict[str, Any]:
    """默认只生成命令；正式执行调用官方裁判，不用退出码冒充resolved。"""
    digest = hashlib.sha256(predictions_path.read_bytes()).hexdigest()
    run_id = f"coding-{digest[:12]}-{uuid4().hex[:8]}"
    command = official_command(
        official_checkout=official_checkout,
        dataset_path=dataset_path,
        predictions_path=predictions_path,
        run_id=run_id,
        instance_ids=instance_ids,
        workers=workers,
        timeout=timeout,
        task_repo=task_repo,
    )
    metadata = {
        "command": command,
        "run_id": run_id,
        "prediction_sha256": digest,
        "official_commit": OFFICIAL_COMMIT,
        "dataset_sha256": hashlib.sha256(dataset_path.read_bytes()).hexdigest(),
        "instance_ids": instance_ids,
        "benchmark": "swebench_subset",
        "executed": False,
    }
    if not execute:
        return metadata
    state = preflight(official_checkout)
    if not state["ready"]:
        raise SWEAdapterError("；".join(state["blockers"]))
    output.mkdir(parents=True, exist_ok=False)
    # 官方日志可能很大，直接写文件；进程超时不等于容器已清理，见文档。
    with (output / "official_stdout.txt").open("w") as log:
        process = subprocess.Popen(
            command, cwd=output, stdout=log, stderr=subprocess.STDOUT, start_new_session=True
        )
        try:
            code = process.wait(
                timeout=timeout * ((len(instance_ids) + workers - 1) // workers) + 600
            )
        except subprocess.TimeoutExpired as exc:
            import signal

            cleanup_errors = []
            try:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait(timeout=2)
            except (OSError, subprocess.TimeoutExpired) as cleanup:
                cleanup_errors.append(str(cleanup))
            metadata.update(
                executed=True,
                timed_out=True,
                completed=False,
                error_type=type(exc).__name__,
                error_message=str(exc),
                cleanup_errors=cleanup_errors,
                resource_cleanup_verified=False,
                container_name_pattern=f"sweb.eval.<instance_id>.{run_id}",
            )
            (output / "official_result.json").write_text(
                json.dumps(metadata, ensure_ascii=False, indent=2)
            )
            error = SWEAdapterError(
                f"官方控制器超时，容器清理未验证；检查run_id={run_id}后才可重跑"
            )
            for item in cleanup_errors:
                error.add_note(item)
            raise error from exc
    reports = {}
    for path in (output / "logs/run_evaluation" / run_id).rglob("report.json"):
        for name, report in json.loads(path.read_text()).items():
            if name in instance_ids:
                reports[name] = report
    metadata.update(
        executed=True, exit_code=code, reports=reports, completed=len(reports) == len(instance_ids)
    )
    (output / "official_result.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2))
    return metadata


def write_prediction(path: Path, *, instance_id: str, model_name: str, patch: str) -> None:
    if not _ID.fullmatch(instance_id) or not model_name.strip() or model_name == "gold":
        raise SWEAdapterError("预测标识非法，禁止正确补丁模式")
    validate_patch(patch)
    value = {"instance_id": instance_id, "model_name_or_path": model_name, "model_patch": patch}
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(value, ensure_ascii=False) + "\n")


def validate_patch(patch: str) -> None:
    """形状检查仅作为早期拒绝；最终可应用性由容器git apply --check验证。"""
    if not patch or "\x00" in patch or not patch.endswith("\n") or "diff --git " not in patch:
        raise SWEAdapterError("必须提供非空合法Git文本补丁，不能用任意字符串代替")
    headers = re.findall(r"^diff --git a/(\S+) b/(\S+)$", patch, re.MULTILINE)
    if not headers or len(headers) != len(re.findall(r"^diff --git ", patch, re.MULTILINE)):
        raise SWEAdapterError("补丁包含无法识别的Git文件头")
    for old, new in headers:
        for name in (old, new):
            parts = PurePosixPath(name)
            if parts.is_absolute() or ".." in parts.parts or ".git" in parts.parts:
                raise SWEAdapterError("补丁路径越界或修改Git元数据")
    if not re.search(r"^@@ -\d", patch, re.MULTILINE):
        raise SWEAdapterError("当前适配器仅支持有文本差异块的补丁")
    code, output = bounded_run(["git", "apply", "--numstat", "-"], 10, patch)
    if code or not output.strip():
        raise SWEAdapterError("补丁无法通过Git语法解析：" + output)


def write_base_pack(repository: Path, base_commit: str, destination: Path) -> None:
    """可信Git只读取指定提交可达对象；输出、进程退出与回收均有期限。"""
    if not _SHA.fullmatch(base_commit):
        raise SWEAdapterError("必须指定完整提交摘要")
    command = [
        "git",
        "-c",
        "core.hooksPath=/dev/null",
        "-C",
        str(repository),
        "pack-objects",
        "--revs",
        "--stdout",
    ]
    primary: BaseException | None = None
    with destination.open("wb") as stream:
        process = subprocess.Popen(
            command,
            stdin=subprocess.PIPE,
            stdout=stream,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
        )
        try:
            process.communicate((base_commit + "\n").encode(), timeout=30)
            if process.returncode or not destination.stat().st_size:
                raise SWEAdapterError("读取指定base_commit对象失败")
            if destination.stat().st_size > 240 * 1024 * 1024:
                raise SWEAdapterError("Git对象包超过当前容器临时盘限额")
        except BaseException as exc:
            primary = exc
            raise
        finally:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            except OSError as exc:
                if primary:
                    primary.add_note("终止Git读取进程组失败：" + str(exc))
                else:
                    raise SWEAdapterError("终止Git读取进程组失败") from exc
            try:
                process.wait(timeout=2)
            except (OSError, subprocess.TimeoutExpired) as exc:
                if primary:
                    primary.add_note("Git读取进程回收失败：" + str(exc))
                else:
                    raise SWEAdapterError("Git读取进程回收失败") from exc


class SWEWorkspace(DockerSandbox):
    """干净初始仓库快照，固定文件工具；只在容器执行仓库命令。"""

    def __init__(
        self,
        settings: Settings,
        instance: SWEInstance,
        *,
        repository: Path,
        source_paths: list[str],
        visible_command: list[str],
    ) -> None:
        super().__init__(settings.model_copy(update={"image": instance.image}), isolated_tests=True)
        self.instance = instance
        self.repository = repository.resolve()
        if not source_paths or len(source_paths) != len(set(source_paths)):
            raise SWEAdapterError("必须提供预先固定且不重复的源码工具范围")
        from algorithms.contracts import validate_python_path

        for path in source_paths:
            validate_python_path(path)
            parts = PurePosixPath(path).parts
            if (
                set(parts) & {"tests", "test", "judge", "oracle", "visible"}
                or parts[-1].startswith("test_")
                or parts[-1] == "conftest.py"
            ):
                raise SWEAdapterError("源码修改范围不能包含测试或裁判")
        self.paths = source_paths
        if visible_command[:4] != ["python", "-m", "pytest", "-q"] or len(visible_command) < 5:
            raise SWEAdapterError("可见命令仅支持预先配置的固定pytest模板")
        for target in visible_command[4:]:
            if (
                target.startswith("-")
                or PurePosixPath(target.split("::")[0]).is_absolute()
                or ".." in PurePosixPath(target.split("::")[0]).parts
            ):
                raise SWEAdapterError("测试命令不得包含任意选项或越界路径")
        self.visible_command = visible_command
        self.metadata: dict[str, Any] = {}
        self.helper = self.helper.replace('Path("/workspace")', 'Path("/testbed")')

    def _run(self, args: list[str], payload: str | None = None) -> tuple[int, str]:
        if args and args[0] == "run":
            args = [
                "--workdir=/testbed"
                if item == "--workdir=/workspace"
                else "/tmp:rw,noexec,nosuid,size=256m,uid=1000,gid=1000,mode=700"
                if item.startswith("/tmp:rw,noexec,nosuid,")
                else item
                for item in args
            ]
            image_index = args.index(self.settings.image)
            args[image_index:image_index] = [
                "--tmpfs",
                "/testbed:rw,noexec,nosuid,size=512m,uid=1000,gid=1000,mode=700",
            ]
        return super()._run(args, payload)

    def __enter__(self) -> SWEWorkspace:
        if not self.docker:
            raise SWEAdapterError("无Docker，禁止在宿主准备或执行目标项目")
        code, output = bounded_run(
            [
                "git",
                "-c",
                "core.hooksPath=/dev/null",
                "-C",
                str(self.repository),
                "rev-parse",
                "--verify",
                self.instance.base_commit + "^{commit}",
            ],
            20,
        )
        if code or output.strip() != self.instance.base_commit:
            raise SWEAdapterError("本地仓库没有指定的真实base_commit")
        code, image = bounded_run(
            [self.docker, "image", "inspect", "--format", "{{.Id}}", self.instance.image], 20
        )
        if code or not re.fullmatch(r"sha256:[0-9a-f]{64}", image.strip()):
            raise SWEAdapterError("实例镜像不可用，先通过官方工具构建，不自动下载不明镜像")
        self.settings = self.settings.model_copy(update={"image": image.strip()})
        super().__enter__()
        try:
            # 只传输base及祖先对象；不复制宿主.git配置、钩子或未来标准补丁提交。
            with tempfile.TemporaryDirectory(prefix="swe-source-") as temp:
                pack = Path(temp) / "base.pack"
                write_base_pack(self.repository, self.instance.base_commit, pack)
                self.metadata = {
                    "repo": self.instance.repo,
                    "base_commit": self.instance.base_commit,
                    "image_reference": self.instance.image,
                    "resolved_image": image.strip(),
                    "dataset_revision": self.instance.dataset_revision,
                    "git_pack_sha256": hashlib.sha256(pack.read_bytes()).hexdigest(),
                    "hidden_image_material_audit": "not_verified",
                }
                code, output = self._run(["cp", str(pack), self.name + ":/tmp/base.pack"])
                if code:
                    raise SWEAdapterError(output)
            self._git(["init"])
            # 固定可信脚本只导入Git对象，不执行项目；恢复实际提交SHA供官方脚本checkout。
            script = """import subprocess
with open('/tmp/base.pack', 'rb') as stream:
    subprocess.run(['git', '-C', '/testbed', '-c', 'core.hooksPath=/dev/null',
                    'index-pack', '--stdin'], stdin=stream, check=True, timeout=30)
"""
            code, output = self._run(["exec", self.name, "python", "-I", "-c", script])
            if code:
                raise SWEAdapterError("导入指定Git对象失败：" + output)
            self._git(["reset", "--hard", self.instance.base_commit])
            # 链接可跨出工具授权范围；检查在容器内完成且只输出有限诊断。
            script = """import subprocess
rows = subprocess.check_output(['git', '-C', '/testbed', 'ls-files', '--stage'], timeout=10)
if any(line.startswith((b'120000 ', b'160000 ')) for line in rows.splitlines()):
    raise RuntimeError('目标仓库含链接或子模块，本期隔离适配器不支持')
"""
            code, output = self._run(["exec", self.name, "python", "-I", "-c", script])
            if code:
                raise SWEAdapterError(output)
            self._source_paths = list(self.paths)
            return self
        except BaseException as exc:
            self.close(primary_error=exc)
            raise

    def _git(self, args: list[str]) -> str:
        code, output = self._run(
            [
                "exec",
                "-e",
                "GIT_CONFIG_GLOBAL=/dev/null",
                "-e",
                "GIT_CONFIG_SYSTEM=/dev/null",
                self.name,
                "git",
                "-C",
                "/testbed",
                "-c",
                "core.hooksPath=/dev/null",
                "-c",
                "core.fsmonitor=false",
                *args,
            ]
        )
        if code:
            raise SWEAdapterError("容器Git操作失败：" + output)
        return output

    def run_visible_tests(self) -> dict[str, Any]:
        code, output = self._run(["exec", "--workdir=/testbed", self.name, *self.visible_command])
        return {"exit_code": code, "output": output}

    def run_tests(self) -> dict[str, Any]:
        return self.run_visible_tests()

    def check_syntax(self) -> dict[str, Any]:
        script = """import json, sys
from pathlib import Path
errors = []
for name in json.load(sys.stdin):
    try:
        compile((Path('/testbed') / name).read_text(), name, 'exec')
    except (SyntaxError, UnicodeError) as exc:
        errors.append(str(exc))
print(json.dumps({'exit_code': 1 if errors else 0, 'output': '\\n'.join(errors), 'checks': []}))
"""
        code, output = self._run(
            ["exec", "-i", self.name, "python", "-I", "-c", script], json.dumps(self.paths)
        )
        if code:
            raise SWEAdapterError(output)
        return dict(json.loads(output))

    def export_patch(self) -> str:
        patch = self._git(
            [
                "diff",
                "--no-ext-diff",
                "--no-textconv",
                "--binary",
                "--full-index",
                "HEAD",
                "--",
                *self.paths,
            ]
        )
        validate_patch(patch)
        # 当前工作树是修改后状态，反向check可确定补丁与该基准差异一致。
        code, output = self._run(
            [
                "exec",
                "-i",
                self.name,
                "git",
                "-C",
                "/testbed",
                "-c",
                "core.hooksPath=/dev/null",
                "apply",
                "--check",
                "--reverse",
                "-",
            ],
            patch,
        )
        if code:
            raise SWEAdapterError("导出补丁不能通过Git校验：" + output)
        return patch


def _official_helper(
    official_checkout: Path, mode: str, source: Path, prediction: Path, log: Path, destination: Path
) -> None:
    """新控制器进程仅运行已核查官方Python解析器；绝不import目标仓库。"""
    script = """import json, sys
from pathlib import Path
sys.path.insert(0, sys.argv[1])
from swebench.harness.utils import make_test_spec
from swebench.harness.grading import get_eval_report
spec = make_test_spec(json.loads(Path(sys.argv[3]).read_text()))
if sys.argv[2] == 'script':
    if spec.image_assets:
        raise RuntimeError('本期安全适配不支持额外二进制裁判材料')
    Path(sys.argv[6]).write_text(spec.eval_script)
else:
    report = get_eval_report(test_spec=spec,
        prediction=json.loads(Path(sys.argv[4]).read_text()),
        test_log_path=sys.argv[5], include_tests_status=True)
    Path(sys.argv[6]).write_text(json.dumps(report))
"""
    code, output = bounded_run(
        [
            sys.executable,
            "-I",
            "-c",
            script,
            str(official_checkout.resolve()),
            mode,
            str(source.resolve()),
            str(prediction.resolve()),
            str(log.resolve()),
            str(destination.resolve()),
        ],
        30,
    )
    if code:
        raise SWEAdapterError("固定版本官方解析器失败：" + output)


def safe_official_grade(
    instance: SWEInstance,
    settings: Settings,
    *,
    repository: Path,
    source_paths: list[str],
    visible_command: list[str],
    patch: str,
    model_name: str,
    official_checkout: Path,
    output: Path,
    expected_image_digest: str | None = None,
) -> dict[str, Any]:
    """准确适配官方文本任务判定：新建严格隔离环境、原脚本、原日志解析与F2P/P2P规则。

    不调用官方带SYS_ADMIN的容器创建；不支持二进制裁判材料，环境不兼容即报告错误。
    此接口只允许控制器终局调用，报告与隐藏脚本不得再送回模型。
    """
    state = preflight(official_checkout, safe_final_only=True)
    if not state["ready"]:
        raise SWEAdapterError("；".join(state["blockers"]))
    validate_patch(patch)
    allowed = set(source_paths)
    changed = re.findall(r"^diff --git a/(\S+) b/(\S+)$", patch, re.MULTILINE)
    if any(old not in allowed or new not in allowed for old, new in changed):
        raise SWEAdapterError("候选补丁修改了预先授权范围以外的文件")
    output.mkdir(parents=True, exist_ok=False)
    metadata: dict[str, Any] = {
        "executed": False,
        "adapter": "hardened_official_text_flow",
        "official_commit": OFFICIAL_COMMIT,
        "dataset_revision": instance.dataset_revision,
        "instance_id": instance.instance_id,
        "base_commit": instance.base_commit,
        "image_reference": instance.image,
        "hidden_feedback_returned_to_model": False,
        "resource_cleanup_verified": False,
    }
    prediction = {
        "instance_id": instance.instance_id,
        "model_name_or_path": model_name,
        "model_patch": patch,
    }
    prediction_path = output / "prediction.json"
    prediction_path.write_text(json.dumps(prediction))
    script_path = output / "eval.sh"
    log_path = output / "test_output.txt"
    report_path = output / "report.json"
    # 私有任务行只暂存控制器目录，不挂载、不复制给Agent容器。
    with tempfile.TemporaryDirectory(prefix="swe-judge-private-") as temp:
        data_path = Path(temp) / "instance.json"
        data_path.write_text(json.dumps(instance.official_data))
        try:
            _official_helper(
                official_checkout, "script", data_path, prediction_path, log_path, script_path
            )
            workspace = SWEWorkspace(
                settings,
                instance,
                repository=repository,
                source_paths=source_paths,
                visible_command=visible_command,
            )
            try:
                with workspace:
                    metadata["environment"] = workspace.metadata
                    if (
                        expected_image_digest is not None
                        and workspace.metadata["resolved_image"] != expected_image_digest
                    ):
                        raise SWEAdapterError("终局容器镜像与已授权实验不一致")
                    code, result = workspace._run(
                        [
                            "exec",
                            "-i",
                            "--workdir=/testbed",
                            workspace.name,
                            "git",
                            "-c",
                            "core.hooksPath=/dev/null",
                            "apply",
                            "--check",
                            "-",
                        ],
                        patch,
                    )
                    if code:
                        raise SWEAdapterError("候选补丁不能应用到独立初始环境：" + result)
                    code, result = workspace._run(
                        [
                            "exec",
                            "-i",
                            "--workdir=/testbed",
                            workspace.name,
                            "git",
                            "-c",
                            "core.hooksPath=/dev/null",
                            "apply",
                            "-",
                        ],
                        patch,
                    )
                    if code:
                        raise SWEAdapterError("独立环境补丁应用失败：" + result)
                    code, result = workspace._run(
                        [
                            "cp",
                            str(script_path.resolve()),
                            workspace.name + ":/tmp/official-eval.sh",
                        ]
                    )
                    if code:
                        raise SWEAdapterError("注入终局裁判失败：" + result)
                    code, result = workspace._run(
                        [
                            "exec",
                            "--workdir=/testbed",
                            workspace.name,
                            "/bin/bash",
                            "/tmp/official-eval.sh",
                        ]
                    )
                    log_path.write_text(result)
                    metadata.update(executed=True, process_exit_code=code)
            finally:
                metadata["container_name"] = workspace.name
                metadata["cleanup_errors"] = workspace.cleanup_errors
                metadata["resource_cleanup_verified"] = (
                    not workspace.active and not workspace.cleanup_errors
                )
            _official_helper(
                official_checkout, "grade", data_path, prediction_path, log_path, report_path
            )
            reports = json.loads(report_path.read_text())
            report = reports.get(instance.instance_id)
            if not isinstance(report, dict) or not isinstance(report.get("resolved"), bool):
                raise SWEAdapterError("官方日志解析器未产生有效resolved字段")
            metadata["reports"] = reports
            return metadata
        except BaseException as exc:
            metadata["error"] = {
                "type": type(exc).__name__,
                "message": str(exc),
                "notes": getattr(exc, "__notes__", []),
            }
            raise
        finally:
            (output / "official_result.json").write_text(
                json.dumps(metadata, ensure_ascii=False, indent=2)
            )


def main() -> None:
    parser = argparse.ArgumentParser(description="SWE-bench适配预检与固定子集")
    parser.add_argument("--preflight", action="store_true")
    parser.add_argument("--official-checkout", type=Path)
    parser.add_argument("--dataset-jsonl", type=Path)
    parser.add_argument("--freeze", type=Path)
    parser.add_argument("--revision", default=DATASET_REVISION)
    args = parser.parse_args()
    if args.preflight:
        print(json.dumps(preflight(args.official_checkout), ensure_ascii=False, indent=2))
    elif args.freeze and args.dataset_jsonl:
        print(
            json.dumps(
                freeze_subsets(load_instances(args.dataset_jsonl, args.revision), args.freeze),
                ensure_ascii=False,
                indent=2,
            )
        )
    else:
        parser.error("请选择--preflight或--dataset-jsonl与--freeze")


def validate_image_audit(
    path: Path | None, instance: SWEInstance, image_digest: str
) -> dict[str, Any]:
    """校验控制器提供的人工审计声明；该声明不是自动扫描证明。"""
    if path is None:
        raise SWEAdapterError("官方实例镜像的隐藏材料尚未在真实Docker中审计；缺少人工审计声明")
    if not re.fullmatch(r"sha256:[0-9a-f]{64}", image_digest):
        raise SWEAdapterError("实际镜像摘要非法")
    try:
        manifest = json.loads(path.read_text())
        if manifest["schema_version"] != 1 or not isinstance(manifest["images"], list):
            raise ValueError("审计结构不合法")
        matches = [
            value for value in manifest["images"] if value.get("image_digest") == image_digest
        ]
        if len(matches) != 1:
            raise ValueError("未找到唯一实际镜像审计记录")
        receipt = matches[0]
        if receipt["official_commit"] != OFFICIAL_COMMIT or not _SHA.fullmatch(
            receipt["recipe_commit"]
        ):
            raise ValueError("构建来源未固定")
        if receipt["hidden_materials_absent"] is not True:
            raise ValueError("没有确认隐藏材料隔离")
        if (
            not isinstance(receipt["instance_ids"], list)
            or instance.instance_id not in receipt["instance_ids"]
        ):
            raise ValueError("审计不覆盖当前实例")
        if not receipt["provenance"].strip() or not receipt["auditor"].strip():
            raise ValueError("缺少构建来源或审计责任人")
        when = datetime.fromisoformat(receipt["checked_at"].replace("Z", "+00:00"))
        if when.tzinfo is None:
            raise ValueError("审计时间必须有时区")
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
        raise SWEAdapterError("镜像人工审计声明无效：" + str(exc)) from exc
    return {
        "type": "human_attestation_not_automatic_proof",
        "receipt": receipt,
        "manifest_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    }


class SWEAgentTask(BaseModel):
    """只供策略消费的公开结构，不含最终测试、正确补丁或失败测试标签。"""

    model_config = ConfigDict(extra="forbid", frozen=True)
    task_id: str
    issue: str
    version: str
    image: str
    sources: dict[str, str]


def run_repair(
    instance: SWEInstance,
    settings: Settings,
    *,
    repository: Path,
    source_paths: list[str],
    visible_command: list[str],
    dataset_path: Path,
    official_checkout: Path,
    output: Path,
    task_repo: Path | None = None,
    paid_authorized: bool = False,
    image_audit_path: Path | None = None,
    expected_image_digest: str | None = None,
) -> dict[str, Any]:
    """有明确费用授权才生成补丁；终局仅调用官方裁判，不将自建测试称作官方分数。

    当前策略桥接提供固定源码范围和原仓库pytest可见命令，不能任意安装依赖、
    处理二进制/链接或自由Shell（命令解释器）；不支持的实例明确失败。
    """
    if paid_authorized is not True:
        raise SWEAdapterError("真实模型修复需要本次评测的明确费用授权")
    selected = load_instances(dataset_path, instance.dataset_revision, [instance.instance_id])[0]
    if selected.public() != instance.public():
        raise SWEAdapterError("控制器数据快照与所选实例不一致")
    state = preflight(official_checkout, safe_final_only=True)
    if not state["ready"]:
        raise SWEAdapterError("；".join(state["blockers"]))
    if image_audit_path is None:
        raise SWEAdapterError("官方实例镜像的隐藏材料尚未在真实Docker中审计；缺少人工审计声明")
    from typing import cast

    from langchain.chat_models import init_chat_model

    from agents.runtime import StrategyContext, get_strategy
    from agents.tools import make_tools
    from algorithms.budget import BudgetCallback, ExecutionBudget
    from algorithms.contracts import TaskSpec
    from memory.context_selector import ContextSelector
    from memory.episodic_memory import EpisodicMemory
    from memory.trajectory import Trajectory

    output.mkdir(parents=True, exist_ok=False)
    budget = ExecutionBudget(
        settings.max_model_calls,
        settings.max_tool_calls,
        settings.max_total_tokens,
        settings.total_timeout_seconds,
    )
    trace = Trajectory(output / "trajectory.jsonl")
    official: dict[str, Any] | None = None
    try:
        with SWEWorkspace(
            settings,
            instance,
            repository=repository,
            source_paths=source_paths,
            visible_command=visible_command,
        ) as workspace:
            actual_image = str(workspace.metadata["resolved_image"])
            if expected_image_digest is not None and actual_image != expected_image_digest:
                raise SWEAdapterError("实际镜像摘要与已授权实验不一致")
            audit = validate_image_audit(image_audit_path, instance, actual_image)
            workspace.metadata["image_audit"] = audit
            sources = workspace.export_sources()
            task = SWEAgentTask(
                task_id=instance.instance_id,
                issue=instance.problem_statement,
                version=instance.dataset_revision,
                image=instance.image,
                sources=sources,
            )
            trace.record(
                "run_start",
                benchmark="swebench_subset",
                task=task.model_dump(exclude={"sources"}),
                environment=workspace.metadata,
                source_paths=source_paths,
                visible_command=visible_command,
                settings=settings.model_dump(),
            )
            (output / "metadata.json").write_text(json.dumps(workspace.metadata, indent=2))

            def visible() -> dict[str, Any]:
                budget.consume_tool(kind="verification")
                feedback = workspace.run_visible_tests()
                budget.check()
                trace.record("visible_verification", **feedback)
                return feedback

            def static() -> dict[str, Any]:
                budget.consume_tool(kind="verification")
                feedback = workspace.check_syntax()
                budget.check()
                trace.record("static_verification", **feedback)
                return feedback

            def capture() -> dict[str, str]:
                budget.consume_tool(kind="export")
                return workspace.export_sources()

            def final() -> dict[str, Any]:
                nonlocal official
                budget.consume_tool(kind="export")
                patch = workspace.export_patch()
                (output / "final.patch").write_text(patch)
                predictions = output / "predictions.jsonl"
                write_prediction(
                    predictions,
                    instance_id=instance.instance_id,
                    model_name=settings.model,
                    patch=patch,
                )
                budget.consume_tool(kind="verification")
                official = safe_official_grade(
                    instance,
                    settings,
                    repository=repository,
                    source_paths=source_paths,
                    visible_command=visible_command,
                    patch=patch,
                    model_name=settings.model,
                    official_checkout=official_checkout,
                    output=output / "official",
                    expected_image_digest=actual_image,
                )
                report = official["reports"].get(instance.instance_id)
                if not isinstance(report, dict) or not isinstance(report.get("resolved"), bool):
                    raise SWEAdapterError("官方裁判未产生有效实例结果，不可用退出码替代")
                # 这次调用之后策略只能结束，不能再使用隐藏反馈修复。
                return {
                    "exit_code": 0 if report["resolved"] else 1,
                    "resolved": report["resolved"],
                    "benchmark": "swebench_subset",
                }

            initial = visible()
            trace.record("initial_verification", **initial)
            if initial["exit_code"] not in (0, 1):
                raise SWEAdapterError("初始可见测试无法正常运行")
            model = init_chat_model(
                settings.model,
                temperature=0,
                max_tokens=settings.max_output_tokens,
                timeout=settings.model_timeout_seconds,
                max_retries=0,
            )
            context = StrategyContext(
                task=cast(TaskSpec, task),
                model=model,
                tools=make_tools(workspace),
                settings=settings,
                budget=budget,
                callbacks=[trace, BudgetCallback(budget)],
                trace=trace,
                verify_visible=visible,
                verify_final=final,
                check_static=static,
                capture_sources=capture,
                memory=EpisodicMemory(output / "memory.jsonl"),
            )
            if settings.memory_enabled:
                context.context_selector = ContextSelector(
                    settings.context_token_budget, mode=settings.memory_strategy
                )
            result = get_strategy(settings.strategy).run(context)
        budget.check()
        value = {
            "algorithm_result": result.model_dump(mode="json"),
            "official": official,
            "benchmark": "swebench_subset",
            "dataset_revision": instance.dataset_revision,
            "budget": budget.snapshot(),
        }
        (output / "result.json").write_text(json.dumps(value, ensure_ascii=False, indent=2))
        return value
    except Exception as exc:
        from algorithms.react import BudgetExceeded

        failure = {
            "status": "budget_exhausted" if isinstance(exc, BudgetExceeded) else "error",
            "error_type": type(exc).__name__,
            "error": str(exc),
            "notes": getattr(exc, "__notes__", []),
            "budget": budget.snapshot(),
            "official": official,
            "benchmark": "swebench_subset",
            "dataset_revision": instance.dataset_revision,
        }
        try:
            trace.record("run_error", **failure)
            (output / "result.json").write_text(json.dumps(failure, ensure_ascii=False, indent=2))
        except Exception as record_error:
            exc.add_note(f"失败记录写入异常：{record_error}")
        raise
    finally:
        trace.close()


if __name__ == "__main__":
    main()
