"""Phase 1 受限工具；所有目标代码访问都在容器中完成。"""

from langchain_core.tools import BaseTool, tool

from sandbox.docker import DockerSandbox, SandboxError


def make_tools(sandbox: DockerSandbox) -> list[BaseTool]:
    def operation(op: str, **values: str) -> dict:
        try:
            return sandbox.operation(op, **values)
        except SandboxError as exc:
            return {"error": str(exc)}

    @tool
    def list_files() -> dict:
        """列出容器工作区中的 Python 源文件。"""
        return operation("list")

    @tool
    def read_source(path: str) -> dict:
        """读取容器工作区内的 Python 源文件，使用相对路径。"""
        return operation("read", path=path)

    @tool
    def search_source(query: str) -> dict:
        """在容器工作区的 Python 源码中搜索字面字符串。"""
        return operation("search", query=query)

    @tool
    def replace_source(path: str, old: str, new: str) -> dict:
        """将源码中唯一的 old 替换为 new；拒绝空或不唯一的 old。"""
        return operation("replace", path=path, old=old, new=new)

    @tool
    def run_tests() -> dict:
        """在受限容器中执行固定且只读的 pytest 验收测试。"""
        try:
            return sandbox.run_tests()
        except SandboxError as exc:
            return {"error": str(exc)}

    return [list_files, read_source, search_source, replace_source, run_tests]
