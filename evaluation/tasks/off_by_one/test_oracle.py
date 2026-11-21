"""验收测试仅在容器内执行；宿主 pytest 不收集本目录。"""

import sys

import pytest

sys.path.insert(0, "/workspace")
from calculator import sum_to  # noqa: E402


@pytest.mark.parametrize("n, expected", [(0, 0), (1, 1), (5, 15), (10, 55)])
def test_sum(n: int, expected: int) -> None:
    assert sum_to(n) == expected


def test_negative() -> None:
    with pytest.raises(ValueError):
        sum_to(-1)
