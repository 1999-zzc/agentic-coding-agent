def sum_to(n: int) -> int:
    """返回从 1 到 n（包含 n）的整数之和；n 不得为负数。"""
    if n < 0:
        raise ValueError("n must be non-negative")
    return sum(range(1, n))
