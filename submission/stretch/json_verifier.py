"""Bonus S3: Strict JSON output verifier for field `net_quantity`."""

import json
import re

_CANONICAL_INT_RE = re.compile(r"(?:0|-?[1-9][0-9]*)", re.ASCII)


def _reject_duplicate_keys(pairs: list[tuple[str, object]]) -> dict[str, object]:
    obj: dict[str, object] = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError(f"Duplicate JSON key: {key!r}")
        obj[key] = value
    return obj


def verify_json_net_quantity(
    text: str,
    answer: str,
    truncated: bool = False,
    *,
    allow_extra_keys: bool = True,
) -> float:
    """Chấm đầu ra JSON có trường `net_quantity` là số nguyên chuẩn.

    Yêu cầu:
    - text, answer là str; answer là số nguyên ASCII chuẩn C0; truncated là False.
    - text là một JSON object hợp lệ, không chứa khóa trùng lặp ở bất kỳ cấp nào.
    - Có trường `net_quantity` có kiểu đúng `int` (từ chối `bool`, `float`, `str`, `None`).
    - Nếu allow_extra_keys=False, chỉ cho phép duy nhất khóa `net_quantity`.
    - Giá trị str(net_quantity) khớp `answer`.
    """
    if (
        not isinstance(text, str)
        or not isinstance(answer, str)
        or type(truncated) is not bool
        or truncated
    ):
        return 0.0
    if not _CANONICAL_INT_RE.fullmatch(answer):
        return 0.0
    try:
        parsed = json.loads(text, object_pairs_hook=_reject_duplicate_keys)
    except (ValueError, TypeError, RecursionError):
        return 0.0
    if not isinstance(parsed, dict) or "net_quantity" not in parsed:
        return 0.0
    if not allow_extra_keys and set(parsed.keys()) != {"net_quantity"}:
        return 0.0
    quantity = parsed["net_quantity"]
    if type(quantity) is not int:
        return 0.0
    try:
        return 1.0 if str(quantity) == answer else 0.0
    except ValueError:
        return 0.0
