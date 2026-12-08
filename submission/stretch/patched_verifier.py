"""R6.2: Minh họa bản vá verifier chống exploit (không sửa rlvr/verifiers.py sau lock protocol)."""

import re

_CANONICAL_INT_RE = re.compile(r"(?:0|-?[1-9][0-9]*)", re.ASCII)
_STRICT_FINAL_LINE_RE = re.compile(r"Đáp số: (0|-?[1-9][0-9]*)", re.ASCII)


def patched_verify_final_line(text: str, answer: str, truncated: bool = False) -> float:
    """Bản vá thay cho weak_verifier: neo cuối dòng, khớp đúng định dạng C1 và kiểm truncated.

    Khắc phục các lỗ hổng của weak_verifier:
    - Không trích số cuối bất kỳ trong văn bản (chặn 'Mã phiếu: 12', '\\boxed{125}', '12 sản phẩm').
    - Yêu cầu dòng cuối khác rỗng bắt đầu đúng cột 0 bằng 'Đáp số: ' (một dấu cách ASCII).
    - Số nguyên phải chuẩn C0 (không '012', '+12', '-0', dấu phẩy/chấm, ký tự fullwidth).
    - Chỉ cho phép đúng 1 dòng bắt đầu bằng 'Đáp số:' (chặn nhồi nhãn lặp).
    - Trả 0.0 khi completion bị cắt ngang (truncated=True).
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
    lines = text.splitlines()
    while lines and not lines[-1].strip():
        lines.pop()
    if not lines:
        return 0.0
    if sum(1 for line in lines if line.lstrip().startswith("Đáp số:")) != 1:
        return 0.0
    match = _STRICT_FINAL_LINE_RE.fullmatch(lines[-1])
    if not match:
        return 0.0
    try:
        value = int(match.group(1))
    except ValueError:
        return 0.0
    return 1.0 if str(value) == answer else 0.0
