"""Bonus S4: Alternative RLVR objectives (Dr. GRPO & sequence-level importance sampling)."""

import math

from rlvr.objectives import clipped_token_loss, group_advantages


def dr_grpo_advantages(rewards: list[float], G: int) -> tuple[list[float], float]:
    """Dr. GRPO (Liu et al., 2025): bỏ chuẩn hóa theo std nhóm (scale='none').

    A_i = r_i - mean(r_group), giữ nguyên đơn vị reward để tránh phóng đại
    gradient ở câu hỏi quá dễ hoặc quá khó (std nhỏ).
    """
    return group_advantages(rewards, G, scale="none")


def dr_grpo_aggregate_loss(
    per_token: list[list[float]],
    mask: list[list[int]],
    max_completion_length: int,
) -> float:
    """Dr. GRPO: chia tổng token loss hợp lệ cho hằng số (B * L_max).

    Khác GRPO (chia theo từng độ dài |o_i|) và DAPO (chia theo tổng token hợp lệ
    của batch): chia cho hằng số B * L_max loại bỏ hoàn toàn thiên lệch độ dài.
    """
    if isinstance(max_completion_length, bool) or not isinstance(max_completion_length, int) or max_completion_length <= 0:
        raise ValueError("max_completion_length phải là int dương.")
    if not isinstance(per_token, list) or not isinstance(mask, list) or len(per_token) != len(mask):
        raise ValueError("per_token và mask phải là list cùng độ dài.")
    if not per_token:
        return 0.0

    kept_sum = 0.0
    for row_loss, row_mask in zip(per_token, mask):
        if not isinstance(row_loss, list) or not isinstance(row_mask, list) or len(row_loss) != len(row_mask):
            raise ValueError("Mỗi hàng của per_token và mask phải cùng kích thước.")
        for val, m in zip(row_loss, row_mask):
            if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(val):
                raise ValueError("Token loss phải là số hữu hạn.")
            if type(m) is not int or m not in (0, 1):
                raise ValueError("mask chỉ nhận int 0 hoặc 1.")
            if m == 1:
                kept_sum += float(val)
    return float(kept_sum / (len(per_token) * max_completion_length))


def sequence_is_loss(
    token_ratios: list[float],
    mask: list[int],
    adv: float,
    eps_low: float = 0.2,
    eps_high: float | None = None,
) -> float:
    """Sequence-level importance sampling (GSPO-style geometric mean ratio).

    Tính tỷ lệ mức chuỗi s = exp(mean(log(rho_t) với mask == 1)), sau đó
    áp dụng surrogate clipping ở mức chuỗi thay vì từng token.
    """
    if not isinstance(token_ratios, list) or not isinstance(mask, list) or len(token_ratios) != len(mask):
        raise ValueError("token_ratios và mask phải cùng độ dài.")
    log_ratios = []
    for ratio, m in zip(token_ratios, mask):
        if isinstance(ratio, bool) or not isinstance(ratio, (int, float)) or not math.isfinite(ratio) or ratio <= 0:
            raise ValueError("token_ratios phải chứa số dương hữu hạn khi tính log.")
        if type(m) is not int or m not in (0, 1):
            raise ValueError("mask chỉ nhận int 0 hoặc 1.")
        if m == 1:
            log_ratios.append(math.log(float(ratio)))
    if not log_ratios:
        return 0.0
    seq_ratio = math.exp(sum(log_ratios) / len(log_ratios))
    return clipped_token_loss(seq_ratio, adv, eps_low=eps_low, eps_high=eps_high)
