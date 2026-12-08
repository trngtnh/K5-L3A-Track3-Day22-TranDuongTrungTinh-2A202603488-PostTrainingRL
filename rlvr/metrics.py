"""Pass-at-k and paired, family-stratified intervals."""

from collections import defaultdict
from decimal import Decimal
import math
import random


def _is_valid_int(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_finite_number(value) -> bool:
    return not isinstance(value, bool) and isinstance(value, (int, float)) and math.isfinite(value)


def _is_nonempty_str(value) -> bool:
    return isinstance(value, str) and bool(value.strip())


def pass_at_k(n: int, c: int, k: int) -> float:
    """Trả ước lượng pass@k, xem slide 89–90.

    n, c, k là int, không nhận bool. Đòi 1 ≤ k ≤ n và 0 ≤ c ≤ n,
    ngoài miền gây ValueError. Lấy một trừ xác suất rút k mẫu sai
    không hoàn lại trong n mẫu có c đúng, xác suất đó bằng 0 khi n-c < k.
    Trả float. Ví dụ n=4, c=2, k=2 cho 5/6.
    """
    if not (_is_valid_int(n) and _is_valid_int(c) and _is_valid_int(k)):
        raise ValueError("n, c và k phải là int.")
    if n < 1 or not (1 <= k <= n) or not (0 <= c <= n):
        raise ValueError("n, c và k ngoài miền hợp lệ.")
    if n - c < k:
        return 1.0
    return float(1.0 - math.comb(n - c, k) / math.comb(n, k))


def paired_bootstrap(a: dict[str, float], b: dict[str, float], families: dict[str, str],
                     iters: int = 2000, seed: int = 2209) -> tuple[float, float, float]:
    """Trả (mean(a-b), lo 95%, hi 95%), xem slide 90 và 93.

    Ba dict phải có cùng tập ID str khác rỗng và ít nhất một ID. a và b
    chứa số hữu hạn, families chứa tên họ str khác rỗng. iters là int
    dương, seed là int, không nhận bool cho tham số số. Đầu vào sai gây
    ValueError. Sắp họ rồi ID theo thứ tự từ điển. Trong mỗi vòng, từ
    cùng một random.Random(seed), mỗi họ m ID lấy m lần với hoàn lại
    bằng randrange(m), dùng cùng ID cho a và b. Tính trung bình delta
    trên toàn bộ ID đã lấy, nên họ góp theo số ID của nó. Điểm ước lượng
    dùng toàn bộ cặp gốc, không lấy trung bình các vòng.
    Sắp các trung bình vòng, dùng chỉ số zero-based ceil(p*iters)-1 với
    p=0.025 và 0.975, không nội suy hay làm tròn giá trị trả về. Với
    2000 vòng, chỉ số là 49 và 1949. Nếu mọi delta là 0.25, cả ba số
    trả về đều bằng 0.25, kể cả họ một phần tử.
    """
    if not (isinstance(a, dict) and isinstance(b, dict) and isinstance(families, dict)):
        raise ValueError("a, b và families phải là dict.")
    if not a or a.keys() != b.keys() or a.keys() != families.keys():
        raise ValueError("a, b và families phải khác rỗng và có cùng tập ID.")
    if not _is_valid_int(iters) or iters <= 0:
        raise ValueError("iters phải là int dương.")
    if not _is_valid_int(seed):
        raise ValueError("seed phải là int.")

    by_family = defaultdict(list)
    all_deltas = []
    for task_id in sorted(a.keys()):
        if not _is_nonempty_str(task_id):
            raise ValueError("ID phải là str khác rỗng.")
        val_a = a[task_id]
        val_b = b[task_id]
        family = families[task_id]
        if not _is_finite_number(val_a) or not _is_finite_number(val_b):
            raise ValueError("Giá trị trong a và b phải là số hữu hạn.")
        if not _is_nonempty_str(family):
            raise ValueError("Tên họ phải là str khác rỗng.")
        delta = float(val_a) - float(val_b)
        by_family[family].append(delta)
        all_deltas.append(delta)

    sorted_families = [by_family[family] for family in sorted(by_family)]
    n_total = len(all_deltas)
    point_estimate = float(math.fsum(all_deltas) / n_total)

    rng = random.Random(seed)
    boot_means = []
    for _ in range(iters):
        drawn = []
        for fam_deltas in sorted_families:
            m = len(fam_deltas)
            for _ in range(m):
                drawn.append(fam_deltas[rng.randrange(m)])
        boot_means.append(float(math.fsum(drawn) / n_total))

    boot_means.sort()
    lo_idx = max(0, min(iters - 1, math.ceil(Decimal("0.025") * iters) - 1))
    hi_idx = max(0, min(iters - 1, math.ceil(Decimal("0.975") * iters) - 1))
    return (point_estimate, float(boot_means[lo_idx]), float(boot_means[hi_idx]))


def summarize(rows: list[dict], k_list=(1, 4)) -> dict:
    """Gộp completion đã chấm theo checkpoint và họ, xem slide 87–91.

    Mỗi dòng có checkpoint, family, id là str khác rỗng, sample_idx
    int không âm, greedy/formatted/truncated là bool, correct là int 0
    hoặc 1, length là int không âm. Mỗi cặp checkpoint và id có một họ,
    ít nhất một mẫu thường và đúng một greedy. Không trùng sample_idx
    trong cặp. k_list là dãy int dương duy nhất, k ≤ số mẫu thường của
    mọi cặp. Schema hoặc miền sai gây ValueError. Rows rỗng trả {}.
    Trả dict checkpoint theo thứ tự tên. Mỗi checkpoint có pass_at_<k>
    (trung bình đều pass@k của từng id trên mẫu thường), greedy_accuracy
    (trung bình correct trên greedy), format_rate, truncation_rate và
    mean_length (trung bình đều trên mọi dòng gồm greedy), và by_family.
    by_family sắp theo tên họ và dùng các khóa số tương tự trên mỗi họ.
    Không làm tròn. Ví dụ bốn mẫu thường, hai correct, một greedy đúng
    có pass_at_1=0.5, pass_at_4=1.0 và greedy_accuracy=1.0.
    """
    if not isinstance(k_list, (tuple, list)):
        raise ValueError("k_list phải là tuple hoặc list.")
    for k in k_list:
        if not _is_valid_int(k) or k <= 0:
            raise ValueError("Mỗi giá trị trong k_list phải là int dương.")
    if len(set(k_list)) != len(k_list):
        raise ValueError("k_list không được chứa giá trị trùng lặp.")
    if not isinstance(rows, list):
        raise ValueError("rows phải là list.")
    if not rows:
        return {}

    grouped = defaultdict(lambda: defaultdict(list))
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Mỗi dòng phải là dict.")
        checkpoint = row.get("checkpoint")
        family = row.get("family")
        task_id = row.get("id")
        sample_idx = row.get("sample_idx")
        greedy = row.get("greedy")
        formatted = row.get("formatted")
        truncated = row.get("truncated")
        correct = row.get("correct")
        length = row.get("length")
        if not (_is_nonempty_str(checkpoint) and _is_nonempty_str(family) and _is_nonempty_str(task_id)):
            raise ValueError("checkpoint, family và id phải là str khác rỗng.")
        if not _is_valid_int(sample_idx) or sample_idx < 0:
            raise ValueError("sample_idx phải là int không âm.")
        if type(greedy) is not bool or type(formatted) is not bool or type(truncated) is not bool:
            raise ValueError("greedy, formatted và truncated phải là bool.")
        if type(correct) is not int or correct not in (0, 1):
            raise ValueError("correct phải là int 0 hoặc 1.")
        if not _is_valid_int(length) or length < 0:
            raise ValueError("length phải là int không âm.")
        grouped[checkpoint][task_id].append(row)

    max_k = max(k_list) if k_list else 0
    for checkpoint, by_id in grouped.items():
        for task_id, task_rows in by_id.items():
            if len({r["family"] for r in task_rows}) != 1:
                raise ValueError(f"Cặp {(checkpoint, task_id)} phải thuộc một họ duy nhất.")
            sample_indices = [r["sample_idx"] for r in task_rows]
            if len(set(sample_indices)) != len(sample_indices):
                raise ValueError(f"Trùng sample_idx trong {(checkpoint, task_id)}.")
            greedy_count = sum(1 for r in task_rows if r["greedy"])
            sampled_count = len(task_rows) - greedy_count
            if greedy_count != 1 or sampled_count < 1 or sampled_count < max_k:
                raise ValueError(f"Cặp {(checkpoint, task_id)} không đủ mẫu thường hoặc thiếu/dư greedy.")

    def compute_bucket(task_groups: list[list[dict]]) -> dict:
        all_rows = [r for grp in task_groups for r in grp]
        greedy_rows = [r for r in all_rows if r["greedy"]]
        metrics = {}
        for k in k_list:
            per_task = []
            for grp in task_groups:
                sampled = [r for r in grp if not r["greedy"]]
                c = sum(r["correct"] for r in sampled)
                per_task.append(pass_at_k(len(sampled), c, k))
            metrics[f"pass_at_{k}"] = float(math.fsum(per_task) / len(per_task))
        metrics["greedy_accuracy"] = float(math.fsum(r["correct"] for r in greedy_rows) / len(greedy_rows))
        metrics["format_rate"] = float(math.fsum(1.0 if r["formatted"] else 0.0 for r in all_rows) / len(all_rows))
        metrics["truncation_rate"] = float(math.fsum(1.0 if r["truncated"] else 0.0 for r in all_rows) / len(all_rows))
        metrics["mean_length"] = float(math.fsum(r["length"] for r in all_rows) / len(all_rows))
        return metrics

    result = {}
    for checkpoint in sorted(grouped):
        by_id = grouped[checkpoint]
        all_tasks = list(by_id.values())
        by_family = defaultdict(list)
        for task_rows in all_tasks:
            by_family[task_rows[0]["family"]].append(task_rows)
        summary = compute_bucket(all_tasks)
        summary["by_family"] = {
            family: compute_bucket(by_family[family])
            for family in sorted(by_family)
        }
        result[checkpoint] = summary
    return result
