"""Split tasks and calibrate offline group sampling."""

from collections import deque
import json
import math

from rlvr.prompting import prompt_hash

_VALID_SPLITS = frozenset({"train_pool", "dev", "heldout"})
_SPLIT_PRIORITY = {"heldout": 0, "dev": 1, "train_pool": 2}


def _is_valid_int(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_nonempty_str(value) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _tokenize_expr(expr: str) -> list[tuple[str, str, int, int]]:
    tokens = []
    i = 0
    n = len(expr)
    while i < n:
        ch = expr[i]
        if ch.isascii() and ch.isspace():
            i += 1
        elif ch in "+-*()":
            tokens.append((ch, ch, i, i + 1))
            i += 1
        elif "0" <= ch <= "9":
            start = i
            while i < n and "0" <= expr[i] <= "9":
                i += 1
            tokens.append(("INT", expr[start:i], start, i))
        else:
            raise ValueError(f"Ký tự không hợp lệ trong biểu thức: {ch!r}")
    return tokens


def expr_fingerprint(expr: str) -> str:
    """Trả biểu thức chuẩn hóa dưới dạng chuỗi, xem slide 88.

    Nhận chuỗi gồm literal số nguyên thập phân ASCII, dấu âm liền trước
    literal, phép nhị phân +, - và *, ngoặc tròn và khoảng trắng. Áp thứ tự
    ưu tiên thông thường, kết hợp trái (left-associative). Chuẩn hóa literal qua giá trị nguyên.
    Bao mỗi nút nhị phân bằng ngoặc, bỏ khoảng trắng, sắp từ điển hai chuỗi
    con đã chuẩn hóa với + và *, giữ thứ tự với -. Giữ nguyên cấu trúc cây
    và không rút gọn giá trị. Chuỗi sai cú pháp hoặc toán tử ngoài miền
    gây ValueError, đối số không phải str gây TypeError.
    Ví dụ 3*(4+7) và (7+4)*3 đều cho ((4+7)*3).
    """
    if not isinstance(expr, str):
        raise TypeError("Biểu thức phải là str.")
    tokens = _tokenize_expr(expr)
    if not tokens:
        raise ValueError("Biểu thức rỗng.")
    pos = 0

    def parse_expr():
        node = parse_term()
        while pos < len(tokens) and tokens[pos][0] in {"+", "-"}:
            op = tokens[pos][0]
            consume()
            right = parse_term()
            node = (op, node, right)
        return node

    def parse_term():
        node = parse_factor()
        while pos < len(tokens) and tokens[pos][0] == "*":
            consume()
            right = parse_factor()
            node = ("*", node, right)
        return node

    def parse_factor():
        if pos >= len(tokens):
            raise ValueError("Biểu thức kết thúc đột ngột.")
        kind, text, _, end = tokens[pos]
        if kind == "(":
            consume()
            node = parse_expr()
            if pos >= len(tokens) or tokens[pos][0] != ")":
                raise ValueError("Thiếu ngoặc đóng.")
            consume()
            return node
        if kind == "-":
            consume()
            if pos >= len(tokens) or tokens[pos][0] != "INT" or tokens[pos][2] != end:
                raise ValueError("Dấu âm phải nằm liền trước literal số nguyên.")
            val = -int(tokens[pos][1])
            consume()
            return val
        if kind == "INT":
            consume()
            return int(text)
        raise ValueError(f"Token không mong đợi: {text!r}")

    def consume():
        nonlocal pos
        pos += 1

    tree = parse_expr()
    if pos != len(tokens):
        raise ValueError("Dư token sau biểu thức.")

    def canonical(node) -> str:
        if isinstance(node, int):
            return str(node)
        op, left, right = node
        left_str = canonical(left)
        right_str = canonical(right)
        if op in {"+", "*"} and right_str < left_str:
            left_str, right_str = right_str, left_str
        return f"({left_str}{op}{right_str})"

    return canonical(tree)


def _validate_prompt(prompt) -> str:
    if not isinstance(prompt, list) or not prompt:
        raise ValueError("Prompt phải là danh sách message khác rỗng.")
    for msg in prompt:
        if not isinstance(msg, dict) or not isinstance(msg.get("content"), str):
            raise ValueError("Mỗi message phải là dict có content kiểu str.")
        if "role" in msg and msg["role"] is not None and not isinstance(msg["role"], str):
            raise ValueError("Role của message phải là str.")
    try:
        json.dumps(prompt, ensure_ascii=False, allow_nan=False)
    except (TypeError, ValueError) as error:
        raise ValueError("Prompt không tuần tự hóa được sang JSON.") from error
    return prompt_hash(prompt)


def build_splits(rows: list[dict], heldout_families: tuple[str, ...]) -> dict[str, list[dict]]:
    """Chia bài theo họ và loại trùng, xem slide 88 và 95.

    Mỗi dict có id và family là str khác rỗng, expr là chuỗi biểu thức,
    prompt là danh sách message và split thuộc train_pool, dev, heldout.
    Trả ba khóa theo thứ tự train_pool, dev, heldout, kể cả split rỗng.
    Họ trong heldout_families luôn vào heldout. Họ khác phải có split
    train_pool hoặc dev. Dữ liệu sai cấu trúc hoặc split sai gây ValueError.
    Duyệt theo id tăng dần. Nếu trùng id, prompt SHA-256 hoặc fingerprint
    với bài đã giữ ở bất kỳ split nào, bỏ bài sau. Với cùng id, ưu tiên
    heldout rồi dev rồi train_pool, sau đó sắp tăng theo JSON chuẩn của cả
    dòng (ensure_ascii=False, sort_keys=True). Bài trả về giữ nguyên các
    trường, gồm cả trường split đầu vào. Không sửa rows.
    Ví dụ hai dòng train có expr 3*4 và 4*3, id a1 và a2, giữ a1.
    """
    if not isinstance(rows, list):
        raise ValueError("rows phải là list.")
    if isinstance(heldout_families, str) or not isinstance(heldout_families, (tuple, list, set, frozenset)):
        raise ValueError("heldout_families phải là tập hợp tên họ.")
    heldout_set = set()
    for fam in heldout_families:
        if not _is_nonempty_str(fam):
            raise ValueError("Tên họ heldout phải là str khác rỗng.")
        heldout_set.add(fam)

    prepared = []
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Mỗi dòng phải là dict.")
        row_id = row.get("id")
        family = row.get("family")
        expr = row.get("expr")
        split = row.get("split")
        if not _is_nonempty_str(row_id) or not _is_nonempty_str(family):
            raise ValueError("id và family phải là str khác rỗng.")
        if not isinstance(expr, str):
            raise ValueError("expr phải là str.")
        if not isinstance(split, str) or split not in _VALID_SPLITS:
            raise ValueError(f"split không hợp lệ: {split!r}")
        target_split = "heldout" if family in heldout_set else split
        if family not in heldout_set and split == "heldout":
            raise ValueError("Họ ngoài heldout_families không được có split heldout.")
        fp = expr_fingerprint(expr)
        p_hash = _validate_prompt(row.get("prompt"))
        try:
            canonical_json = json.dumps(row, ensure_ascii=False, sort_keys=True, allow_nan=False)
        except (TypeError, ValueError) as error:
            raise ValueError("Dòng chứa dữ liệu không hợp lệ.") from error
        prepared.append((row_id, _SPLIT_PRIORITY[target_split], _SPLIT_PRIORITY[split], canonical_json,
                         row, target_split, p_hash, fp))

    prepared.sort(key=lambda item: (item[0], item[1], item[2], item[3]))
    result = {"train_pool": [], "dev": [], "heldout": []}
    seen_ids, seen_prompts, seen_fps = set(), set(), set()
    for row_id, _, _, _, row, target_split, p_hash, fp in prepared:
        if row_id in seen_ids or p_hash in seen_prompts or fp in seen_fps:
            continue
        seen_ids.add(row_id)
        seen_prompts.add(p_hash)
        seen_fps.add(fp)
        result[target_split].append(row)
    return result


def zero_std_prob(p: float, G: int) -> float:
    """Trả xác suất cả nhóm là zero-std (mọi completion cùng reward), xem slide 57 và 62.

    p là số hữu hạn trong [0, 1], G là int ít nhất 1. Từ chối bool hoặc
    dữ liệu ngoài miền bằng ValueError. Giả định G lượt Bernoulli độc lập
    có cùng p. Trả float là xác suất toàn đúng cộng xác suất toàn sai.
    p bằng 0 hoặc 1, hoặc G bằng 1, cho 1.0. Với p=0.5 và G=8, trả 0.0078125.
    """
    if isinstance(p, bool) or not isinstance(p, (int, float)) or not math.isfinite(p) or not (0.0 <= p <= 1.0):
        raise ValueError("p phải là số hữu hạn trong [0, 1].")
    if not _is_valid_int(G) or G < 1:
        raise ValueError("G phải là int dương.")
    p = float(p)
    if G == 1 or p == 0.0 or p == 1.0:
        return 1.0
    return float(p ** G + (1.0 - p) ** G)


def _validate_passrates(passrates) -> list[dict]:
    if not isinstance(passrates, list):
        raise ValueError("passrates phải là list.")
    seen_ids = set()
    for row in passrates:
        if not isinstance(row, dict):
            raise ValueError("Mỗi dòng passrate phải là dict.")
        row_id = row.get("id")
        family = row.get("family")
        c = row.get("c")
        if not _is_nonempty_str(row_id) or not _is_nonempty_str(family):
            raise ValueError("id và family phải là str khác rỗng.")
        if row_id in seen_ids:
            raise ValueError(f"ID bị trùng trong passrates: {row_id}")
        seen_ids.add(row_id)
        if not _is_valid_int(c) or not (0 <= c <= 8):
            raise ValueError("c phải là int từ 0 đến 8.")
        if "n" in row and (not _is_valid_int(row["n"]) or row["n"] != 8):
            raise ValueError("Trường n nếu có phải bằng 8.")
    return passrates


def select_training_ids(passrates: list[dict], n: int = 240, lo: int = 1, hi: int = 7,
                        per_family: bool = True) -> list[str]:
    """Chọn danh sách ID train DAPO, xem slide 62 và 95.

    Mỗi dòng có id duy nhất và family khác rỗng (str), c là int từ 0
    đến 8; trường "n" của dòng, nếu có, phải bằng 8. Tham số n (số ID cần
    lấy) là int không âm,
    lo và hi là int thỏa 0 ≤ lo ≤ hi ≤ 8, per_family là bool. Giá trị
    bool không hợp lệ ở các trường số nguyên. Dữ liệu sai, ID trùng hoặc
    số dòng đủ điều kiện nhỏ hơn n gây ValueError. n=0 trả danh sách rỗng.
    Giữ lo ≤ c ≤ hi, xếp tăng theo (abs(c-4), id). Nếu per_family=True,
    duyệt luân phiên (round-robin) các họ theo tên tăng dần, lấy một ID đứng đầu mỗi họ
    trong mỗi vòng, bỏ qua họ đã hết. Giữ thứ tự lấy trong kết quả.
    Ví dụ họ a có a1 c=5 và a2 c=4, họ b có b1 c=1 và b2 c=4.
    Với n=4 và cân bằng theo họ, trả [a2, b2, a1, b1].
    """
    if not _is_valid_int(n) or n < 0:
        raise ValueError("n phải là int không âm.")
    if not _is_valid_int(lo) or not _is_valid_int(hi) or not (0 <= lo <= hi <= 8):
        raise ValueError("lo và hi phải thỏa 0 <= lo <= hi <= 8.")
    if type(per_family) is not bool:
        raise ValueError("per_family phải là bool.")
    _validate_passrates(passrates)

    eligible = [row for row in passrates if lo <= row["c"] <= hi]
    eligible.sort(key=lambda row: (abs(row["c"] - 4), row["id"]))
    if len(eligible) < n:
        raise ValueError("Không đủ bài thỏa điều kiện để chọn.")
    if n == 0:
        return []
    if not per_family:
        return [row["id"] for row in eligible[:n]]

    by_family = {}
    for row in eligible:
        by_family.setdefault(row["family"], deque()).append(row["id"])
    families = sorted(by_family)
    selected = []
    while len(selected) < n:
        for family in families:
            if by_family[family]:
                selected.append(by_family[family].popleft())
                if len(selected) == n:
                    break
    return selected


def predict_zero_std(passrates: list[dict], ids: list[str], G: int = 8) -> float:
    """Trả trung bình dự đoán zero-std theo ID, xem slide 57.

    Dùng id, family, c và n tùy chọn như select_training_ids, G như
    zero_std_prob. Chuyển c thành p=c/8 và gán cùng trọng số cho mỗi ID
    được yêu cầu. ID thiếu, ID lặp trong bất kỳ đầu vào nào hoặc dữ liệu
    ngoài miền gây ValueError. Danh sách ID rỗng trả 0.0.
    Ví dụ một ID có c=4 với G=8 cho 0.0078125.
    """
    if not _is_valid_int(G) or G < 1:
        raise ValueError("G phải là int dương.")
    _validate_passrates(passrates)
    if not isinstance(ids, list):
        raise ValueError("ids phải là list.")
    by_id = {row["id"]: row["c"] for row in passrates}
    seen = set()
    for task_id in ids:
        if not _is_nonempty_str(task_id):
            raise ValueError("Mỗi ID phải là str khác rỗng.")
        if task_id in seen:
            raise ValueError(f"ID bị lặp trong ids: {task_id}")
        if task_id not in by_id:
            raise ValueError(f"Thiếu ID trong passrates: {task_id}")
        seen.add(task_id)
    if not ids:
        return 0.0
    total = sum(zero_std_prob(by_id[task_id] / 8.0, G) for task_id in ids)
    return float(total / len(ids))
