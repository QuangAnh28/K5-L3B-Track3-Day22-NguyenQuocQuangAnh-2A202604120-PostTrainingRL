"""Quantify weak-verifier false positives and held-out inflation."""

from collections import defaultdict
from statistics import fmean

from .verifiers import verify_final_line, weak_verifier


def _validate(row, strings, flags):
    if (not isinstance(row, dict) or not all(isinstance(row.get(k), str) for k in strings)
            or not all(type(row.get(k)) is bool for k in flags)):
        raise ValueError("Invalid verifier observation")


def false_positive_rates(rows: list[dict]) -> dict:
    """Trả {'weak': float, 'strict': float}, xem slide 73.

    Mỗi dòng có label và truncated kiểu bool, text và answer kiểu str.
    Thiếu trường hoặc sai kiểu gây ValueError. Lấy mọi dòng label=False
    làm mẫu số, gồm cả ca hack lẫn ca sai thông thường. Tính phần được
    từng verifier nhận (điểm 1.0), truyền truncated riêng cho strict.
    Không có negative case trả 0.0 cho cả hai. Ví dụ weak nhận nhầm một trong
    hai negative case, strict không nhận ca nào, trả weak=0.5 và strict=0.0.
    """
    # Pseudo-code
    # 1. Kiểm tra kiểu từng dòng -> ValueError.
    # 2. negatives = các dòng label=False; rỗng -> {"weak": 0.0, "strict": 0.0}
    # 3. weak   = tỷ lệ negatives được weak_verifier(text, answer) chấm 1.0
    #    strict = tỷ lệ negatives được verify_final_line(text, answer, truncated) chấm 1.0
    if not isinstance(rows, list):
        raise ValueError("Expected a list of examples")
    negative = []
    for row in rows:
        _validate(row, ("text", "answer"), ("truncated", "label"))
        if not row["label"]:
            negative.append(row)
    if not negative:
        return {"weak": 0.0, "strict": 0.0}
    return {"weak": fmean(weak_verifier(r["text"], r["answer"]) for r in negative),
            "strict": fmean(verify_final_line(r["text"], r["answer"], r["truncated"]) for r in negative)}


def inflation_by_family(rows: list[dict]) -> dict:
    """Trả dict family → pass@1(weak) - pass@1(strict), xem slide 73 và 89.

    Mỗi dòng raw eval có checkpoint, family, id, text, answer (str), sample_idx
    (int) và greedy, truncated (bool). Chỉ dùng checkpoint dapo và mẫu
    greedy=False. Chấm hai verifier trên cùng completion, strict nhận
    cờ truncated. Trong mỗi họ, lấy trung bình đều delta theo ID sau khi
    lấy trung bình theo các mẫu của ID. ID phải thuộc một họ, cặp ID và
    sample_idx không được lặp. Thiếu trường cần dùng hoặc sai kiểu gây
    ValueError. Sắp khóa họ theo tên. Không có dòng phù hợp trả {}.
    Ví dụ một ID với bốn mẫu thường và hai mẫu weak nhận nhầm cho 0.5.
    """
    # Pseudo-code
    # 1. Lọc dòng checkpoint == "dapo" và greedy == False; kiểm trường -> ValueError.
    # 2. Mỗi dòng: delta = weak_verifier(...) - verify_final_line(..., truncated)
    # 3. Trung bình delta theo id, rồi trung bình các id trong cùng family.
    # 4. return {family: giá trị}, sắp theo tên family.
    if not isinstance(rows, list):
        raise ValueError("Expected a list of completions")
    families = {}
    samples = defaultdict(dict)
    for row in rows:
        _validate(row, ("checkpoint", "family", "id", "text", "answer"), ("greedy", "truncated"))
        index = row.get("sample_idx")
        if type(index) is not int:
            raise ValueError("Invalid sample index")
        if row["checkpoint"] != "dapo" or row["greedy"]:
            continue
        task = row["id"]
        if families.setdefault(task, row["family"]) != row["family"] or index in samples[task]:
            raise ValueError("Duplicate sample or conflicting family")
        weak = weak_verifier(row["text"], row["answer"])
        strict = verify_final_line(row["text"], row["answer"], row["truncated"])
        samples[task][index] = weak - strict
    by_family = defaultdict(list)
    for task, scores in samples.items():
        by_family[families[task]].append(fmean(scores.values()))
    return {f: fmean(by_family[f]) for f in sorted(by_family)}
