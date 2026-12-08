"""Pass-at-k and paired, family-stratified intervals."""

import math
import random
from collections import defaultdict
from statistics import fmean

from .objectives import finite


def pass_at_k(n: int, c: int, k: int) -> float:
    """Trả ước lượng pass@k, xem slide 89–90.

    n, c, k là int, không nhận bool. Đòi 1 ≤ k ≤ n và 0 ≤ c ≤ n,
    ngoài miền gây ValueError. Lấy một trừ xác suất rút k mẫu sai
    không hoàn lại trong n mẫu có c đúng, xác suất đó bằng 0 khi n-c < k.
    Trả float. Ví dụ n=4, c=2, k=2 cho 5/6.
    """
    # Pseudo-code
    # 1. Kiểm tra miền -> ValueError.
    # 2. Nếu n - c < k: return 1.0
    # 3. return 1 - C(n - c, k) / C(n, k)      (math.comb)
    if any(type(x) is not int for x in (n, c, k)) or not 1 <= k <= n or not 0 <= c <= n:
        raise ValueError("Invalid sample counts")
    return 1.0 - math.comb(n - c, k) / math.comb(n, k)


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
    # Pseudo-code
    # 1. Kiểm tra ba dict cùng tập id, iters, seed -> ValueError.
    # 2. delta[id] = a[id] - b[id]; gom delta theo family (family và id đều sắp tăng).
    # 3. rng = random.Random(seed)
    # 4. Lặp iters vòng: trong mỗi family có m id, rút m lần rng.randrange(m)
    #    (có hoàn lại); trung bình mọi delta đã rút -> một giá trị của vòng.
    # 5. Sắp các giá trị vòng; lo, hi = phần tử thứ ceil(p * iters) - 1, p = 0.025 và 0.975.
    # 6. return (trung bình delta gốc, lo, hi)
    if (not all(isinstance(d, dict) for d in (a, b, families)) or not a or a.keys() != b.keys()
            or a.keys() != families.keys() or type(iters) is not int or iters <= 0 or type(seed) is not int):
        raise ValueError("Invalid paired sample or bootstrap parameters")
    if not all(isinstance(i, str) and i and isinstance(families[i], str) and families[i]
               and finite(a[i]) and finite(b[i]) for i in a):
        raise ValueError("Invalid paired observation")
    groups = defaultdict(list)
    for task in sorted(a):
        groups[families[task]].append(a[task] - b[task])
    strata = [groups[f] for f in sorted(groups)]
    rng = random.Random(seed)
    means = sorted(fmean(group[rng.randrange(len(group))] for group in strata for _ in group)
                   for _ in range(iters))
    return (fmean(x for group in strata for x in group),
            means[math.ceil(.025 * iters) - 1], means[math.ceil(.975 * iters) - 1])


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
    # Pseudo-code
    # 1. Kiểm tra schema và miền -> ValueError. rows rỗng -> {}.
    # 2. Gom rows theo checkpoint. Với mỗi checkpoint (và với mỗi family trong by_family):
    #        pass_at_k: với mỗi id, n = số mẫu thường (greedy=False), c = số đúng;
    #                   trung bình pass_at_k(n, c, k) trên các id
    #        greedy_accuracy: trung bình correct trên các dòng greedy
    #        format_rate, truncation_rate, mean_length: trung bình trên mọi dòng
    if (not isinstance(rows, list) or not isinstance(k_list, (tuple, list))
            or any(type(k) is not int or k < 1 for k in k_list) or len(set(k_list)) != len(k_list)):
        raise ValueError("Invalid summary arguments")
    groups = defaultdict(lambda: defaultdict(list))
    for row in rows:
        if (not isinstance(row, dict)
                or not all(isinstance(row.get(key), str) and row[key] for key in ("checkpoint", "family", "id"))
                or not all(type(row.get(key)) is bool for key in ("greedy", "formatted", "truncated"))
                or not all(type(row.get(key)) is int and row[key] >= 0 for key in ("sample_idx", "length", "correct"))
                or row["correct"] > 1):
            raise ValueError("Invalid evaluation row")
        groups[row["checkpoint"]][row["id"]].append(row)

    def summary(tasks):
        samples = [row for task in tasks for row in task]
        stats = {}
        for k in k_list:
            scores = []
            for task in tasks:
                regular = [r["correct"] for r in task if not r["greedy"]]
                scores.append(pass_at_k(len(regular), sum(regular), k))
            stats[f"pass_at_{k}"] = fmean(scores)
        return dict(stats, greedy_accuracy=fmean(r["correct"] for r in samples if r["greedy"]),
                    format_rate=fmean(r["formatted"] for r in samples),
                    truncation_rate=fmean(r["truncated"] for r in samples),
                    mean_length=fmean(r["length"] for r in samples))

    result = {}
    for checkpoint in sorted(groups):
        tasks = list(groups[checkpoint].values())
        families = defaultdict(list)
        for task in tasks:
            family = task[0]["family"]
            if (len(task) < 2 or sum(r["greedy"] for r in task) != 1 or any(r["family"] != family for r in task)
                    or len({r["sample_idx"] for r in task}) != len(task)):
                raise ValueError("Inconsistent evaluation samples")
            families[family].append(task)
        result[checkpoint] = summary(tasks)
        result[checkpoint]["by_family"] = {f: summary(families[f]) for f in sorted(families)}
    return result
