"""按文件夹统计预测票数。"""

from collections.abc import Sequence


def aggregate_top1_votes(
    labels: Sequence[str],
    probabilities: Sequence[float] | None = None,
) -> list[tuple[str, int, float]]:
    """按首次出现顺序返回 (label, count, mean_probability)。"""
    # 字典的插入顺序保留首见顺序，文件夹票数相同时据此决胜。
    stats: dict[str, list[float]] = {}
    for index, label in enumerate(labels):
        key = str(label)
        item = stats.get(key)
        if item is None:
            stats[key] = item = [0, 0.0]
        item[0] += 1
        if probabilities is not None:
            item[1] += float(probabilities[index])
    return [
        (key, int(count), total / count)
        for key, (count, total) in stats.items()
    ]
