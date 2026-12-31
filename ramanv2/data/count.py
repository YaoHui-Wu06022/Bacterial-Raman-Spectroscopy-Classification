"""数据集阶段中 `.arc_data` 文件的层级统计。"""

from __future__ import annotations

from pathlib import Path

from ramanv2.common.paths import build_natural_key
from ramanv2.data.naming import parse_folder_prefix
from ramanv2.data.arc_data import iter_arc_dirs
from ramanv2.data.hierarchy_spec import HierarchySpec


def _compute_totals(node: dict) -> int:
    """递归回填当前目录及所有子目录包含的光谱数。"""
    total = node.get("__count__", 0)
    for name, child in node.items():
        if not name.startswith("__"):
            total += _compute_totals(child)
    node["__total__"] = total
    return total


def build_count_tree(root_dir: Path | str) -> dict:
    """按目录层级构建光谱文件计数树。"""
    root_path = Path(root_dir)
    tree: dict = {}
    for leaf_dir, filenames in iter_arc_dirs(root_path):
        node = tree
        for name in leaf_dir.relative_to(root_path).parts:
            node = node.setdefault(name, {})
        node["__count__"] = node.get("__count__", 0) + len(filenames)
    _compute_totals(tree)
    return tree


def count_dataset(root_dir: Path | str) -> tuple[dict, int]:
    """统计一个数据阶段的 `.arc_data` 文件数和目录分布。"""
    root_path = Path(root_dir)
    if not root_path.is_dir():
        raise FileNotFoundError(f"缺少数据目录：{root_path}")
    tree = build_count_tree(root_path)
    return tree, tree.get("__total__", 0)


def summarize_dataset(root_dir: Path | str) -> dict[str, int | bool]:
    """返回页面和构建报告共用的数据集统计摘要。"""
    root_path = Path(root_dir)
    if not root_path.is_dir():
        return {"exists": False, "genus_count": 0, "species_count": 0, "folder_count": 0, "file_count": 0}

    genera = set()
    species_keys = set()
    folder_count = total_files = 0
    for directory, filenames in iter_arc_dirs(root_path):
        parts = directory.relative_to(root_path).parts
        folder_count += 1
        total_files += len(filenames)
        # 根目录的谱只计入总数，深层来源仍按前两级目录归类。
        if parts:
            genera.add(parts[0])
        if len(parts) >= 2:
            species_keys.add((parts[0], parse_folder_prefix(parts[1], uppercase_enable=True)))
    return {
        "exists": True,
        "genus_count": len(genera),
        "species_count": len(species_keys),
        "folder_count": folder_count,
        "file_count": total_files,
    }


def collect_dataset_counts(root_dir: Path | str, hierarchy: HierarchySpec) -> tuple[dict, dict]:
    """一次扫描生成 init 概览和分类明细。目录层级不完整的谱只计入概览。"""
    root = Path(root_dir)
    levels = hierarchy.levels
    depth = hierarchy.directory_depth
    classes = [set() for _ in levels]
    grouped = {}
    folders = total = 0
    for directory, filenames in iter_arc_dirs(root):
        parts = directory.relative_to(root).parts
        folders += 1
        total += len(filenames)
        if not parts:
            continue
        prefix = parse_folder_prefix(parts[-1], uppercase_enable=True)
        values = []
        for i, level in enumerate(levels):
            if level.directory and i >= len(parts):
                continue
            value = parts[i] if level.directory else hierarchy.mappings.get(level.name, {}).get(prefix, prefix)
            classes[i].add(value)
            values.append(value)
        if len(parts) == depth + 1:
            key = tuple(values)
            row = grouped.setdefault(key, {"values": key, "folder_count": 0, "file_count": 0})
            row["folder_count"] += 1
            row["file_count"] += len(filenames)

    exists = root.is_dir()
    overview = {
        "exists": exists,
        "levels": [
            {"name": level.display_name, "count": len(group)}
            for level, group in zip(levels, classes)
        ] if exists else [],
        "folder_count": folders,
        "file_count": total,
    }
    summaries = {}
    for values, row in grouped.items():
        parent = values[:-1]
        summary = summaries.setdefault(
            parent, {"values": parent, "species_count": 0, "folder_count": 0, "file_count": 0},
        )
        summary["species_count"] += 1
        summary["folder_count"] += row["folder_count"]
        summary["file_count"] += row["file_count"]

    def sort_key(item):
        return tuple(build_natural_key(value) for value in item["values"])

    return overview, {
        "levels": [level.display_name for level in levels],
        "rows": sorted(grouped.values(), key=sort_key),
        "summaries": sorted(summaries.values(), key=sort_key),
    }


def summarize_dataset_hierarchy(root_dir: Path | str, hierarchy: HierarchySpec) -> dict[str, object]:
    return collect_dataset_counts(root_dir, hierarchy)[0]


def collect_taxon_counts(root_dir: Path | str, hierarchy: HierarchySpec | None = None) -> dict[str, object]:
    return collect_dataset_counts(root_dir, hierarchy or HierarchySpec.flat())[1]


def _print_tree(node: dict, level: int = 0, name: str | None = None) -> None:
    """以缩进树形格式输出一个目录节点。"""
    if name is not None:
        indent = "  " * level
        count = node.get("__count__", 0)
        total = node.get("__total__", 0)
        child_names = [key for key in node if not key.startswith("__")]
        if child_names and count:
            print(f"{indent}{name}: {count} 个文件（含子目录共 {total}）")
        elif child_names:
            print(f"{indent}{name}: 共 {total} 个文件")
        else:
            print(f"{indent}{name}: {count} 个文件")
    for child_name in sorted(key for key in node if not key.startswith("__")):
        _print_tree(node[child_name], level + 1, child_name)


def print_count_results(tree: dict, total_files: int) -> None:
    """输出数据集统计摘要和目录树。"""
    print(f"总文件数：{total_files}")
    root_count = tree.get("__count__", 0)
    if root_count:
        print(f"根目录：{root_count} 个文件（含子目录共 {tree['__total__']}）")
    for name in sorted(key for key in tree if not key.startswith("__")):
        _print_tree(tree[name], name=name)
