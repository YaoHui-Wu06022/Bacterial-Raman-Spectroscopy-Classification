"""沿用源文件夹走向，从 shift 最小更新对应的 init 或 init_test 组。"""

from __future__ import annotations

import os
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Callable

from ramanv2.data.arc_data import (
    has_arc_data,
    is_arc_data_name,
    iter_arc_data_paths,
)
from ramanv2.data.naming import CANONICAL_FOLDER_PATTERN, SPECIAL_FOLDER_NAMES, is_date_name, parse_folder_prefix
from ramanv2.common.paths import build_natural_key
from ramanv2.common.file_ops import preserve_paths, publish_file, rename_directory, remove_path, write_json
from ramanv2.pipeline.init_builder import build_init_datasets, collect_init_dates, spectrum_file_entries
from ramanv2.pipeline.init_report import update_init_report_counts
from ramanv2.pipeline.db import refresh_fingerprints
from ramanv2.data.hierarchy_spec import HierarchySpec
from ramanv2.data.calibration.affine import load_calibration_report
from ramanv2.data.dataset_mapping import DatasetMapping
from ramanv2.data.datasets import DATASET_CONFIG_FILE_NAME, load_dataset_config
from ramanv2.data.count import summarize_dataset
from ramanv2.data.plots.prefix import build_prefix_plots_for_groups
from ramanv2.data.profiles import TEST_ROOT_NAME
from ramanv2.pipeline.lineage import lineage_path, load_folder_lineage, write_folder_lineage
from ramanv2.pipeline.calibration import load_date_affine_parameters
from ramanv2.pipeline.state import PipelineState, set_full_init_pending_dates, write_pipeline_state


def collect_test_return_sources(init_root: Path, state: PipelineState) -> list[str]:
    """只列出仍有实际 init_test 光谱且有来源记录的目录，不扫描全量 init。"""
    report = state.dataset_builds.get("full_init")
    if not isinstance(report, dict):
        return []
    root = Path(report.get("test_root") or init_root.parent / TEST_ROOT_NAME).resolve()
    sources = set()
    for entry in report.get("test_exports", []):
        target = root / str(entry["target"])
        if target.parent == root and has_arc_data(target):
            sources.add(entry["source"])
    return sorted(sources, key=build_natural_key)


def run_test_to_init(
    data_root: Path,
    init_root: Path,
    mapping: DatasetMapping,
    state: PipelineState,
    state_file: Path,
    source_id: str,
    hierarchy: HierarchySpec,
) -> dict[str, object]:
    """直接迁移已有 init_test 单组到 init，复用双向迁移事务。"""
    return _run_dataset_transfer(data_root, init_root, mapping, state, state_file, source_id, False, hierarchy)


def collect_init_export_sources(data_root: Path, init_root: Path, state: PipelineState) -> dict[str, str]:
    """列出有来源记录的现有 init 组，保留日期/源目录作为操作主键。"""
    report = state.dataset_builds.get("full_init")
    if not isinstance(report, dict):
        return {}
    exports = {entry["source"] for entry in report.get("test_exports", [])}
    records = load_folder_lineage(data_root)["folders"]
    init_root = init_root.resolve()
    sources = {}
    for source_id, record in records.items():
        value = record.get("outputs", {}).get("init")
        if source_id in exports or not value:
            continue
        path = Path(value)
        if not path.resolve().is_relative_to(init_root) or not has_arc_data(path):
            continue
        sources[source_id] = source_id
    return dict(sorted(sources.items(), key=lambda item: build_natural_key(item[1])))


def run_init_to_test(
    data_root: Path,
    init_root: Path,
    mapping: DatasetMapping,
    state: PipelineState,
    state_file: Path,
    source_id: str,
    hierarchy: HierarchySpec,
) -> dict[str, object]:
    """将所选 init 整夹移入 init_test，不重建其余数据。"""
    return _run_dataset_transfer(data_root, init_root, mapping, state, state_file, source_id, True, hierarchy)


@contextmanager
def _stage_dataset_transfer(source: Path, target: Path):
    """迁移后只读光谱，绘图或登记失败时原目录改名移回，无需复制全部光谱。"""
    if target.exists():
        raise FileExistsError(f"目标文件夹已存在：{target}")
    created_parent = not target.parent.exists()
    target.parent.mkdir(parents=True, exist_ok=True)
    moved = False
    try:
        rename_directory(source, target)
        moved = True
        yield
    except Exception:
        if moved:
            rename_directory(target, source)
        if created_parent and not any(target.parent.iterdir()):
            target.parent.rmdir()
        raise


def _run_dataset_transfer(
    data_root: Path,
    init_root: Path,
    mapping: DatasetMapping,
    state: PipelineState,
    state_file: Path,
    source_id: str,
    to_test_enable: bool,
    hierarchy: HierarchySpec,
) -> dict[str, object]:
    """双向共用预检查、迁移、绘图及状态发布；任一失败恢复原文件和路由。"""
    parts = source_id.split("/")
    if len(parts) != 2 or len(parts[0]) != 8 or not parts[0].isascii() or not parts[0].isdigit() or not parts[1] or parts[1] in {".", ".."} or "\\" in parts[1]:
        raise ValueError("文件夹必须是 日期/文件夹")
    date_name, folder_name = parts
    working = state.copy()
    report = working.dataset_builds.get("full_init")
    if not isinstance(report, dict) or not init_root.is_dir():
        raise ValueError("请先生成 init，缺少来源分流记录")
    exports = report.get("test_exports", [])
    selected = [entry for entry in exports if entry["source"] == source_id]
    test_root = Path(report.get("test_root") or init_root.parent / TEST_ROOT_NAME).resolve()
    if any(test_root.is_relative_to(root.resolve()) or root.resolve().is_relative_to(test_root)
           for root in (init_root, data_root, init_root.parent / "shift_data")):
        raise ValueError("init_test 路径不能覆盖 init 或源数据")
    payload = load_folder_lineage(data_root)
    records = payload["folders"]
    record = records.get(source_id)
    if record is None:
        raise ValueError("缺少源文件夹走向记录")
    outputs = record.setdefault("outputs", {})
    if to_test_enable:
        if selected:
            raise ValueError("该来源已经进入 init_test，不能重复移入")
        value = outputs.get("init")
        if not value:
            raise ValueError("缺少 init 输出路径")
        source = Path(value).resolve()
        match = CANONICAL_FOLDER_PATTERN.fullmatch(source.name)
        if init_root.resolve() not in source.parents or match is None or match.group(2) != date_name:
            raise ValueError("init 来源路径无效")
        if any(key != source_id and value.get("outputs", {}).get("init") == str(source) for key, value in records.items()):
            raise ValueError("init 文件夹被多个来源共用")
        prefix = match.group(1).upper()
    else:
        if len(selected) != 1:
            raise ValueError("缺少唯一的 init_test 来源记录，不能重复移回")
        entry = selected[0]
        if entry.get("date") != date_name:
            raise ValueError("init_test 日期与来源记录不一致")
        source = (test_root / str(entry["target"])).resolve()
        if source.parent != test_root:
            raise ValueError("init_test 来源路径无效")
        if any(other is not entry and other["target"] == entry["target"] for other in exports):
            raise ValueError("init_test 文件夹被多个来源共用")
        if outputs.get("test") and Path(outputs["test"]).resolve() != source:
            raise ValueError("init_test 路径与来源走向不一致")
        prefix = parse_folder_prefix(folder_name, uppercase_enable=True)
    filenames = {path.name for path in iter_arc_data_paths(source)}
    if not filenames:
        raise ValueError("所选文件夹没有光谱")
    genus = next((name for name, prefixes in mapping.genera.items() if prefix in prefixes), None)
    if genus is None:
        raise ValueError(f"种前缀 {prefix} 未映射到属，请先补充分类名单")
    if record.get("init_pending") or filenames != {p.name for p in iter_arc_data_paths(data_root / source_id)}:
        raise ValueError("所选数据尚未同步源谱变更，请先按日期更新后再迁移")
    group_dir = hierarchy.init_relative_dir(folder_name)
    init_parent = (init_root / group_dir).resolve()
    if init_parent != init_root.resolve() and init_root.resolve() not in init_parent.parents:
        raise ValueError("init 分组目录超出 init")
    group_key = group_dir.as_posix()
    if to_test_enable and source.parent != init_parent:
        raise ValueError("init 的分组目录与种前缀映射不一致")
    target = (test_root if to_test_enable else init_parent) / source.name
    figure_root = init_root.parent / "fig_init"
    plot_path = figure_root / group_key / f"{prefix}.png"
    config_path = data_root.parent / DATASET_CONFIG_FILE_NAME
    snapshots = [plot_path, lineage_path(data_root), state_file, config_path]
    with preserve_paths(snapshots), _stage_dataset_transfer(source, target):
        with TemporaryDirectory(prefix=".test_return_plot_", dir=figure_root.parent) as temporary:
            plots = build_prefix_plots_for_groups(init_root, Path(temporary), {(group_key, prefix)})
            if plots:
                publish_file(plots[0], plot_path)
            elif to_test_enable:
                remove_path(plot_path)
            else:
                raise RuntimeError("对应前缀图未生成")
        outputs["init"] = None if to_test_enable else str(target)
        outputs["test"] = str(target) if to_test_enable else None
        record["genus"] = genus
        record["prefix"] = prefix
        record["updated_at"] = datetime.now(timezone.utc).isoformat()
        payload["updated_at"] = record["updated_at"]
        if to_test_enable:
            report["test_exports"] = [*exports, {
                "source": source_id, "source_name": folder_name, "target": target.name,
                "genus": genus, "date": date_name, "file_count": len(filenames),
            }]
        else:
            report["test_exports"] = [other for other in exports if other is not entry]
        report["count"] = summarize_dataset(init_root)
        update_init_report_counts(report, report["count"]["file_count"])
        date_stats = report.get("date_stats", {}).get(date_name)
        if date_stats is not None:
            date_stats["test_files"] = sum(
                entry["file_count"] for entry in report["test_exports"] if entry["date"] == date_name
            )
        write_folder_lineage(data_root, payload)
        refresh_fingerprints(lineage_path(data_root).parent, data_root, source_id=source_id)
        # 显式名单只增删本次来源；首次手动迁移时用实际分流替代自动选择。
        config = load_dataset_config(config_path.parent)
        defaults = config.setdefault("default_test_folders", report["selected_test_folders"])
        if to_test_enable and source_id not in defaults:
            defaults.append(source_id)
        elif not to_test_enable:
            config["default_test_folders"] = [key for key in defaults if key != source_id]
        write_json(config_path, config)
        working.dataset_builds.pop("latest", None)
        write_pipeline_state(state_file, working)
    state.__dict__.update(working.__dict__)
    return {"source_id": source_id, "target_dir": str(target), "spectrum_count": len(filenames)}


def _active_cosmic_folders(data_root: Path, date_name: str) -> dict[str, set[str]]:
    """列出日期下活动源文件夹与活动光谱名；cosmic 活动区是重建准据。"""
    date_dir = Path(data_root) / date_name
    active: dict[str, set[str]] = {}
    if not date_dir.is_dir():
        return active
    with os.scandir(date_dir) as folders:
        for folder in folders:
            if not folder.is_dir() or folder.name in SPECIAL_FOLDER_NAMES or folder.name.startswith("."):
                continue
            with os.scandir(folder.path) as entries:
                names = {entry.name for entry in entries if is_arc_data_name(entry.name) and entry.is_file()}
            if names:
                active[folder.name] = names
    return active


def collect_date_update_candidates(
    data_root: Path,
    shift_root: Path,
    init_root: Path,
    report: dict,
) -> list[dict[str, object]]:
    """检测可更新日期：新增、shift 待更新、待同步或文件与 shift 不一致。"""
    data_root = Path(data_root).resolve()
    shift_root = Path(shift_root).resolve()
    init_root = Path(init_root).resolve()
    report_dates = {str(value) for value in report.get("source_dates", [])}
    report_pending = {str(value) for value in report.get("pending_dates", [])}
    test_exports = {entry["source"]: entry for entry in report.get("test_exports", [])}
    test_root = Path(report.get("test_root") or init_root.parent / TEST_ROOT_NAME)
    records = load_folder_lineage(data_root)["folders"]
    records_by_date: dict[str, dict] = {}
    for source_id, record in records.items():
        records_by_date.setdefault(record["date"], {})[source_id] = record
    init_dates = collect_init_dates(init_root)
    date_names = init_dates | report_dates | report_pending
    if shift_root.is_dir():
        date_names |= {
            path.name for path in shift_root.iterdir()
            if path.is_dir() and is_date_name(path.name)
        }
    candidates = []
    for date_name in sorted(date_names, key=build_natural_key):
        if not is_date_name(date_name):
            continue
        if (load_calibration_report(shift_root, date_name) or {}).get("status") != "manual_approved":
            continue
        active = _active_cosmic_folders(data_root, date_name)
        date_records = records_by_date.get(date_name, {})
        outputs = {}
        for source_id, record in date_records.items():
            value = record.get("outputs", {}).get("init")
            if value:
                outputs[source_id] = Path(value)
        outputs.update(
            (source_id, test_root / entry["target"])
            for source_id, entry in test_exports.items() if entry["date"] == date_name
        )
        if not active and date_name not in report_pending and not any(path.is_dir() for path in outputs.values()):
            continue
        is_new = date_name not in report_dates and date_name not in init_dates and bool(active)
        pending: list[str] = []
        drifted: list[str] = []
        shift_missing: list[str] = []
        for folder_name in sorted(active, key=build_natural_key):
            names = active[folder_name]
            source_id = f"{date_name}/{folder_name}"
            shift_entries = spectrum_file_entries(shift_root / date_name / folder_name)
            shift_names = {entry[0] for entry in shift_entries}
            missing = names - shift_names
            if missing:
                shift_missing.append(source_id)
                continue
            record = date_records.get(source_id, {})
            if record.get("init_pending"):
                pending.append(source_id)
            if is_new:
                continue
            output = outputs.get(source_id)
            expected = tuple(entry for entry in shift_entries if entry[0] in names)
            if output is None or spectrum_file_entries(output) != expected:
                drifted.append(source_id)
        for source_id, output in outputs.items():
            if source_id.split("/", 1)[-1] in active or not output.is_dir():
                continue
            drifted.append(source_id)
        if shift_missing:
            status = "shift_missing"
        elif is_new:
            status = "new"
        elif pending or drifted or date_name in report_pending:
            status = "changed"
        else:
            status = "ready"
        test_folder_count = sum(
            f"{date_name}/{folder_name}" in test_exports for folder_name in active
        )
        candidates.append({
            "date": date_name,
            "status": status,
            "is_new": is_new,
            "folder_count": len(active),
            "file_count": sum(len(names) for names in active.values()),
            "init_folder_count": len(active) - test_folder_count,
            "test_folder_count": test_folder_count,
            "pending_folders": tuple(pending),
            "drifted_folders": tuple(sorted(set(drifted), key=build_natural_key)),
            "shift_missing_folders": tuple(shift_missing),
        })
    return candidates


def _validate_date_shift_coverage(active: dict[str, set[str]], shift_root: Path, date_name: str) -> None:
    """cosmic 活动谱必须已在 shift 中存在；缺失说明该日期 shift 尚未重建。"""
    missing: list[str] = []
    for folder_name in sorted(active, key=build_natural_key):
        shift_names = {entry[0] for entry in spectrum_file_entries(shift_root / date_name / folder_name)}
        missing.extend(
            f"{date_name}/{folder_name}/{name}"
            for name in sorted(active[folder_name] - shift_names, key=build_natural_key)
        )
    if missing:
        preview = "、".join(missing[:3])
        suffix = f" 等 {len(missing)} 条" if len(missing) > 3 else ""
        raise ValueError(f"shift_data 缺少活动光谱，请先在仿射页按日期更新 shift：{preview}{suffix}")


def _merge_date_init_report(previous: dict, update: dict, dates: set[str]) -> dict:
    """只替换本次日期的统计和分流，保留全量构建的配置。"""
    merged = dict(previous)
    for key in ("date_status", "date_stats"):
        merged[key] = {**previous.get(key, {}), **update[key]}
    for key in ("source_dates", "eligible_dates", "skipped_dates"):
        values = set(previous.get(key, [])) - dates
        merged[key] = sorted(values | set(update[key]), key=build_natural_key)
    merged["test_exports"] = [
        entry for entry in previous.get("test_exports", []) if entry["date"] not in dates
    ] + update["test_exports"]
    merged.update(init_root=update["init_root"], test_root=update["test_root"])
    return merged


def run_date_dataset_update(
    data_root: Path,
    shift_root: Path,
    init_root: Path,
    mapping: DatasetMapping,
    state: PipelineState,
    state_file: Path,
    date_names: list[str] | tuple[str, ...] | set[str],
    selected_test_folders: list[str] | tuple[str, ...] | set[str] = (),
    *,
    hierarchy: HierarchySpec,
    progress_callback: Callable[[str, int, int], None] | None = None,
) -> dict[str, object]:
    """按日期重建 init/init_test：已有日期沿用原分流，新增日期使用本次选择。"""
    dates = sorted({str(name) for name in date_names}, key=build_natural_key)
    if not dates:
        raise ValueError("请选择要更新的日期")
    data_root = Path(data_root).resolve()
    shift_root = Path(shift_root).resolve()
    init_root = Path(init_root).resolve()
    working = state.copy()
    report = working.dataset_builds.get("full_init")
    if not isinstance(report, dict) or not init_root.is_dir():
        raise ValueError("请先生成全量 init")
    active_by_date = {}
    for date_name in dates:
        if not is_date_name(date_name):
            raise ValueError("日期必须是八位数字")
        if load_date_affine_parameters(shift_root, date_name) is None:
            raise ValueError(f"日期 {date_name} 尚未完成仿射校正")
        active = _active_cosmic_folders(data_root, date_name)
        _validate_date_shift_coverage(active, shift_root, date_name)
        active_by_date[date_name] = active

    established = set(report.get("source_dates", [])) | collect_init_dates(init_root)
    previous_exports = [entry for entry in report.get("test_exports", []) if entry["date"] in dates]
    established.update(entry["date"] for entry in previous_exports)
    new_dates = [date for date in dates if date not in established and active_by_date[date]]
    new_selected = {str(value).replace("\\", "/") for value in selected_test_folders}
    allowed = {f"{date}/{folder}" for date in new_dates for folder in active_by_date[date]}
    if not new_selected <= allowed:
        raise ValueError("测试分流只能来自本次新增日期的活动来源")

    def record_report(update: dict) -> None:
        merged = _merge_date_init_report(report, update, set(dates))
        merged["count"] = summarize_dataset(init_root)
        update_init_report_counts(merged, merged["count"]["file_count"])
        pending = set(report.get("pending_dates", [])) - set(dates)
        sources = set(merged["source_dates"])
        pending.update(
            record["date"] for record in load_folder_lineage(data_root)["folders"].values()
            if record.get("init_pending") and record["date"] in sources
        )
        set_full_init_pending_dates(merged, pending)
        working.init_generated_dates.update(date for date in dates if active_by_date[date])
        working.init_generated_dates.difference_update(pending | {date for date in dates if not active_by_date[date]})
        working.dataset_builds["full_init"] = merged
        working.dataset_builds.pop("latest", None)
        if working.to_payload() != state.to_payload():
            write_pipeline_state(state_file, working)

    update = build_init_datasets(
        shift_root, init_root, set(dates), mode="replace_dates", date_names=dates,
        test_root=Path(report.get("test_root") or init_root.parent / TEST_ROOT_NAME),
        selected_test_folders={entry["source"] for entry in previous_exports} | new_selected,
        hierarchy=hierarchy, mapping=mapping, progress_callback=progress_callback,
        previous_test_targets={entry["source"]: entry["target"] for entry in previous_exports},
        record_report=record_report, state_path=state_file,
    )
    state.__dict__.update(working.__dict__)
    return {
        "updated_dates": dates,
        "new_dates": new_dates,
        "changed_dates": [date for date in dates if date not in new_dates],
        "spectrum_count": update["output_files"],
        "folder_count": sum(stats["folder_count"] for stats in update["date_stats"].values()),
        "updated_folder_count": update["updated_folder_count"],
    }
