"""无标签实际样本推理页面。"""

from __future__ import annotations

from pathlib import Path

import streamlit as st

from ramanv2.inference.unlabeled_inference import (
    UNLABELED_RESULT_DIR_NAME,
    list_inference_dates,
    resolve_inference_data_root,
    run_unlabeled_inference,
)
from ramanv2.experiments.run_context import HIERARCHY_META_FILE_NAME, MODEL_FILE_NAME, SHARED_CONFIG_NAME
from ramanv2.experiments.run_manifest import load_hierarchy_meta, resolve_global_level
from ramanv2.ui.components.workbench import render_stats
from ramanv2.ui.formatting import relative_label
from ramanv2.ui.page_state import (
    INVALIDATE_INFERENCE,
    UI_ACTION_ERRORS,
    invalidate_ui_cache,
    render_action_error,
    ui_cache_version,
)
from ramanv2.ui.read_cache import (
    cached_json_file,
    cached_text_file,
    list_page_experiment_dirs,
    path_stamp,
)


def render_sample_inference_page(context) -> None:
    """选择实验和采集日期，使用全局模型执行实际推理。"""
    st.title("样本推理", anchor=False)
    profile = context.profile()
    experiment_dirs = list_page_experiment_dirs(context.experiment_root(profile), ui_cache_version("training"))
    if not experiment_dirs:
        st.info(f"{context.dataset_spec.display_name} 暂无可推理的实验，请先完成训练。", icon=":material/science:")
        return
    experiment_labels = [relative_label(path, context.project_root) for path in experiment_dirs]
    experiment, date = st.columns([1.2, 1])
    selected_label = experiment.selectbox("选择实验目录", experiment_labels, key="inference_experiment")
    experiment_dir = experiment_dirs[experiment_labels.index(selected_label)]
    meta_path = experiment_dir / HIERARCHY_META_FILE_NAME
    try:
        meta = load_hierarchy_meta(meta_path) or {}
    except UI_ACTION_ERRORS as error:
        render_action_error("读取实验清单", error)
        return
    level_name = resolve_global_level(meta)
    if level_name is None:
        st.error("没有训练完成的全局模型")
        return
    level_display = {item["name"]: item["display_name"] for item in meta["levels"]}

    inference_root = resolve_inference_data_root(context.dataset_spec.dataset_dir)
    date_dirs = list_inference_dates(context.dataset_spec.dataset_dir)
    experiment.caption(f"实验目录：{experiment_dir}")
    render_stats(
        ("数据集", "database", context.dataset_id, ""),
        ("预测类别", "category", level_display.get(level_name, "类别"), ""),
        ("模型类别数", "grid_view", len(meta["class_names"]), "个"),
    )
    if not date_dirs:
        st.info(f"{inference_root} 下没有推理日期")
        return
    date_labels = [relative_label(path, context.project_root) for path in date_dirs]
    date_label = date.selectbox("选择推理日期", date_labels, key="inference_date")
    date_dir = date_dirs[date_labels.index(date_label)]
    date.caption(f"输入目录：{date_dir}")

    is_previous = False
    if st.button("开始样本推理", icon=":material/play_arrow:", type="primary", key="inference_run"):
        try:
            with st.spinner("正在加载模型…"):
                predictor = _get_cached_predictor(experiment_dir)
            with st.spinner("正在拟合小球仿射、校准样本并推理全部光谱…"):
                report = run_unlabeled_inference(
                    experiment_dir,
                    date_dir,
                    predictor=predictor,
                    dataset_spec=context.dataset_spec,
                )
            invalidate_ui_cache(*INVALIDATE_INFERENCE)
            succeeded = report["succeeded_folder_count"]
            failed = report["failed_folder_count"]
            failed_spectra = sum(folder.get("failed_count", 0) for folder in report.get("folders", []))
            if not succeeded:
                is_previous = True
                st.error(f"本次 {failed} 个文件夹全部推理失败，未更新已有结果。诊断保存到 {report['result_dir']}")
            elif failed or failed_spectra:
                st.warning(
                    f"本次部分推理失败，{succeeded} 个文件夹有预测结果，{failed} 个文件夹无结果。"
                    f"共 {failed_spectra} 条光谱失败。结果保存到 {report['result_dir']}"
                )
            else:
                st.success(f"本次 {succeeded} 个文件夹全部推理成功。结果保存到 {report['result_dir']}")
        except UI_ACTION_ERRORS as error:
            is_previous = True
            render_action_error("样本推理", error)
    _render_unlabeled_result(date_dir, level_display, experiment_dir, is_previous=is_previous)


@st.cache_resource(show_spinner=False, max_entries=2)
def _load_cached_predictor(experiment_dir: str, stamps: tuple[tuple[int, int], ...]):
    """复用通过标签版本校验的实验模型。"""
    from ramanv2.common.device import resolve_device
    from ramanv2.inference.predictor import load_predictor

    del stamps
    return load_predictor(experiment_dir, resolve_device("cpu"))


def _get_cached_predictor(experiment_dir: Path):
    names = (HIERARCHY_META_FILE_NAME, MODEL_FILE_NAME, SHARED_CONFIG_NAME)
    stamps = tuple(path_stamp(experiment_dir / name) for name in names)
    return _load_cached_predictor(str(experiment_dir.resolve()), stamps)


def _render_unlabeled_result(
    date_dir: Path, level_display: dict[str, str], experiment_dir: Path, *, is_previous: bool,
) -> None:
    """展示一个日期已有的无标签推理结果。"""
    result_dir = date_dir.parent / UNLABELED_RESULT_DIR_NAME / date_dir.name
    summary_path = result_dir / "summary.json"
    if not summary_path.is_file():
        return
    try:
        stat = summary_path.stat()
        payload = cached_json_file(str(summary_path.resolve()), stat.st_mtime_ns, stat.st_size)
    except OSError:
        payload = None
    if not isinstance(payload, dict):
        st.warning("推理结果无法读取")
        return
    st.subheader("上次保存的结果（本次推理失败）" if is_previous else "最近保存的推理结果", anchor=False)
    saved_experiment = payload.get("experiment_dir")
    if not isinstance(saved_experiment, str) or Path(saved_experiment) != experiment_dir.resolve():
        st.warning("下方结果来自其他实验或缺少实验信息，不能视为当前所选实验的预测。")
        level_display = {}
    render_stats(
        ("日期", "calendar_today", payload.get("date", date_dir.name), ""),
        ("文件夹", "folder_open", int(payload.get("folder_count", 0)), "个"),
        ("成功", "check_circle", int(payload.get("succeeded_folder_count", 0)), "个"),
        ("失败", "error", int(payload.get("failed_folder_count", 0)), "个"),
        ("仿射状态", "tune", (payload.get("affine") or {}).get("status", ""), ""),
    )
    target_level = str(payload.get("target_level", ""))
    st.caption(
        f"实验：{saved_experiment or '未知'}  "
        f"生成时间：{payload.get('generated_at', '未知')}  "
        f"预测类别：{level_display.get(target_level, target_level or '类别')}  "
        f"模型类别数：{payload.get('model_class_count', '')}"
    )
    folders = payload.get("folders") or []
    if not isinstance(folders, list) or not folders:
        st.info("该日期没有样本结果")
        return
    parent_enable = "mapped_parent_level" in payload
    leaf_display = level_display.get(target_level, "类别")
    parent_display = level_display.get(str(payload.get("mapped_parent_level", "")), "top")
    st.dataframe(
        [
            {
                "文件夹": folder.get("folder", ""),
                "状态": folder.get("status", ""),
                (f"{leaf_display}投票" if parent_enable else "预测"): folder.get("predicted_label", ""),
                "票数": f"{int(folder.get('majority_count', 0))}/{int(folder.get('total_count', 0))}",
                **({
                    f"{parent_display}投票": folder["parent_vote"]["predicted_label"],
                    f"{parent_display}票数": f"{folder['parent_vote']['majority_count']}/{folder['total_count']}",
                } if parent_enable else {}),
                "最高票占比": f"{float(folder.get('majority_ratio', 0.0)) * 100:.1f}%",
                "平均置信度": f"{float(folder.get('mean_top1_probability', 0.0)) * 100:.1f}%",
                "失败光谱": int(folder.get("failed_count", 0)),
            }
            for folder in folders
            if isinstance(folder, dict)
        ],
        width="stretch",
        hide_index=True,
    )
    folder_labels = {
        str(folder["folder"]): str(folder.get("predicted_label", ""))
        for folder in folders
        if isinstance(folder, dict) and folder.get("folder")
    }
    if folder_labels:
        folder_name = st.selectbox(
            "查看逐谱结果",
            list(folder_labels),
            index=None,
            format_func=lambda name: f"{name}（{folder_labels[name]}）",
            key=f"inference_detail_{date_dir}",
        )
        if folder_name is not None:
            detail_dir = result_dir / folder_name
            predictions_path = detail_dir / "predictions.csv"
            if predictions_path.is_file():
                import pandas as pd

                st.dataframe(pd.read_csv(predictions_path), width="stretch", hide_index=True)
            _render_summary_text(detail_dir / "summary.txt")


def _render_summary_text(path: Path) -> None:
    """显示当前选中的目录摘要。"""
    if path.is_file():
        stat = path.stat()
        st.code(cached_text_file(str(path.resolve()), stat.st_mtime_ns, stat.st_size), language="text")
