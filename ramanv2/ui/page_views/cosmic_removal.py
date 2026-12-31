"""宇宙射线去除页：从 raw_data 预览并生成 cosmic_data。"""

from __future__ import annotations

from collections import Counter
from pathlib import Path

import streamlit as st

from ramanv2.common.plotting import load_pyplot
from ramanv2.spectra.cosmic import build_folder_cosmic_reference
from ramanv2.data.folder_cosmic import (
    build_folder_cosmic_options,
    build_folder_cosmic_payload,
    read_spectrum_folder,
)
from ramanv2.pipeline.folder_ingest import (
    RawBatch,
    RawBatchScan,
    WARNING_ARCHIVED,
    WARNING_INVALID_DATE,
    WARNING_INVALID_PREFIX,
    build_folder_ingest_request,
    run_folder_ingest,
    scan_raw_batches,
)
from ramanv2.ui.components.workbench import render_stats
from ramanv2.ui.formatting import progress_ratio
from ramanv2.ui.page_context import PageContext
from ramanv2.ui.page_state import (
    INVALIDATE_ALL,
    UI_ACTION_ERRORS,
    invalidate_ui_cache,
    render_action_error,
    render_flash,
    set_flash,
    ui_cache_version,
)


@st.cache_data(show_spinner=False, ttl=15, max_entries=8)
def _cached_raw_batches(raw_root: Path, cosmic_root: Path, cleaning_version: int) -> RawBatchScan:
    """清洗或入库后立即失效，外部变更最多缓存 15 秒。"""
    del cleaning_version
    return scan_raw_batches(raw_root, cosmic_root)


def _warning_label(code: str, name: str) -> str:
    """把扫描警告码映射为页面中文文案。"""
    if code == WARNING_INVALID_DATE:
        return f"忽略非日期目录：{name}"
    if code == WARNING_INVALID_PREFIX:
        return f"忽略无效批次：{name}"
    if code == WARNING_ARCHIVED:
        return f"已整夹归档，跳过入库：{name}"
    return name


def _report_matches(report: dict, context: PageContext, batch: RawBatch) -> bool:
    """判断预览是否仍对应当前数据集、批次和配置。"""
    target_text = report.get("target_dir")
    try:
        target_path = Path(target_text).resolve() if target_text else None
    except (TypeError, OSError):
        return False
    if target_path is None or not target_path.is_relative_to(context.dataset_spec.cosmic_dir):
        return False
    if report.get("dataset_id") != context.dataset_spec.dataset_id:
        return False
    if report.get("folder_key") != batch.key:
        return False
    if bool(report.get("bead")) != bool(batch.is_bead):
        return False
    if batch.is_bead:
        return True
    current_options = build_folder_cosmic_payload(context.dataset_spec.cosmic_removal)
    return report.get("options") == current_options


@st.cache_data(show_spinner=False, max_entries=8)
def _render_preview(report: dict) -> None:
    """展示清洗指标、逐文件统计与文件夹中值/guard 图。"""
    render_stats(
        ("光谱数", "monitor_heart", report.get("spectrum_count", 0), "条"),
        ("替换点", "autorenew", report.get("removed_points", 0), "个"),
        ("涉及谱", "show_chart", report.get("removed_spectra", 0), "条"),
        ("保护峰位", "shield", report.get("guard_peak_count", 0), "个"),
        ("保护区补检替换点", "troubleshoot", report.get("guard_repaired_points", 0), "个"),
    )
    if report.get("bead"):
        st.info("小球批次只去文件头")
        return
    if report.get("blocked_reason"):
        st.warning(report["blocked_reason"])
    if report.get("residual_runs"):
        st.warning(
            f"仍有 {report['residual_runs']} 个疑似异常段需复核，未自动删除。"
            "下表 residual_ranges 为从 0 开始的采样点编号，含两端。"
        )
    rows = report.get("files") or []
    if rows:
        st.dataframe(rows)
    try:
        folder = read_spectrum_folder(report["source_dir"])
        options = build_folder_cosmic_options(report.get("options"))
        x = folder.wavenumbers[0]
        reference = build_folder_cosmic_reference(folder.intensities, options)
        if reference is not None:
            plt = load_pyplot()
            figure, axis = plt.subplots(figsize=(10, 3))
            try:
                axis.plot(x, reference.median, color="#4C72B0", lw=1.0, label="文件夹中值")
                guard = reference.guard_mask
                axis.scatter(
                    x[guard], reference.median[guard],
                    color="#D62728", s=12, label="条件保护峰位",
                )
                axis.set_xlabel("拉曼位移 (cm$^{-1}$)")
                axis.set_ylabel("强度")
                axis.legend(fontsize=7)
                axis.tick_params(labelsize=7)
                figure.tight_layout()
                st.pyplot(figure)
            finally:
                plt.close(figure)
    except UI_ACTION_ERRORS as error:
        st.warning(f"预览图绘制失败：{error}")


def _preview_batch(context: PageContext, batch: RawBatch, clicked: bool) -> None:
    """预览只计算，不写入。新增和重算的预览分别保存在各自的页签。"""
    key = "cosmic_regenerate_report" if batch.target_exists else "cosmic_removal_report"
    if clicked:
        try:
            with st.spinner("正在读取并清洗 raw_data 批次…"):
                st.session_state[key] = run_folder_ingest(build_folder_ingest_request(
                    context.dataset_spec, batch.source_dir, batch.date, batch.prefix,
                    bead=batch.is_bead, regenerate=batch.target_exists,
                ))
        except UI_ACTION_ERRORS as error:
            render_action_error("预览", error)
            st.session_state.pop(key, None)
    report = st.session_state.get(key)
    if isinstance(report, dict) and _report_matches(report, context, batch):
        st.caption(f"上次预览：{batch.key}")
        if batch.target_exists:
            st.caption(f"在库 {report['active_spectra']} 条，预计更新 {report['changed_spectra']} 条。下方为原始整夹统计。")
        _render_preview(report)


def _generate_batches(context: PageContext, batches: list[RawBatch], *, regenerate: bool = False) -> None:
    """按批次发布，单个失败不影响其他批次。"""
    failures: list[str] = []
    unchanged = 0
    total = len(batches)
    with st.status("正在生成 cosmic_data…", expanded=True) as status:
        progress = st.progress(0.0, text=f"0/{total}")
        for index, batch in enumerate(batches, start=1):
            status.write(f"[{index}/{total}] {batch.key}")
            try:
                report = run_folder_ingest(build_folder_ingest_request(
                    context.dataset_spec,
                    batch.source_dir,
                    batch.date,
                    batch.prefix,
                    apply=True,
                    bead=batch.is_bead,
                    regenerate=regenerate,
                ))
                if report["status"] == "unchanged":
                    unchanged += 1
            except UI_ACTION_ERRORS as error:
                failures.append(f"{batch.key}：{error}")
                status.write(f"失败：{error}")
            progress.progress(progress_ratio(index, total), text=f"{index}/{total}")
        status.update(
            label="生成完成" if not failures else "部分批次失败",
            state="complete" if not failures else "error",
        )
    for key in ("cosmic_removal_report", "cosmic_regenerate_report"):
        st.session_state.pop(key, None)
    done = total - len(failures) - unchanged
    message = f"已重新生成 {done} 个批次，{unchanged} 个无变化" if regenerate else f"已生成 {done} 个批次"
    if regenerate and done:
        message += "。请在「数据清洗」复审后更新 shift_data 和 init。"
    if failures:
        message += f" {len(failures)} 个失败：" + "；".join(failures)
    set_flash("cosmic_removal", message, kind="warning" if failures else "success")
    invalidate_ui_cache(*INVALIDATE_ALL)
    st.rerun()


def _clear_regeneration() -> None:
    st.session_state.pop("cosmic_regeneration_selection", None)


@st.dialog("确认重新生成", width="small", on_dismiss=_clear_regeneration)
def _confirm_regeneration(context: PageContext, batches: list[RawBatch]) -> None:
    st.write(f"将从 raw_data 重新处理 {len(batches)} 个批次。")
    st.text("、".join(batch.key for batch in batches))
    st.caption("只覆盖强度有变化的在库同名谱，保留补充频移和删除记录。变更后需复审并更新 shift_data 和 init。")
    if any(batch.is_bead for batch in batches):
        st.warning("小球数据发生变化时，当天需要重新校准。")
    cancel, confirm = st.columns(2)
    if cancel.button("取消", width="stretch"):
        _clear_regeneration()
        st.rerun()
    if confirm.button("确认重新生成", key="cosmic_regenerate_confirm", type="primary", width="stretch"):
        _clear_regeneration()
        _generate_batches(context, batches, regenerate=True)


def _render_regeneration(context: PageContext, generated: list[RawBatch]) -> None:
    if not generated:
        st.caption("没有可重新生成的批次")
        return
    st.caption("只更新在库同名谱，已删除的光谱不会恢复。小球默认不选。")
    date = st.selectbox("重算日期", ["全部日期", *sorted({b.date for b in generated})])
    choices = {b.key: b for b in generated if date == "全部日期" or b.date == date}
    selected = st.multiselect("重新生成的批次", list(choices), default=[k for k, b in choices.items() if not b.is_bead])
    if not selected:
        return
    batch, left, right = st.columns([2, 1, 1], vertical_alignment="bottom")
    preview = batch.selectbox("选择重算预览批次", selected)
    clicked = left.button("预览重算结果", icon=":material/visibility:", key="cosmic_regenerate_preview", width="stretch")
    selection = (str(context.data_root), tuple(selected))
    if right.button(f"重新生成（{len(selected)}）", key="cosmic_regenerate", type="primary", width="stretch"):
        st.session_state["cosmic_regeneration_selection"] = selection
    if st.session_state.get("cosmic_regeneration_selection") == selection:
        _confirm_regeneration(context, [choices[key] for key in selected])
    else:
        _clear_regeneration()
    _preview_batch(context, choices[preview], clicked)


def render_cosmic_removal_page(context: PageContext) -> None:
    """默认增量生成，已生成的批次需单独选择并确认重算。"""
    with st.container(horizontal=True, vertical_alignment="center"):
        with st.container(width="content"):
            st.title("宇宙射线去除", anchor=False)
        rescan = st.button("重新扫描", key="cosmic_rescan", icon=":material/refresh:")
    render_flash("cosmic_removal")
    st.caption(
        "原始数据放 "
        f"dataset/{context.dataset_spec.directory.name}/raw_data/<日期>/<前缀>/，"
        "小球放 raw_data/<日期>/小球/"
    )
    scan_key = (context.raw_root, context.data_root, ui_cache_version("cleaning"))
    if rescan:
        _cached_raw_batches.clear(*scan_key)
        st.session_state.pop("cosmic_removal_report", None)
        st.session_state.pop("cosmic_regenerate_report", None)
    scan = _cached_raw_batches(*scan_key)
    batches = scan.batches
    warnings = [_warning_label(code, name) for code, name in scan.warnings]
    if warnings:
        with st.expander("raw_data 中的忽略项", expanded=False):
            for warning in warnings:
                st.warning(warning)
    if not batches:
        st.info(
            "raw_data 下没有可识别批次，请按 "
            "raw_data/<日期>/<前缀>/ 放入 .arc_data"
        )
        return

    pending_batches = [batch for batch in batches if batch.pending]
    generated = [batch for batch in batches if batch.target_exists]
    blocked_count = sum(1 for batch in batches if batch.blocked)
    render_stats(
        ("全部批次", "folder_copy", len(batches), "个"),
        ("待生成", "schedule", len(pending_batches), "个"),
        ("已生成", "check_circle", len(generated), "个"),
        ("已阻止", "block", blocked_count, "个"),
    )

    batch_tab, all_tab, regenerate_tab = st.tabs(["单个日期更新", "全部生成", "重新生成"])
    with batch_tab:
        if not pending_batches:
            st.caption("没有待生成的批次")
        else:
            date_counts = Counter(batch.date for batch in pending_batches)
            dates = sorted(date_counts)
            date, batch, preview, update = st.columns([2, 2, 1, 1.5], vertical_alignment="bottom")
            selected_date = date.selectbox(
                "更新日期",
                dates,
                format_func=lambda value: f"{value}（{date_counts[value]} 个待生成）",
            )
            date_batches = [batch for batch in pending_batches if batch.date == selected_date]
            selected_key = batch.selectbox("预览批次", [batch.key for batch in date_batches])
            selected_batch = next(batch for batch in date_batches if batch.key == selected_key)
            preview_clicked = preview.button(
                "预览", icon=":material/visibility:",
                key="cosmic_removal_preview",
                width="stretch",
            )
            if update.button(
                f"更新 {selected_date}", icon=":material/play_arrow:",
                key="cosmic_removal_update_date",
                type="primary",
                width="stretch",
            ):
                _generate_batches(context, date_batches)
            _preview_batch(context, selected_batch, preview_clicked)
    with all_tab:
        st.caption("生成全部待生成批次，已生成的不覆盖")
        if st.button(
            f"生成全部待生成批次（{len(pending_batches)}）",
            key="cosmic_removal_generate_all",
            type="primary",
            disabled=not pending_batches,
            icon=":material/play_arrow:",
        ):
            _generate_batches(context, pending_batches)
    with regenerate_tab:
        _render_regeneration(context, generated)
