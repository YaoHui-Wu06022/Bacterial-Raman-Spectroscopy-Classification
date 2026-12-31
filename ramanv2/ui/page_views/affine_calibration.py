"""复用或计算仿射参数，生成可直接构建 init 的 shift 数据。"""

from __future__ import annotations

from datetime import timedelta, timezone
from pathlib import Path

import streamlit as st

from ramanv2.data.arc_data import count_arc_data, has_arc_data
from ramanv2.data.calibration.affine import BEAD_INVALIDATION_REASONS
from ramanv2.data.naming import BEAD_FOLDER_NAME, MANUAL_DELETE_RELATIVE
from ramanv2.pipeline.calibration import (
    record_affine_reports,
    rebuild_shift_data,
    run_affine_calibration,
    run_date_rebuild,
    run_identity_affine,
)
from ramanv2.pipeline.init_builder import is_shift_change_pending, parse_change_time
from ramanv2.pipeline.lineage import has_active_source_folders, lineage_path, load_folder_lineage
from ramanv2.ui.components.workbench import render_stats
from ramanv2.ui.formatting import progress_ratio
from ramanv2.ui.read_cache import cached_calibration_reports, render_cached_image
from ramanv2.ui.page_context import PageContext
from ramanv2.ui.page_state import (
    INVALIDATE_CLEANING_AFFINE_DATASET,
    UI_ACTION_ERRORS,
    invalidate_ui_cache,
    load_checked_page_state,
    render_action_error,
    render_flash,
    set_flash,
)


def _number(value: object) -> str:
    return "-" if value is None else f"{float(value):.8f}"


def _render_images(report: dict[str, object]) -> None:
    shift_dir = report.get("shift_dir")
    if not shift_dir:
        return
    paths = sorted(Path(str(shift_dir)).glob("*_calibration.png"))
    if not paths:
        return
    panel = st.expander("小球校准图", key=f"bead_plots_{shift_dir}", on_change="rerun")
    if not panel.open:
        return
    with panel:
        for path in paths:
            render_cached_image(path, path.name)


def _run_analyze_and_rebuild(
    context: PageContext,
    pending_affine: list[str],
    reuse_dates: list[str],
) -> dict[str, list[dict[str, object]]]:
    """一键分析并校准：缺参数的日期算参数，已有参数的日期复用参数，两者都重建 shift。

    等价于「从 cosmic_data 重建 shift_data」：输出只由 cosmic_data 的当前内容与已确认的
    ``affine.json`` 参数决定，不会重复分析小球、不会重算已有参数。
    """
    calibration_reports: list[dict[str, object]] = []
    if pending_affine:
        calibration_reports = run_affine_calibration(
            context.data_root,
            pending_affine,
            context.shift_root,
        )
    rebuild_reports: list[dict[str, object]] = []
    if reuse_dates:
        rebuild_reports = rebuild_shift_data(context.data_root, context.shift_root, reuse_dates)
    return {"calibration": calibration_reports, "rebuild": rebuild_reports}


def _render_analyze_reports(reports: dict[str, list[dict[str, object]]] | None) -> None:
    """显示上一次「一键分析并校准」的结果。"""
    if not reports:
        return
    calibration = list(reports.get("calibration") or [])
    rebuild = list(reports.get("rebuild") or [])
    approved = [item for item in calibration if item.get("status") == "manual_approved"]
    rejected = [
        item for item in calibration
        if item.get("status") in {"needs_review", "error"}
    ]
    rebuilt = [item for item in rebuild if item.get("status") == "rebuilt"]
    spectra = sum(int(item.get("spectrum_count", 0) or 0) for item in rebuilt)
    if approved:
        st.success(f"已分析并发布 {len(approved)} 个日期的小球仿射参数")
    if rebuilt:
        st.success(f"已重建 {len(rebuilt)} 个日期的 shift（{spectra} 条光谱）")
    if approved or rebuilt:
        st.info("shift 已生成，可到「数据集获取」建立 init")
    for item in rejected:
        detail = item.get("error") or "；".join(str(error) for error in item.get("errors") or [])
        st.error(f"{item.get('date')}：{item.get('status')}{' · ' + str(detail) if detail else ''}")
    for item in rebuild:
        if item.get("status") == "error":
            st.error(f"{item.get('date')}：{item.get('error')}")


def _collect_source_date_names(data_root: Path) -> set[str]:
    """一次性列出活动区与两个删除归档中仍有内容的日期。"""
    names: set[str] = set()
    for base in (
        data_root,
        data_root / MANUAL_DELETE_RELATIVE,
        data_root / "delete" / "folder_delete",
    ):
        if not base.is_dir():
            continue
        for path in base.iterdir():
            if path.is_dir() and any(path.iterdir()):
                names.add(path.name)
    return names


def _report_fingerprint(shift_root: Path, date_names: list[str]) -> tuple[tuple[str, int, int], ...]:
    """报告文件的 mtime/size 指纹；缺失日期记为 (-1, 0)，供报告缓存精确失效。"""
    fingerprint = []
    for date_name in date_names:
        path = shift_root / date_name / "shift" / "affine.json"
        try:
            stat = path.stat()
        except OSError:
            fingerprint.append((date_name, -1, 0))
            continue
        fingerprint.append((date_name, stat.st_mtime_ns, stat.st_size))
    return tuple(fingerprint)


@st.cache_data(show_spinner=False, max_entries=8)
def _collect_folder_changes(data_root: str, lineage_modified_ns: int) -> list[dict[str, object]]:
    """按日期和文件夹展示影响 shift 的源谱变更。"""
    del lineage_modified_ns
    root = Path(data_root)
    source_dates = _collect_source_date_names(root)
    operation_labels = {
        "manual_selection": "删除光谱",
        "default_cell1_cell2": "删除光谱",
        "folder_remove": "整夹删除",
        "date_remove": "日期删除",
        "prefix_folder_remove": "按前缀删除",
        "restore": "恢复光谱",
        "cosmic_regenerated": "重新生成光谱",
    }
    rows = []
    for record in load_folder_lineage(root)["folders"].values():
        if str(record["date"]) not in source_dates:
            continue
        # 同一批次逐谱写入的历史只展示一行，删除与恢复批次分别保留。
        events = {
            (parse_change_time(event["recorded_at"]), event["operation"])
            for event in record.get("history", [])
            if event.get("operation") in operation_labels and event.get("recorded_at")
        }
        for changed_at, operation in events:
            rows.append({
                "source_id": f"{record['date']}/{record['folder']}",
                "date": str(record["date"]),
                "folder": str(record["folder"]),
                "operation": operation_labels[operation],
                "changed_at": changed_at,
                "is_shift_pending": is_shift_change_pending(record, operation, changed_at),
            })
    return sorted(rows, key=lambda row: row["changed_at"], reverse=True)


def _publish_identity(context: PageContext, state, dates: list[str]) -> None:
    """两个入口共用发布流程。只登记成功日期，失败项留给原页面提示。"""
    with st.spinner("正在按日期校准并重建 shift 数据……"):
        results = run_identity_affine(context.data_root, dates, context.shift_root)
    approved = [item for item in results if item.get("status") == "manual_approved"]
    changed = record_affine_reports(state, context.state_file, approved) if approved else []
    invalidate_ui_cache(*INVALIDATE_CLEANING_AFFINE_DATASET)
    failed = [f"{item['date']}：{item.get('error')}" for item in results if item.get("status") == "error"]
    set_flash(
        "affine_identity",
        f"已更新 {len(changed)} 个日期的 shift 数据"
        + (f"；失败 {len(failed)} 个：{'；'.join(failed)}" if failed else ""),
        kind="warning" if failed else "success",
    )
    st.rerun()


def _render_date_rebuild_section(
    context: PageContext, state, reviewed_dates: set[str], dates: list[str], changes: list[dict],
) -> None:
    """按日期复用已有参数，只更新对应 shift 数据。"""
    panel = st.expander("按日期更新 shift_data", key="affine_date_rebuild_panel", on_change="rerun")
    if not panel.open:
        return
    with panel:
        render_flash("affine_date_rebuild")
        approved_dates = set(dates)
        compute_candidates = [
            date_name for date_name in sorted(reviewed_dates)
            if date_name not in approved_dates
            and has_active_source_folders(context.data_root, date_name)
            and has_arc_data(context.data_root / date_name / BEAD_FOLDER_NAME)
        ]
        if compute_candidates:
            st.caption("清洗完成且尚无仿射参数的日期可先计算仿射")
            compute_target = st.selectbox(
                "选择待计算仿射系数的日期",
                compute_candidates,
                key="affine_compute_date",
            )
            if st.button("计算所选日期的仿射系数", key="affine_compute_date_confirm", width="stretch"):
                try:
                    with st.spinner(f"正在分析 {compute_target} 的小球并生成 shift 数据…"):
                        compute_reports = run_affine_calibration(
                            context.data_root, [compute_target], context.shift_root
                        )
                    compute_report = compute_reports[0] if compute_reports else {}
                    compute_status = str(compute_report.get("status", ""))
                    changed = record_affine_reports(
                        state,
                        context.state_file,
                        [item for item in compute_reports if item.get("status") == "manual_approved"],
                    )
                    if changed:
                        set_flash(
                            "affine_date_rebuild",
                            f"{compute_target} 仿射已发布，shift 已生成",
                        )
                    else:
                        detail = compute_report.get("error") or "；".join(
                            str(item) for item in compute_report.get("errors") or []
                        )
                        set_flash(
                            "affine_date_rebuild",
                            f"{compute_target} 未通过校准（{compute_status or 'unknown'}）"
                            + (f"：{detail}" if detail else ""),
                            kind="error",
                        )
                    invalidate_ui_cache(*INVALIDATE_CLEANING_AFFINE_DATASET)
                    st.rerun()
                except UI_ACTION_ERRORS as error:
                    render_action_error("仿射系数计算", error)
        else:
            st.caption("没有待计算的日期")
        pending = list(dict.fromkeys(row["date"] for row in changes if row["is_shift_pending"]))
        if pending:
            st.warning("源谱变更后待更新 shift 的日期：" + "、".join(pending))
        if changes:
            st.caption("源谱变更影响的日期与文件夹（按操作时间倒序，同一批次多条光谱合并展示）")
            st.dataframe([
                {
                    "日期": row["date"],
                    "文件夹": row["folder"],
                    "操作": row["operation"],
                    "操作时间（北京时间）": row["changed_at"].astimezone(timezone(timedelta(hours=8))).strftime("%Y-%m-%d %H:%M:%S"),
                    "shift 状态": "待更新" if row["is_shift_pending"] else "已更新",
                }
                for row in changes
            ], hide_index=True, width="stretch")
        else:
            st.caption("暂无源谱变更记录")
        # 保留变更时间顺序，每个待更新日期只探测一次普通源文件夹。
        update_targets, uncalibrated_targets, skipped_targets, unreviewed = [], [], [], []
        for date_name in pending:
            if date_name in approved_dates:
                update_targets.append(date_name)
            elif not has_active_source_folders(context.data_root, date_name):
                skipped_targets.append(date_name)
            elif date_name not in reviewed_dates:
                unreviewed.append(date_name)
            elif has_arc_data(context.data_root / date_name / BEAD_FOLDER_NAME):
                uncalibrated_targets.append(date_name)
        if unreviewed:
            st.caption("需先完成清洗审核：" + "、".join(unreviewed))
        if uncalibrated_targets:
            st.caption("需先完成仿射校准后才能更新 shift：" + "、".join(uncalibrated_targets))
        if skipped_targets:
            st.caption("缺少 cosmic 数据，暂无法更新：" + "、".join(skipped_targets))
        if not dates:
            st.info("没有可复用的日期")
            return
        st.caption("复用仿射参数更新 shift_data。init 与 init_test 在「数据集获取」同步。")
        if update_targets and st.button(
            f"更新全部待同步的 shift 日期（{len(update_targets)} 个）",
            key="affine_rebuild_pending_confirm",
            width="stretch",
        ):
            rebuilt_dates: list[str] = []
            spectrum_total = 0
            failures: list[str] = []
            total = len(update_targets)
            with st.status(f"正在更新 {total} 个日期的 shift_data…", expanded=True) as status:
                progress = st.progress(0.0, text=f"0/{total}")
                for index, date_name in enumerate(update_targets, start=1):
                    progress.progress(
                        progress_ratio(index - 1, total),
                        text=f"[{index}/{total}] 正在更新 {date_name}…",
                    )
                    try:
                        result = run_date_rebuild(
                            context.data_root, context.shift_root, state, context.state_file, date_name
                        )
                    except UI_ACTION_ERRORS as error:
                        failures.append(f"{date_name}：{error}")
                        status.write(f"{date_name} 更新失败：{error}")
                        progress.progress(
                            progress_ratio(index, total),
                            text=f"[{index}/{total}] {date_name} 失败",
                        )
                        continue
                    count = int(result.get("spectrum_count", 0) or 0)
                    rebuilt_dates.append(date_name)
                    spectrum_total += count
                    progress.progress(
                        progress_ratio(index, total),
                        text=f"[{index}/{total}] {date_name} 完成（{count} 条光谱）",
                    )
                status.update(label=f"已处理 {total} 个日期", state="complete", expanded=False)
            invalidate_ui_cache(*INVALIDATE_CLEANING_AFFINE_DATASET)
            message = f"已更新 {len(rebuilt_dates)} 个日期的 shift（{spectrum_total} 条光谱）。"
            if failures:
                message += " 更新失败：" + "；".join(failures)
            set_flash("affine_date_rebuild", message, kind="warning" if failures else "success")
            st.rerun()
        selected = st.selectbox("选择更新日期", dates, key="affine_rebuild_date")
        if not st.button("更新所选日期的 shift_data", key="affine_rebuild_date_confirm", width="stretch"):
            return
        try:
            with st.spinner(f"正在更新 {selected} 的 shift_data……"):
                result = run_date_rebuild(context.data_root, context.shift_root, state, context.state_file, selected)
            invalidate_ui_cache(*INVALIDATE_CLEANING_AFFINE_DATASET)
            set_flash(
                "affine_date_rebuild",
                f"{selected} 的 shift 已更新（{result['spectrum_count']} 条光谱）；"
                "init 可到「数据集获取」更新",
            )
            st.rerun()
        except UI_ACTION_ERRORS as error:
            render_action_error("日期更新", error)


def _render_identity_affine_page(
    context: PageContext, state, reviewed_dates: set[str], current_dates: set[str],
) -> None:
    """无小球日期复用已批准的仿射参数，缺少参数时发布恒等校准。"""
    eligible_dates = sorted(reviewed_dates)
    reports = cached_calibration_reports(
        str(context.shift_root.resolve()),
        _report_fingerprint(context.shift_root, eligible_dates),
    )
    approved = {
        date_name
        for date_name, report in reports.items()
        if date_name in current_dates and report is not None and report.get("status") == "manual_approved"
    }
    render_stats(
        ("可选日期", "calendar_today", len(eligible_dates), "个"),
        ("已发布", "check_circle", len(approved), "个"),
        ("待更新", "schedule", len(eligible_dates) - len(approved), "个"),
    )

    st.subheader("无小球校准", anchor=False)
    render_flash("affine_identity")
    st.caption("复用已批准的仿射参数。没有参数的日期按原样复制光谱（scale=1，offset=0）。")
    if st.button(
        "按日期校准并重建 shift",
        type="primary",
        disabled=not eligible_dates,
        icon=":material/tune:",
    ):
        _publish_identity(context, state, eligible_dates)

    if not eligible_dates:
        st.info("暂无可发布的日期，请先在「数据清洗」完成审核。")
        return
    rows = [
        {
            "日期": date_name,
            "状态": "已发布" if date_name in approved else "待更新",
            "scale": (reports[date_name] or {}).get("scale", 1.0),
            "offset": (reports[date_name] or {}).get("offset", 0.0),
            "光谱数": (reports[date_name] or {}).get("spectrum_count", "-"),
        }
        for date_name in eligible_dates
    ]
    st.dataframe(rows, hide_index=True, width="stretch")


def render_affine_calibration_page(context: PageContext) -> None:
    st.title("仿射校准", anchor=False)
    state, catalog = load_checked_page_state(context)
    reviewed_dates = {
        date for date, names in catalog.items()
        if names - {BEAD_FOLDER_NAME} and state.cleaning.is_reviewed_date(date, names)
    }
    lineage_file = lineage_path(context.data_root)
    changes = _collect_folder_changes(
        str(context.data_root.resolve()),
        lineage_file.stat().st_mtime_ns if lineage_file.is_file() else 0,
    )
    current_dates = state.affine_completed_dates - {row["date"] for row in changes if row["is_shift_pending"]}
    bead_dates = {
        date_dir.name for date_dir in context.data_root.iterdir()
        if date_dir.is_dir() and has_arc_data(date_dir / BEAD_FOLDER_NAME, recursive=True)
    } if context.data_root.is_dir() else set()
    if not bead_dates:
        _render_identity_affine_page(context, state, reviewed_dates, current_dates)
        return
    cleaned_dates = sorted(reviewed_dates)
    all_reports = cached_calibration_reports(
        str(context.shift_root.resolve()),
        _report_fingerprint(context.shift_root, cleaned_dates),
    )
    eligible_dates = [
        date_name for date_name in cleaned_dates
        if has_active_source_folders(context.data_root, date_name)
    ]
    reports = {date_name: all_reports.get(date_name) for date_name in eligible_dates}
    report_affine_dates = {
        date_name
        for date_name, report in reports.items()
        if report is not None and str(report.get("status", "")) == "manual_approved"
    }
    affine_dates = sorted(report_affine_dates)
    rebuild_dates = sorted(report_affine_dates - current_dates)
    # 失败日期也要展示，但不能在一键校准时自动重试。
    identity_dates = [
        date for date in eligible_dates
        if date not in bead_dates and (
            reports[date] is None or (
                reports[date].get("status") == "pending"
                and reports[date].get("invalidated_reason") in BEAD_INVALIDATION_REASONS
            )
        )
    ]
    pending_dates = [date for date in eligible_dates if date not in report_affine_dates and date not in identity_dates]
    pending_affine = [
        date for date in pending_dates
        if date in bead_dates and str((reports[date] or {}).get("status", "")) not in {"needs_review", "error"}
    ]

    render_stats(
        ("清洗完成日期", "event_available", len(cleaned_dates), "个"),
        ("可校准日期", "calendar_today", len(eligible_dates), "个"),
        ("待更新日期", "schedule", len(pending_affine) + len(identity_dates) + len(rebuild_dates), "个"),
    )

    st.subheader("小球校准", anchor=False)
    if rebuild_dates:
        st.info("已有校准参数，待重建 shift：" + "、".join(rebuild_dates))
    if st.button(
        "一键分析并校准",
        type="primary",
        disabled=not (pending_affine or affine_dates),
        help="缺参数的分析小球算参数，已有参数的直接复用",
        icon=":material/tune:",
    ):
        with st.spinner("正在分析小球并从 cosmic_data 重建 shift 数据……"):
            reports = _run_analyze_and_rebuild(context, pending_affine, affine_dates)
        rebuilt_dates = {
            str(report["date"])
            for report in reports["rebuild"]
            if report.get("status") == "rebuilt"
        }
        record_affine_reports(
            state,
            context.state_file,
            reports["calibration"],
            invalidate_extra=rebuilt_dates,
        )
        invalidate_ui_cache(*INVALIDATE_CLEANING_AFFINE_DATASET)
        st.session_state["affine_analyze_reports"] = reports
        st.rerun()
    _render_analyze_reports(st.session_state.pop("affine_analyze_reports", None))
    render_flash("affine_identity")
    if identity_dates:
        st.subheader("无小球校准", anchor=False)
        selected = st.multiselect("已审核且无可复用参数的日期", identity_dates, default=identity_dates)
        st.caption("按原样复制所选日期的光谱（scale=1，offset=0）。")
        if st.button(
            f"发布恒等校准并更新 shift（{len(selected)} 个）",
            key="affine_identity_rebuild_confirm",
            disabled=not selected,
        ):
            _publish_identity(context, state, selected)
    _render_date_rebuild_section(context, state, reviewed_dates, affine_dates, changes)

    if not eligible_dates:
        st.info("暂无可校准的日期，请先在「数据清洗」完成审核。")
        return

    if not pending_dates:
        if not identity_dates and not rebuild_dates:
            st.success("所有日期已校准，可建立 init")
        return

    st.subheader("待处理日期", anchor=False)
    for date_name in pending_dates:
        report = reports.get(date_name)
        status = "待分析" if report is None else str(report.get("status", "unknown"))
        bead_count = count_arc_data(context.data_root / date_name / BEAD_FOLDER_NAME)
        with st.container(border=True):
            columns = st.columns((1.2, 1.0, 1.2, 2.0))
            columns[0].markdown(f"**{date_name}**")
            columns[1].write(f"小球谱：{bead_count}")
            columns[2].write(f"校准：{status}")
            if report is None:
                columns[3].write("参数：-")
                continue
            columns[3].write(f"scale={_number(report.get('scale'))}\noffset={_number(report.get('offset'))}")
            residuals = {
                **dict(report.get("primary_residuals_cm-1", {})),
                **dict(report.get("auxiliary_residuals_cm-1", {})),
            }
            if residuals:
                st.write("残差：" + "；".join(f"{key}={float(value):.3f}" for key, value in residuals.items()))
            spread = report.get("intra_date_spread_cm-1")
            if spread is not None:
                spread_limit = report.get("intra_date_spread_limit_cm-1")
                limit_text = f"（上限 {float(spread_limit):.2f} cm⁻¹）" if spread_limit is not None else ""
                st.write(f"同日小球极差（1001.4）：{float(spread):.2f} cm⁻¹{limit_text}")
            st.write(f"有效重复数：{report.get('valid_repeat_count', 0)}")
            if report.get("errors"):
                st.warning("；".join(str(error) for error in report["errors"]))
            if status in {"needs_review", "error"}:
                st.error("该日期未通过校准，不能进入后续流程")
            _render_images(report)
