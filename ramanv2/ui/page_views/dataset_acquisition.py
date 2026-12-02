"""全量 init 数据获取页面。"""

from __future__ import annotations

import json
from pathlib import Path
import streamlit as st

from ramanv2.data.arc_data import count_arc_data, has_arc_data
from ramanv2.core.config import InputConfig
from ramanv2.data.builders.train_test import build_test, build_train
from ramanv2.data.naming import CANONICAL_FOLDER_PATTERN, SPECIAL_FOLDER_NAMES, parse_folder_prefix
from ramanv2.common.paths import build_natural_key
from ramanv2.data.plots.prefix import PrefixPlotConfig, build_prefix_plots
from ramanv2.pipeline.calibration import run_folder_offset
from ramanv2.data.dataset_mapping import DatasetMapping
from ramanv2.pipeline.dataset_sync import (
    collect_date_update_candidates,
    collect_init_export_sources,
    collect_test_return_sources,
    run_date_dataset_update,
    run_init_to_test,
    run_test_to_init,
)
from ramanv2.pipeline.supplement import (
    SupplementPlan,
    run_full_init,
    prepare_supplement_plan,
)
from ramanv2.pipeline.state import PipelineState
from ramanv2.pipeline.db import database_path, load_test_defaults
from ramanv2.ui.formatting import progress_ratio
from ramanv2.ui.page_context import PageContext
from ramanv2.ui.read_cache import (
    cached_dataset_hierarchy_summary,
    cached_dataset_summary,
    cached_dataset_taxon_counts,
)
from ramanv2.ui.page_state import (
    INVALIDATE_DATASET,
    INVALIDATE_SPECTRA,
    INVALIDATE_TRAINING,
    UI_ACTION_ERRORS,
    invalidate_ui_cache,
    load_page_state,
    pipeline_revision,
    render_action_error,
    render_flash,
    set_flash,
    ui_cache_version,
)


# 候选源文件夹：流水线保留目录与校准球都不作为普通来源。
SOURCE_RESERVED_NAMES = SPECIAL_FOLDER_NAMES
SUPPLEMENT_PREVIEW_KEY = "full_init_supplement_preview"
SUPPLEMENT_CONFIRM_KEY = "full_init_supplement_confirm"
SUPPLEMENT_RECONFIRM_KEY = "full_init_supplement_reconfirm"


def _render_taxon_counts(init_root: Path, hierarchy) -> None:
    """按当前层级展示父级汇总与各类别明细，普通交互复用缓存。"""
    with st.expander("层级数量统计", expanded=False):
        counts = cached_dataset_taxon_counts(
            str(init_root.resolve()),
            json.dumps(hierarchy.to_payload(), ensure_ascii=False, sort_keys=True),
            ui_cache_version("dataset"),
        )
        rows = counts["rows"]
        levels = counts["levels"]
        if not rows:
            st.info("init 中没有可统计的光谱")
            return
        st.caption("仅统计 init，按层级分组，不含 init_test")
        detail_label = levels[-1]
        summary_label = levels[-2] if len(levels) >= 2 else "层级"
        summary_tab, detail_tab = st.tabs([f"各{summary_label}汇总", f"各{detail_label}明细"])
        with summary_tab:
            st.dataframe([
                {
                    **{label: value for label, value in zip(levels[:-1], row["values"])},
                    f"{detail_label}数": row["species_count"],
                    "来源文件夹数": row["folder_count"],
                    "光谱数": row["file_count"],
                }
                for row in counts["summaries"]
            ], hide_index=True, width="stretch")
        with detail_tab:
            st.dataframe([
                {
                    **{label: value for label, value in zip(levels, row["values"])},
                    "来源文件夹数": row["folder_count"],
                    "光谱数": row["file_count"],
                }
                for row in counts["rows"]
            ], hide_index=True, width="stretch")


def _render_prefix_plot_section(
    init_root: Path,
    figure_root: Path,
    key: str,
    input_config=None,
    flat: bool = False,
    hierarchy=None,
) -> None:
    """将已有图片查看和增量更新分开，默认不展开图像区域。"""
    if not init_root.is_dir():
        return
    with st.expander("prefix-plot", expanded=False):
        controls = st.columns(2)
        view_clicked = controls[0].button("查看已有图信息", key=f"{key}_view", width="stretch")
        update_clicked = controls[1].button("更新图信息", key=f"{key}_update", width="stretch")
        if view_clicked or update_clicked:
            st.session_state[f"{key}_show"] = True
        if update_clicked:
            try:
                with st.status("正在更新 prefix-plot…", expanded=True) as status:
                    progress = st.progress(0.0, text="正在扫描 init 文件夹…")

                    def report_plot_progress(genus: str, prefix: str, done: int, total: int) -> None:
                        """按已处理的分组数刷新绘图进度。"""
                        progress.progress(
                            progress_ratio(done, total),
                            text=f"[{done}/{total}] 已绘制 {genus} / {prefix}",
                        )

                    outputs = build_prefix_plots(
                        init_root,
                        figure_root,
                        force_enable=False,
                        config=PrefixPlotConfig(input=input_config, flat=flat) if input_config is not None else PrefixPlotConfig(flat=flat),
                        hierarchy=hierarchy,
                        progress_callback=report_plot_progress,
                    )
                    progress.progress(1.0, text=f"已更新 {len(outputs)} 张 prefix-plot")
                    status.update(label="prefix-plot 更新完成", state="complete", expanded=False)
                st.success(f"已更新 {len(outputs)} 张 prefix-plot")
            except UI_ACTION_ERRORS as error:
                render_action_error("prefix-plot 更新", error)
        if not st.session_state.get(f"{key}_show", False):
            return
        if not figure_root.is_dir():
            st.info("暂无 prefix-plot，请点击“更新图信息”")
            return
        group_paths: dict[str, list[Path]] = {}
        for path in figure_root.rglob("*.png"):
            group_name = path.parent.relative_to(figure_root).as_posix()
            if group_name != ".":
                group_paths.setdefault(group_name, []).append(path)
        for paths in group_paths.values():
            paths.sort(key=lambda item: build_natural_key(item.name))
        if not group_paths:
            st.info("暂无可查看的 prefix-plot")
            return
        group_name = st.selectbox(
            "选择查看的类别" if flat else "选择查看的层级分组",
            sorted(group_paths, key=build_natural_key),
            key=f"{key}_genus",
        )
        plot_paths = group_paths[group_name]
        if flat:
            stems = [path.stem for path in plot_paths]
            prefix_name = group_name if group_name in stems else stems[0]
            caption = group_name
        else:
            prefix_name = st.selectbox("选择查看的种前缀", [path.stem for path in plot_paths], key=f"{key}_prefix")
            caption = f"{group_name} / {prefix_name}"
        selected = figure_root / group_name / f"{prefix_name}.png"
        if selected.is_file():
            st.image(str(selected), caption=caption, width="stretch")


def _render_supplement_plan(plan: SupplementPlan | None, supplement_root: Path) -> None:
    """展示补充数据预检表；计划缺失或出错时由上游禁用重建。"""
    if plan is None:
        return
    st.markdown("**补充数据**")
    st.caption(f"来源目录：{supplement_root}；重建写入 dataset/init")
    if plan.groups:
        st.dataframe(
            [
                {"文件夹": group.folder_name, "分组": group.genus, "光谱数": group.file_count}
                for group in plan.groups
            ],
            hide_index=True,
            width="stretch",
        )
    elif not plan.errors:
        st.info("没有可写入的补充文件夹")
    for error in plan.errors:
        st.error(error)
    if plan.unbacked_init_folders:
        st.warning(
            "以下 init 直放组无补充来源，重建后会被移除："
            + "、".join(plan.unbacked_init_folders)
        )


def _report_cache_key(state) -> str:
    report = state.dataset_builds.get("full_init")
    return json.dumps(report, ensure_ascii=False, sort_keys=True, default=str) if isinstance(report, dict) else ""


@st.cache_data(show_spinner=False)
def _cached_init_export_sources(
    data_root: str,
    init_root: str,
    report_json: str,
    lineage_modified_ns: int,
    version: int,
) -> dict[str, str]:
    """缓存 init 移入 init_test 的候选；走向文件或数据集版本变化时失效。"""
    del lineage_modified_ns, version
    report = json.loads(report_json) if report_json else None
    state = PipelineState(
        dataset_builds={"full_init": report} if isinstance(report, dict) else {},
    )
    return collect_init_export_sources(Path(data_root), Path(init_root), state)


_DATE_UPDATE_STATUS_LABELS = {
    "new": "新增",
    "shift_missing": "shift 待更新",
    "changed": "待更新",
    "ready": "已最新",
}


@st.cache_data(show_spinner=False)
def _cached_date_update_candidates(
    data_root: str,
    shift_root: str,
    init_root: str,
    report_json: str,
    lineage_modified_ns: int,
    version: int,
) -> tuple[dict[str, object], ...]:
    """缓存日期检测结果；报告、走向文件或写入版本变化时失效。"""
    del lineage_modified_ns, version
    report = json.loads(report_json) if report_json else {}
    return tuple(collect_date_update_candidates(Path(data_root), Path(shift_root), Path(init_root), report))


def _render_date_dataset_update(
    context: PageContext, state: PipelineState, catalog: DatasetMapping | None,
    candidates: tuple[dict[str, object], ...],
) -> None:
    """可手动选日期，自动预选新增与待同步日期。"""
    with st.expander("按日期更新 init / init_test", expanded=False):
        render_flash("date_update")
        if _build_report_stale(context, state.dataset_builds.get("full_init")):
            st.warning("层级配置已变化，请先重建全量 init。")
            return
        if not candidates:
            st.info("没有可更新的日期：请先完成仿射并生成 shift")
            return
        st.caption(
            "自动检测新增、待同步和 shift 变化的日期；已有日期沿用原分流，"
            "新增日期可选择进入 init_test。审核图可在 prefix-plot 中单独更新。"
        )
        st.dataframe(
            [
                {
                    "日期": item["date"],
                    "状态": _DATE_UPDATE_STATUS_LABELS.get(str(item["status"]), str(item["status"])),
                    "来源文件夹": item["folder_count"],
                    "init / init_test": (
                        "待选" if item["is_new"]
                        else f"{item['init_folder_count']} / {item['test_folder_count']}"
                    ),
                    "光谱": item["file_count"],
                    "待同步": len(item["pending_folders"]),
                    "文件变化": len(item["drifted_folders"]),
                    "shift 缺失": len(item["shift_missing_folders"]),
                }
                for item in candidates
            ],
            hide_index=True,
            width="stretch",
        )
        available = [str(item["date"]) for item in candidates if item["status"] != "shift_missing"]
        if not available:
            st.info("请先在「仿射校准」更新所选日期的 shift_data。")
            return
        detected = [str(item["date"]) for item in candidates if item["status"] in {"new", "changed"}]
        signature = tuple(
            (
                item["date"], item["status"],
            )
            for item in candidates
        )
        selection_scope = (str(context.init_root), signature)
        if st.session_state.get("date_update_signature") != selection_scope:
            st.session_state["date_update_dates"] = detected
            st.session_state["date_update_signature"] = selection_scope
        selected_dates = st.multiselect(
            "选择要更新的日期",
            available,
            key="date_update_dates",
        )
        new_date_names = {str(item["date"]) for item in candidates if item["is_new"]}
        selected_new_dates = [date_name for date_name in selected_dates if date_name in new_date_names]
        selected_test: list[str] = []
        if selected_new_dates:
            test_candidates = _list_test_sources(context, selected_new_dates)
            _sync_test_selection(
                context,
                test_candidates,
                "date_update_test_selection",
            )
            _render_default_test_selection_button(
                context,
                test_candidates,
                "date_update_test_selection",
            )
            selected_test = st.multiselect(
                "新增日期中选择进入 init_test 的文件夹",
                test_candidates,
                format_func=lambda value: value.replace("/", " / "),
                key="date_update_test_selection",
            )
        if not st.button(
            "更新所选日期的 init / init_test",
            disabled=catalog is None or not selected_dates,
            width="stretch",
        ):
            return
        try:
            with st.status("正在按日期更新…", expanded=True) as status:
                progress = st.progress(0.0, text="正在重建所选日期的组…")

                def report_progress(date_name: str, processed: int, total: int) -> None:
                    """按当前构建批次的复制进度刷新进度条。"""
                    progress.progress(
                        progress_ratio(processed, total),
                        text=f"[{processed}/{total}] 正在同步 {date_name}…",
                    )

                result = run_date_dataset_update(
                    context.data_root,
                    context.shift_root,
                    context.init_root,
                    catalog,
                    state,
                    context.state_file,
                    selected_dates,
                    selected_test,
                    hierarchy=context.hierarchy,
                    progress_callback=report_progress,
                )
                progress.progress(1.0, text="已核对产物并保存状态")
                status.update(label="按日期更新完成", state="complete", expanded=False)
            invalidate_ui_cache(*INVALIDATE_DATASET)
            message = (
                f"已更新 {len(result['updated_dates'])} 个日期"
                f"（新增 {len(result['new_dates'])}，同步 {len(result['changed_dates'])}），"
                f"核对 {result['spectrum_count']} 条光谱，写入或移除 {result['updated_folder_count']} 个来源组。"
            )
            set_flash("date_update", message)
            st.rerun()
        except UI_ACTION_ERRORS as error:
            render_action_error("按日期更新", error)


def _render_dataset_transfer(context: PageContext, state, catalog: DatasetMapping | None, to_test_enable: bool) -> None:
    """双向迁移只提交所选目录，普通控件交互不写入数据。"""
    key = "init_export" if to_test_enable else "test_return"
    title = "init 快速移入 init_test" if to_test_enable else "init_test 快速移回 init"
    destination = "init_test" if to_test_enable else "init"
    with st.expander(title, expanded=False):
        render_flash(key)
        if to_test_enable:
            sources = _cached_init_export_sources(
                str(context.data_root.resolve()),
                str(context.init_root.resolve()),
                _report_cache_key(state),
                pipeline_revision(context),
                ui_cache_version("dataset"),
            )
        else:
            sources = {source: source for source in collect_test_return_sources(context.init_root, state)}
        if not sources:
            st.info(f"没有可迁移的 {'init' if to_test_enable else 'init_test'} 文件夹")
            return
        selected = st.selectbox("选择移入 init_test 的 init 文件夹" if to_test_enable else "选择移回的 init_test 文件夹",
                                list(sources), format_func=lambda value: sources[value], key=f"{key}_source")
        prefix = parse_folder_prefix(selected.rsplit("/", 1)[-1], uppercase_enable=True)
        genus = next((name for name, prefixes in catalog.genera.items() if prefix in prefixes), None) if catalog is not None else None
        if genus is None:
            st.info(f"种前缀 {prefix} 未映射到属，请补充分类名单")
        else:
            caption = "整夹移入 init_test；普通来源保留现有文件夹名。" if to_test_enable else f"整夹移回 init 对应层级目录，按 {prefix} 和采集日期追加编号。"
            st.caption(caption + "仅更新对应审核图")
        label = "将所选 init 直接移入 init_test" if to_test_enable else "将所选 init_test 直接移回 init"
        if not st.button(label, key=f"{key}_confirm", disabled=genus is None, width="stretch"):
            return
        try:
            with st.spinner("正在迁移所选文件夹并更新分流记录……"):
                run_transfer = run_init_to_test if to_test_enable else run_test_to_init
                result = run_transfer(
                    context.data_root,
                    context.init_root,
                    catalog,
                    state,
                    context.state_file,
                    selected,
                    context.hierarchy,
                )
            invalidate_ui_cache(*INVALIDATE_DATASET)
            st.session_state["test_export_added_source" if to_test_enable else "test_return_removed_source"] = selected
            set_flash(
                key,
                f"{selected} 已直接{'移入' if to_test_enable else '移回'} {destination}"
                f"（{result['spectrum_count']} 条）：{Path(result['target_dir']).name}",
            )
            st.rerun()
        except UI_ACTION_ERRORS as error:
            render_action_error(f"迁移到 {destination}", error)


def _render_affine_compensation(context: PageContext, state, catalog: DatasetMapping) -> None:
    """输入只表示本次 cosmic 原轴增量，提交成功或切换文件夹后归零。"""
    st.subheader("补充频移")
    if st.session_state.pop("folder_offset_reset", False):
        st.session_state["folder_offset_delta"] = 0.0
    render_flash("folder_offset")
    folders = list(
        _cached_date_source_folders(
            str(context.data_root.resolve()),
            tuple(sorted(state.affine_completed_dates)),
            (
                ui_cache_version("cleaning"),
                ui_cache_version("affine"),
                ui_cache_version("dataset"),
                pipeline_revision(context),
            ),
        )
    )
    if not folders or not context.init_root.is_dir():
        st.info("请先完成仿射并生成 init")
        return
    selected = st.selectbox("选择文件夹", folders, key="folder_offset_source")
    if st.session_state.get("folder_offset_previous_source") != selected:
        st.session_state["folder_offset_delta"] = 0.0
        st.session_state["folder_offset_previous_source"] = selected
    delta = st.number_input("本次频移量（cm⁻¹）", step=0.1, format="%.1f", key="folder_offset_delta")
    if st.button("应用本次频移并同步数据", key="apply_affine_compensation", width="stretch"):
        try:
            result = run_folder_offset(
                context.data_root,
                context.shift_root,
                context.init_root,
                catalog,
                state,
                context.state_file,
                selected,
                float(delta),
                context.fig_root,
            )
            if not result["changed_folders"]:
                st.info("频移量为 0，未改动")
                return
            invalidate_ui_cache(*INVALIDATE_SPECTRA)
            st.session_state["folder_offset_reset"] = True
            destination = "对应 init_test 文件夹" if result.get("test_updated") else "对应 init 文件夹及审核图"
            set_flash("folder_offset", f"{selected} 已平移并更新{destination}")
            st.rerun()
        except UI_ACTION_ERRORS as error:
            render_action_error("频移补偿", error)


@st.cache_data(show_spinner=False)
def _cached_date_source_folders(
    root: str,
    date_names: tuple[str, ...],
    cache_version: tuple[int, ...],
) -> tuple[str, ...]:
    """缓存日期下可用的来源文件夹；调用方用页面版本控制失效。"""
    del cache_version
    base = Path(root)
    folders: list[str] = []
    for date_name in date_names:
        date_dir = base / date_name
        if not date_dir.is_dir():
            continue
        for folder in sorted(date_dir.iterdir(), key=lambda item: build_natural_key(item.name)):
            if folder.is_dir() and folder.name not in SOURCE_RESERVED_NAMES and has_arc_data(folder):
                folders.append(f"{date_name}/{folder.name}")
    return tuple(folders)


def _list_test_sources(context: PageContext, date_names: list[str]) -> list[str]:
    """列出指定日期中可放入 init_test 的测试文件夹。"""
    dates = tuple(sorted(date_names, key=build_natural_key))
    version = (ui_cache_version("dataset"), pipeline_revision(context))
    shift = set(_cached_date_source_folders(str(context.shift_root.resolve()), dates, version))
    return [source for source in _cached_date_source_folders(str(context.data_root.resolve()), dates, version)
            if source in shift]


# 默认选择逻辑版本号，修改逻辑时递增以强制重新初始化
_TEST_SELECTION_LOGIC_VERSION = 15


def _load_configured_default_sources(context: PageContext) -> list[str] | None:
    """读取当前数据集的推荐默认名单。"""
    db_path = database_path(context.metadata_dir)
    if not db_path.is_file():
        return None
    try:
        folders = load_test_defaults(db_path)
    except UI_ACTION_ERRORS:
        return None
    return folders or None


def _default_test_sources(context: PageContext, candidates: list[str]) -> list[str]:
    """按当前数据集的默认名单过滤候选文件夹。"""
    configured = _load_configured_default_sources(context)
    if configured is None:
        return []
    available = set(candidates)
    return sorted(
        [candidate for candidate in configured if candidate in available],
        key=build_natural_key,
    )


def _sync_test_selection(
    context: PageContext,
    candidates: list[str],
    selection_key: str,
) -> None:
    """按当前候选集补齐默认选择，同时保留用户显式移除的默认项。"""
    version_key = f"{selection_key}_version"
    defaults_key = f"{selection_key}_defaults"
    suppressed_key = f"{selection_key}_suppressed_defaults"
    scope = (str(context.state_file), _TEST_SELECTION_LOGIC_VERSION)
    scope_changed = st.session_state.get(version_key) != scope
    previous_defaults = set(st.session_state.get(defaults_key, []))
    current_candidates = set(candidates)
    defaults = set(_default_test_sources(context, candidates))

    # 首次初始化或默认规则升级时直接采用当前规则的默认选择。
    if scope_changed:
        selected = defaults
        suppressed_defaults: set[str] = set()
    else:
        selected = set(st.session_state.get(selection_key, [])) & current_candidates
        selected.difference_update(previous_defaults - defaults)
        suppressed_defaults = set(st.session_state.get(suppressed_key, [])) & defaults
        suppressed_defaults.update((previous_defaults & defaults) - selected)
        suppressed_defaults.difference_update(selected)

    st.session_state[selection_key] = sorted(selected | (defaults - suppressed_defaults), key=build_natural_key)
    st.session_state[defaults_key] = sorted(defaults, key=build_natural_key)
    st.session_state[suppressed_key] = sorted(suppressed_defaults, key=build_natural_key)
    st.session_state[version_key] = scope


def _render_default_test_selection_button(
    context: PageContext,
    candidates: list[str],
    selection_key: str,
) -> None:
    """提供显式的默认选择恢复入口，避免误用多选框的全选操作。"""
    if not st.button(
        "恢复默认选择",
        key=f"{selection_key}_reset_defaults",
        help="按 SQLite 中保存的推荐默认名单重新选择",
    ):
        return
    defaults = _default_test_sources(context, candidates)
    st.session_state[selection_key] = defaults
    st.session_state[f"{selection_key}_defaults"] = defaults
    st.session_state[f"{selection_key}_suppressed_defaults"] = []
    st.rerun()


def _build_report_stale(context: PageContext, report: object) -> bool:
    """构建报告中的层级与当前数据集配置不一致时视为待重建。"""
    if not isinstance(report, dict):
        return False
    signature = report.get("hierarchy_signature")
    return signature is not None and signature != context.dataset_spec.hierarchy_signature()


def _render_flat_label_counts(context: PageContext) -> None:
    """按层级一级类别汇总 init 的组数与光谱数。"""
    if not context.init_root.is_dir():
        return
    if not st.checkbox("查看类别数量统计", key="show_flat_label_counts"):
        return
    counts: dict[str, list[int]] = {}
    for folder in sorted(context.init_root.rglob("*"), key=lambda path: build_natural_key(path.as_posix())):
        if not folder.is_dir() or not CANONICAL_FOLDER_PATTERN.fullmatch(folder.name):
            continue
        try:
            label = context.hierarchy.resolve_values(folder.name)["level_1"]
        except (KeyError, ValueError):
            label = folder.parent.name if folder.parent != context.init_root else folder.name
        entry = counts.setdefault(label, [0, 0])
        entry[0] += 1
        entry[1] += count_arc_data(folder)
    rows = [
        {"类别": label, "来源组数": values[0], "光谱数": values[1]}
        for label, values in sorted(counts.items(), key=lambda item: build_natural_key(item[0]))
    ]
    st.dataframe(rows, hide_index=True, width="stretch")


def _render_supplement_preflight(
    context: PageContext, catalog: DatasetMapping | None,
) -> tuple[tuple[str, str, str], SupplementPlan | None, bool]:
    """保留本数据集的预检结果，只有显式操作才读取目录。"""
    scope = (str(context.init_root), str(context.supplement_root), context.hierarchy.signature())
    preview_scope, plan = st.session_state.get(SUPPLEMENT_PREVIEW_KEY, (None, None))
    if st.session_state.pop(SUPPLEMENT_RECONFIRM_KEY, False) or preview_scope != scope:
        st.session_state.pop(SUPPLEMENT_CONFIRM_KEY, None)
    if preview_scope != scope:
        plan = None
    if st.button("检查补充数据", disabled=catalog is None, key="check_supplement_plan"):
        st.session_state.pop(SUPPLEMENT_CONFIRM_KEY, None)
        try:
            plan = prepare_supplement_plan(context.supplement_root, context.init_root, catalog, context.hierarchy)
        except UI_ACTION_ERRORS as error:
            plan = None
            render_action_error("补充数据预检", error)
        st.session_state[SUPPLEMENT_PREVIEW_KEY] = (scope, plan)
    if plan is None:
        st.caption("全量重建前，请先检查并确认补充数据。")
    else:
        _render_supplement_plan(plan, context.supplement_root)
    confirmed = st.checkbox(
        "我确认按上述补充数据重建全量 init",
        key=SUPPLEMENT_CONFIRM_KEY,
        disabled=catalog is None or plan is None or bool(plan.errors),
    )
    return scope, plan, confirmed


def _render_processed_dataset_build(context: PageContext, train_source_count: int, test_source_count: int) -> None:
    """使用现有构建器将已分流的光谱预处理到训练和独测读取的目录。"""
    profile = context.profile()
    base_dir = context.profile_dir(profile)
    input_config = InputConfig(bad_bands=context.bad_bands)
    st.subheader("生成训练集与独立测试集")
    st.caption(
        f"{profile.root_init} → {profile.root_train_clean}，{profile.root_init_test} → {profile.root_test}。"
        f"预处理区间 {input_config.cut_min:g}–{input_config.cut_max:g} cm⁻¹，"
        f"插值网格 {input_config.target_points} 点。"
    )
    columns = st.columns(2)
    for column, (label, target, source_count, builder) in zip(columns, (
        ("生成训练集", profile.root_train_clean, train_source_count, build_train),
        ("生成独立测试集", profile.root_test, test_source_count, build_test),
    )):
        if not column.button(f"{label}（{target}）", key=f"build_processed_{target}", disabled=not source_count, width="stretch"):
            continue
        try:
            with st.spinner(f"正在{label}…"):
                builder(profile, base_dir, input_config=input_config, hierarchy=context.hierarchy)
            invalidate_ui_cache(*INVALIDATE_TRAINING)
            count = count_arc_data(base_dir / target, recursive=True)
            st.success(f"已写入 {target}，共 {count} 条光谱。")
        except UI_ACTION_ERRORS as error:
            render_action_error(label, error)


def render_dataset_acquisition_page(context: PageContext) -> None:
    state = load_page_state(context)
    st.title("数据集获取")
    render_flash("dataset")

    try:
        catalog = context.dataset_mapping()
    except UI_ACTION_ERRORS as error:
        catalog = None
        render_action_error("数据集映射加载", error)

    st.subheader("全量 init")
    revision = pipeline_revision(context)
    version = (ui_cache_version("dataset"), revision)
    full_summary = cached_dataset_summary(str(context.init_root.resolve()), version)
    full_report = state.dataset_builds.get("full_init")
    has_report = isinstance(full_report, dict)
    stale = _build_report_stale(context, full_report)
    candidates: tuple[dict[str, object], ...] = ()
    pending_dates: set[str] = set()
    if has_report and full_summary["exists"]:
        pending_dates.update(full_report.get("pending_dates", []))
        if not stale:
            candidates = _cached_date_update_candidates(
                str(context.data_root.resolve()), str(context.shift_root.resolve()),
                str(context.init_root.resolve()), _report_cache_key(state), revision, version[0],
            )
            pending_dates.update(
                str(item["date"]) for item in candidates
                if not item["is_new"] and item["status"] in {"changed", "shift_missing"}
            )
    full_init_ready = (
        bool(full_summary["exists"]) and has_report and full_report.get("status") == "ready"
        and not stale and not pending_dates
    )
    test_summary = cached_dataset_summary(str(context.init_test_root.resolve()), version)
    hierarchy_summary = cached_dataset_hierarchy_summary(
        str(context.init_root.resolve()),
        json.dumps(context.hierarchy.to_payload(), ensure_ascii=False, sort_keys=True),
        version,
    )
    hierarchy_levels = hierarchy_summary.get("levels") or []
    class_count = int(hierarchy_levels[-1]["count"]) if hierarchy_levels else 0
    metrics = st.columns(5)
    metrics[0].metric(
        "状态",
        "已生成" if full_init_ready else "待重建" if full_summary["exists"] else "未生成",
    )
    metrics[1].metric("末层类别数", f"{class_count} 个")
    metrics[2].metric("来源组数", f"{full_summary['folder_count']} 个")
    metrics[3].metric("init 光谱", f"{full_summary['file_count']} 条")
    metrics[4].metric("init_test 光谱", f"{test_summary['file_count']} 条")
    supplement = full_report.get("supplement") if has_report else None
    if isinstance(supplement, dict) and supplement.get("targets"):
        published = sum(
            cached_dataset_summary(str(context.init_root / target), version)["file_count"]
            for target in supplement["targets"]
        )
        if published != supplement["file_count"]:
            st.warning(
                f"已发布的补充光谱有 {published} 条，构建记录为 {supplement['file_count']} 条。"
                "可用「检查补充数据」核对。"
            )
    if isinstance(full_report, dict) and not full_init_ready:
        if pending_dates:
            st.caption("待同步日期：" + "、".join(sorted(pending_dates)) + "。在下方「按日期更新 init / init_test」处理。")
        if full_report.get("supplement_pending") or (full_report.get("status") == "pending" and not full_report.get("pending_dates")):
            st.caption("补充数据待同步，请重建全量 init。")
        if stale:
            st.caption("层级配置已变化，请重建全量 init。")
    if hierarchy_levels:
        st.caption(
            "层级计数："
            + "；".join(f"{level['name']} {level['count']} 个" for level in hierarchy_levels)
        )
    if context.hierarchy.is_flat:
        _render_flat_label_counts(context)
    else:
        _render_taxon_counts(context.init_root, context.hierarchy)
    eligible_dates = sorted(state.affine_completed_dates, key=build_natural_key)
    test_candidates = _list_test_sources(context, eligible_dates)
    test_selection_key = "full_init_test_selection"
    returned_source = st.session_state.pop("test_return_removed_source", None)
    if returned_source is not None:
        st.session_state[test_selection_key] = [value for value in st.session_state.get(test_selection_key, []) if value != returned_source]
    exported_source = st.session_state.pop("test_export_added_source", None)
    if exported_source is not None:
        st.session_state[test_selection_key] = sorted(set(st.session_state.get(test_selection_key, [])) | {exported_source}, key=build_natural_key)
    _sync_test_selection(
        context,
        test_candidates,
        test_selection_key,
    )
    _render_default_test_selection_button(
        context,
        test_candidates,
        test_selection_key,
    )
    selected_test = st.multiselect(
        "选择进入 init_test 的来源文件夹",
        test_candidates,
        format_func=lambda value: value.replace("/", " / "),
        key=test_selection_key,
    )
    supplement_plan = None
    supplement_ready = context.hierarchy.is_flat
    if not context.hierarchy.is_flat:
        scope, supplement_plan, confirmed = _render_supplement_preflight(context, catalog)
        supplement_ready = (
            catalog is not None and supplement_plan is not None and not supplement_plan.errors and confirmed
        )
    if st.button(
        "从 shift_data 重建全量 init",
        disabled=not supplement_ready,
        width="stretch",
        key="rebuild_full_init",
    ):
        try:
            if supplement_plan is not None:
                current_plan = prepare_supplement_plan(
                    context.supplement_root, context.init_root, catalog, context.hierarchy,
                )
                if current_plan != supplement_plan:
                    st.session_state[SUPPLEMENT_PREVIEW_KEY] = (scope, current_plan)
                    st.session_state[SUPPLEMENT_RECONFIRM_KEY] = True
                    set_flash("dataset", "补充数据计划已变化，请核对后重新确认。", kind="warning")
                    st.rerun()
            with st.status("正在重建全量 init…", expanded=True) as status:
                progress = st.progress(0.0, text="正在校验日期门禁并收集来源文件夹…")

                def report_copy_progress(date_name: str, processed: int, total: int) -> None:
                    """按已复制光谱数刷新全量 init 构建进度。"""
                    progress.progress(
                        progress_ratio(processed, total),
                        text=f"[{processed}/{total} 条光谱] 正在处理 {date_name}…",
                    )

                report = run_full_init(
                    context.dataset_spec,
                    state,
                    context.state_file,
                    catalog,
                    selected_test_folders=selected_test,
                    plan=supplement_plan,
                    progress_callback=report_copy_progress,
                )
                progress.progress(1.0, text="全量 init 写入完成")
                status.update(label="全量 init 重建完成", state="complete", expanded=False)
            invalidate_ui_cache(*INVALIDATE_DATASET)
            st.session_state.pop(SUPPLEMENT_PREVIEW_KEY, None)
            st.session_state.pop(SUPPLEMENT_CONFIRM_KEY, None)
            if context.hierarchy.is_flat:
                set_flash(
                    "dataset",
                    f"init 生成完成：{report['count']['file_count']} 条光谱，"
                    f"{report['test_folder_count']} 个测试组",
                )
            else:
                supplement = report["supplement"]
                supplement_note = (
                    f"已写入 {supplement['folder_count']} 个补充文件夹（{supplement['file_count']} 条光谱）"
                    if supplement["folder_count"]
                    else "未写入补充数据"
                )
                set_flash(
                    "dataset",
                    f"init 生成完成，{supplement_note}",
                )
            st.rerun()
        except UI_ACTION_ERRORS as error:
            render_action_error("全量 init 生成", error)

    if has_report and full_summary["exists"]:
        _render_date_dataset_update(context, state, catalog, candidates)
    _render_dataset_transfer(context, state, catalog, False)
    _render_dataset_transfer(context, state, catalog, True)

    if catalog is None:
        st.info("请先修复分类 Excel")
    else:
        _render_prefix_plot_section(
            context.init_root,
            context.fig_root,
            "full_init",
            InputConfig(bad_bands=context.bad_bands),
            flat=context.hierarchy.is_flat,
            hierarchy=context.hierarchy,
        )
        _render_affine_compensation(context, state, catalog)
    _render_processed_dataset_build(context, full_summary["file_count"], test_summary["file_count"])

