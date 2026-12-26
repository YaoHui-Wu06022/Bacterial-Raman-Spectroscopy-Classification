"""数据清洗页面：当前日期、当前文件夹、当前页的增量审核。"""

from __future__ import annotations

from collections.abc import Callable
from io import BytesIO
from pathlib import Path

import streamlit as st

from ramanv2.data.naming import BEAD_FOLDER_NAME, NON_TRAINING_FOLDER_NAMES
from ramanv2.common.paths import build_natural_key
from ramanv2.core.config import InputConfig
from ramanv2.data.dataset_mapping import DatasetMapping
from ramanv2.data.calibration.affine import load_calibration_report
from ramanv2.pipeline.cleaning import (
    ReviewFolder,
    SpectrumItem,
    commit_folder_items,
    commit_paths,
    complete_folder,
    compute_bead_fingerprint,
    discard_removed_folder,
    refresh_completed_dates,
    reconcile_cleaning_records,
    reopen_date_review,
    scan_date_names,
    scan_review_folder_names,
    scan_review_folders,
    sync_folder_catalog,
    sync_legacy_approved_bead,
    toggle_mark_path,
    unmark_paths,
)
from ramanv2.pipeline.deleted_data import (
    DeletedFolder,
    DeletedSpectrum,
    purge_deleted_spectra,
    restore_deleted_folder,
    restore_deleted_spectra,
    scan_deleted_folders,
    scan_deleted_spectra,
)
from ramanv2.pipeline.state import PipelineState, load_pipeline_state, write_pipeline_state
from ramanv2.pipeline.lineage import mark_folders_reviewed
from ramanv2.ui.components.spectrum_grid import (
    PAGE_SIZE,
    build_spectrum_card,
    render_page_controls,
    render_spectrum_grid,
    resolve_page_bounds,
)
from ramanv2.ui.formatting import progress_ratio
from ramanv2.ui.page_context import PageContext
from ramanv2.ui.page_state import (
    INVALIDATE_ALL,
    INVALIDATE_CLEANING,
    INVALIDATE_CLEANING_AFFINE_DATASET,
    INVALIDATE_CLEANING_DATASET,
    INVALIDATE_SPECTRA,
    UI_ACTION_ERRORS,
    invalidate_ui_cache,
    load_page_review_state,
    load_page_state,
    render_action_error,
    render_flash,
    set_flash,
    write_page_state,
    ui_cache_version,
)


DATE_CACHE_KEY = "cleaning_current_date_cache"
DATE_CACHE_NAME_KEY = "cleaning_current_date_name"


def _normalize_relative_path(path: object) -> str:
    """把组件回传的路径统一为正斜杠形式。"""
    return str(path).replace("\\", "/")


def _apply_page_selection(page_paths: set[str], marked: set[str], chosen: set[str], *, remove, add) -> bool:
    """把页内选中差集应用到当前选择；无变化时返回 False。"""
    current = marked.intersection(page_paths)
    target = chosen.intersection(page_paths)
    if target == current:
        return False
    remove(current - target)
    add(target - current)
    return True


def _deleted_records(data_root: Path | str, mapping: DatasetMapping) -> list[DeletedSpectrum]:
    """每次进入恢复区或切换筛选重扫目录，避免跨会话复用失效的归档清单。"""
    return scan_deleted_spectra(Path(data_root), mapping, include_bead=True)


def _deleted_folders(data_root: Path | str) -> list[DeletedFolder]:
    """扫描整夹删除区，同样不缓存（理由见 ``_deleted_records``）。"""
    return scan_deleted_folders(Path(data_root))


def _clear_date_cache() -> None:
    st.session_state.pop(DATE_CACHE_KEY, None)
    st.session_state.pop(DATE_CACHE_NAME_KEY, None)


def _load_current_date(
    context: PageContext,
    state: PipelineState,
    date_name: str,
    physical_names: set[str],
) -> dict[str, ReviewFolder]:
    cached = st.session_state.get(DATE_CACHE_KEY)
    cached_date = st.session_state.get(DATE_CACHE_NAME_KEY)
    revision = (str(context.data_root), date_name, frozenset(physical_names), ui_cache_version("cleaning"))
    if cached_date == revision and isinstance(cached, dict):
        return cached
    folders = scan_review_folders(
        context.data_root,
        [date_name],
        state.cleaning.folder_catalog,
        set(),
    )
    before = {key: set(value) for key, value in state.cleaning.folder_catalog.items()}
    legacy_bead_synced = (
        BEAD_FOLDER_NAME in physical_names
        and sync_legacy_approved_bead(context.data_root, context.shift_root, state.cleaning, date_name)
    )
    sync_folder_catalog(state.cleaning, folders)
    refresh_completed_dates(state.cleaning)
    if legacy_bead_synced or state.cleaning.folder_catalog != before:
        write_page_state(context, state)
    catalog = {folder.key: folder for folder in folders}
    st.session_state[DATE_CACHE_KEY] = catalog
    st.session_state[DATE_CACHE_NAME_KEY] = revision
    return catalog


def _current_folders(catalog: dict[str, ReviewFolder], state: PipelineState) -> list[ReviewFolder]:
    return [
        folder
        for folder in catalog.values()
        if folder.key not in state.cleaning.completed_folder_keys
    ]


def _folder_page_items(folder: ReviewFolder, page_index: int) -> list[SpectrumItem]:
    start = page_index * PAGE_SIZE
    return [
        SpectrumItem(path, folder.date_name, folder.folder_name, path.rsplit("/", 1)[-1])
        for path in folder.relative_paths[start:start + PAGE_SIZE]
    ]


def _build_cards(root: Path, items: list[SpectrumItem]) -> list[dict[str, object]]:
    return [
        build_spectrum_card(
            root / item.relative_path,
            item.relative_path,
            f"{item.date_name} / {item.folder_name} / {item.file_name}",
        )
        for item in items
    ]


def _next_pending_date(dates: list[str], state: PipelineState) -> str | None:
    return next((date_name for date_name in dates if date_name not in state.cleaning.completed_date_names), None)


def _set_next_folder_or_date(
    state: PipelineState,
    dates: list[str],
    catalog: dict[str, ReviewFolder],
) -> None:
    remaining = _current_folders(catalog, state)
    if remaining:
        state.cleaning.current_folder_key = remaining[0].key
        return
    refresh_completed_dates(state.cleaning)
    next_date = _next_pending_date(dates, state)
    state.cleaning.current_date_name = next_date
    state.cleaning.current_folder_key = None
    _clear_date_cache()


def _commit_current_folder(
    context: PageContext,
    state: PipelineState,
    dates: list[str],
    catalog: dict[str, ReviewFolder],
    folder: ReviewFolder,
) -> bool:
    paths = set(folder.relative_paths)
    marked = state.cleaning.marked_paths.intersection(paths)
    result = commit_paths(
        context.data_root,
        state,
        context.state_file,
        marked,
        shift_root=context.shift_root,
    )
    if result.missing_paths:
        set_flash("cleaning", f"有 {len(result.missing_paths)} 条文件不存在，当前夹暂未完成", kind="warning")
        return False
    bead_fingerprint = (
        compute_bead_fingerprint(context.data_root, folder.date_name)
        if folder.folder_name == BEAD_FOLDER_NAME
        else None
    )
    complete_folder(state.cleaning, folder, bead_fingerprint=bead_fingerprint)
    if folder.folder_name != BEAD_FOLDER_NAME:
        mark_folders_reviewed(context.data_root, [folder.key], reviewed=True)
    if not (context.data_root / folder.date_name / folder.folder_name).exists():
        catalog.pop(folder.key, None)
        discard_removed_folder(state.cleaning, folder)
    else:
        catalog[folder.key] = ReviewFolder(folder.key, folder.date_name, folder.folder_name, ())
    _set_next_folder_or_date(state, dates, catalog)
    write_page_state(context, state)
    invalidate_ui_cache(*INVALIDATE_CLEANING)
    return True


def _restore_card_data(root: Path, record: DeletedSpectrum) -> dict[str, object]:
    """将删除目录中的光谱转换为选择网格卡片。"""
    return build_spectrum_card(
        root / record.source_relative_path,
        record.relative_path,
        f"{record.date_name} / {record.folder_name} / {record.file_name}",
        "待恢复",
    )


def _render_reopen_section(
    context: PageContext,
    state: PipelineState,
    dates: list[str],
    physical_catalog: dict[str, set[str]],
) -> None:
    """让已完成日期的普通样本重新进入审核队列；小球数据未变化时保留审核状态。"""
    completed = [
        name
        for name in dates
        if name in state.cleaning.completed_date_names
        and any(folder != BEAD_FOLDER_NAME for folder in physical_catalog.get(name, set()))
    ]
    if not completed:
        return
    with st.expander("重新审核已完成日期", expanded=False):
        st.caption("重置所选日期普通样本的审核状态；小球数据未变化时保留已审核状态")
        selected = st.selectbox("选择日期", completed, key="cleaning_reopen_date")
        if st.button("重新审核该日期", key="cleaning_reopen_confirm", width="stretch"):
            folder_names = sorted(
                scan_review_folder_names(context.data_root / selected),
                key=build_natural_key,
            )
            folders = [
                ReviewFolder(f"{selected}/{name}", selected, name, ())
                for name in folder_names
            ]
            has_bead = BEAD_FOLDER_NAME in folder_names
            if has_bead:
                sync_legacy_approved_bead(
                    context.data_root, context.shift_root, state.cleaning, selected,
                )
            bead_fingerprint = (
                compute_bead_fingerprint(context.data_root, selected) if has_bead else None
            )
            reopened = reopen_date_review(
                state.cleaning,
                selected,
                folders,
                bead_fingerprint=bead_fingerprint,
            )
            normal_keys = [
                folder.key for folder in reopened if folder.folder_name != BEAD_FOLDER_NAME
            ]
            if normal_keys:
                mark_folders_reviewed(context.data_root, normal_keys, reviewed=False)
            _clear_date_cache()
            invalidate_ui_cache(*INVALIDATE_CLEANING)
            write_page_state(context, state)
            if not reopened:
                set_flash("cleaning", f"{selected} 没有待复审的普通样本文件夹", kind="info")
            elif has_bead and f"{selected}/{BEAD_FOLDER_NAME}" in state.cleaning.completed_folder_keys:
                set_flash("cleaning", f"{selected} 的普通样本已重新进入审核队列（保留小球审核状态）")
            else:
                set_flash("cleaning", f"{selected} 已重新进入审核队列")
            st.rerun()


@st.fragment
def _render_restore_section(context: PageContext) -> None:
    """显示人工删除普通光谱恢复入口；小球目录不进入该流程。"""
    if not st.checkbox("删除数据恢复", key="restore_open"):
        return
    try:
        mapping = context.dataset_mapping()
    except UI_ACTION_ERRORS as error:
        render_action_error("Profile 配置加载", error)
        return
    try:
        records = _deleted_records(context.data_root, mapping)
    except UI_ACTION_ERRORS as error:
        render_action_error("删除数据扫描", error)
        return
    
    # 过滤小球已批准日期的记录
    bead_dates = {item.date_name for item in records if item.folder_name == BEAD_FOLDER_NAME}
    approved_bead_dates = {
        date_name
        for date_name in bead_dates
        if (load_calibration_report(context.shift_root, date_name) or {}).get("status")
        == "manual_approved"
    }
    records = tuple(
        item
        for item in records
        if item.folder_name != BEAD_FOLDER_NAME or item.date_name not in approved_bead_dates
    )
    
    with st.container(border=True):
        if not records:
            st.info("人工删除区没有可恢复的普通光谱")
            return

        species_map = {
            (
                f"小球 / 小球 / {item.folder_name}"
                if item.folder_name == BEAD_FOLDER_NAME
                else f"{item.genus} / {item.prefix} / {item.folder_name}"
            ): (item.genus, item.prefix, item.folder_name)
            for item in records
        }
        species_options = sorted(species_map, key=build_natural_key)
        
        # 如果当前选择的物种不在列表中，自动顺延到下一个可用的物种
        current_species = st.session_state.get("restore_species_label")
        if current_species and current_species not in species_options and species_options:
            # 找到当前物种应该插入的位置，然后选择该位置之后的第一个物种
            # 手动比较 key 来找到位置
            current_key = build_natural_key(current_species)
            insert_pos = 0
            for i, species in enumerate(species_options):
                if build_natural_key(species) >= current_key:
                    insert_pos = i
                    break
            else:
                insert_pos = len(species_options)
            # 如果位置在末尾，循环到第一个；否则选择下一个
            next_species = species_options[0] if insert_pos >= len(species_options) else species_options[insert_pos]
            st.session_state["restore_species_label"] = next_species
            st.info(f"「{current_species}」已无光谱，切换到「{next_species}」")
        
        species_label = st.selectbox("选择类别", species_options, key="restore_species_label")
        _, selected_prefix, selected_folder = species_map[species_label]
        date_options = sorted(
            {item.date_name for item in records if item.prefix == selected_prefix and item.folder_name == selected_folder},
            key=build_natural_key,
        )
        selected_date = st.selectbox("选择日期", date_options, key="restore_date_name")
        visible = [
            item
            for item in records
            if item.date_name == selected_date and item.prefix == selected_prefix and item.folder_name == selected_folder
        ]
        _render_restore_grid(context, mapping, selected_date, selected_folder, visible)


@st.fragment
def _render_restore_grid(
    context: PageContext, mapping: DatasetMapping, selected_date: str, selected_folder: str,
    visible: list[DeletedSpectrum],
) -> None:
    """恢复区翻页与点选只重跑当前网格，文件移动后才刷新归档目录。"""
    with st.container():
        page_key = "restore_page_index"
        scope_key = "restore_scope"
        scope = f"{selected_date}/{selected_folder}"
        if st.session_state.get(scope_key) != scope:
            st.session_state[scope_key] = scope
            st.session_state[page_key] = 0
            st.session_state["restore_selected_paths"] = set()
            # 切换文件夹后必须重新确认，避免沿用上一批的彻底删除确认。
            st.session_state["restore_purge_confirm"] = False
        page_count, page_index = resolve_page_bounds(
            len(visible),
            int(st.session_state.get(page_key, 0)),
        )
        selected_paths = set(st.session_state.get("restore_selected_paths", set()))
        selected_paths.intersection_update(item.relative_path for item in visible)
        st.session_state["restore_selected_paths"] = selected_paths
        st.caption(f"删除文件夹：{selected_folder} · 共 {len(visible)} 条 · 已选择 {len(selected_paths)} 条")
        render_page_controls(
            page_index,
            page_count,
            key_prefix="restore",
            page_key=page_key,
        )

        items = visible[page_index * PAGE_SIZE:(page_index + 1) * PAGE_SIZE]
        page_paths = {item.relative_path for item in items}
        grid_key = f"restore-grid-{scope}-{page_index}"
        render_spectrum_grid(
            [_restore_card_data(context.data_root, item) for item in items],
            selected_paths=selected_paths.intersection(page_paths),
            key=grid_key,
            on_change=lambda: _save_restore_selection(grid_key, page_paths),
        )

        confirm_purge = st.checkbox(
            "我确认彻底删除（不可恢复）",
            key="restore_purge_confirm",
            value=False,
        )
        actions = st.columns(3)
        if actions[0].button("清除当前选择", key="restore_clear_selection", width="stretch"):
            st.session_state["restore_selected_paths"] = set()
            st.rerun()
        if actions[1].button(
            "确认恢复",
            key="restore_confirm",
            disabled=not selected_paths,
            width="stretch",
        ):
            try:
                with st.status("正在恢复光谱…", expanded=True) as restore_status:
                    st.write("正在把人工删除的原始谱移回 cosmic_data")
                    st.write("正在作废受影响日期的 init 记录（shift 由重建入口生成）")
                    result = restore_deleted_spectra(
                        context.data_root,
                        context.shift_root,
                        context.state_file,
                        mapping,
                        selected_paths,
                    )
                    restore_status.update(
                        label=f"恢复完成：{result['restored_file_count']} 条光谱",
                        state="complete",
                        expanded=False,
                    )
                st.session_state.pop("restore_selected_paths", None)
                _clear_date_cache()
                invalidate_ui_cache(*INVALIDATE_CLEANING_AFFINE_DATASET)
                if result.get("status") == "bead_restored":
                    set_flash(
                        "cleaning",
                        f"已恢复 {result['restored_file_count']} 条小球谱；需到「仿射校准」重新分析",
                    )
                else:
                    set_flash(
                        "cleaning",
                        f"已恢复 {result['restored_file_count']} 条光谱；"
                        "shift 到「仿射校准」重建，init 到「数据集获取」重建",
                    )
                st.rerun()
            except UI_ACTION_ERRORS as error:
                render_action_error("恢复", error)
        if actions[2].button(
            "彻底删除",
            key="restore_purge_confirm_button",
            disabled=not selected_paths or not confirm_purge,
            width="stretch",
        ):
            try:
                with st.status("正在彻底删除…", expanded=True) as purge_status:
                    st.write(f"正在永久删除 {len(selected_paths)} 条光谱，无法恢复")
                    st.write("正在清理变空的删除文件夹")
                    result = purge_deleted_spectra(
                        context.data_root,
                        context.state_file,
                        selected_paths,
                    )
                    purge_status.update(
                        label=f"彻底删除完成：{result['purged_file_count']} 条光谱",
                        state="complete",
                        expanded=False,
                    )
                st.session_state.pop("restore_selected_paths", None)
                st.session_state.pop("restore_purge_confirm", None)
                invalidate_ui_cache(*INVALIDATE_CLEANING_DATASET)
                set_flash(
                    "cleaning",
                    f"已彻底删除 {result['purged_file_count']} 条光谱",
                )
                st.rerun()
            except UI_ACTION_ERRORS as error:
                render_action_error("彻底删除", error)


@st.dialog("确认整夹删除", width="small")
def _confirm_folder_removal(source_id: str, remove_folder: Callable[[], None]) -> None:
    """只在确认按钮触发时归档弹窗中显示的文件夹。"""
    st.text(source_id)
    st.caption("文件夹将移到整夹删除区，可在「整夹删除恢复」中恢复。")
    cancel, confirm = st.columns(2)
    if cancel.button("取消", width="stretch"):
        st.rerun()
    if confirm.button("确认删除", type="primary", width="stretch"):
        try:
            remove_folder()
        except UI_ACTION_ERRORS as error:
            render_action_error("整夹删除", error)


def _render_folder_removal_section(context: PageContext, physical_catalog: dict[str, set[str]]) -> None:
    """选择任意活动源文件夹，整夹归档并标记 init 待重建。"""
    source_ids = [
        f"{date_name}/{folder_name}"
        for date_name, folder_names in physical_catalog.items()
        for folder_name in sorted(folder_names - NON_TRAINING_FOLDER_NAMES, key=build_natural_key)
        if not folder_name.startswith(".")
    ]
    # 有可移除文件夹时保持展开
    has_folders = len(source_ids) > 0
    expand_folder_remove = st.session_state.get("folder_remove_expand", False) or has_folders
    with st.expander("文件夹移除", expanded=expand_folder_remove):
        if not source_ids:
            st.info("没有可移除的文件夹")
            return
        source_id = st.selectbox("选择要移除的文件夹", source_ids, key="cleaning_remove_source_folder")
        def remove_selected_folder() -> None:
            date_name, folder_name = source_id.split("/", 1)
            commit_folder_items(
                context.data_root,
                load_page_state(context),
                context.state_file,
                ReviewFolder(source_id, date_name, folder_name, ()),
            )
            _clear_date_cache()
            invalidate_ui_cache(*INVALIDATE_CLEANING_DATASET)
            st.session_state.pop("cleaning_remove_source_folder", None)
            st.session_state["folder_remove_expand"] = True
            set_flash("cleaning", f"已整夹删除 {source_id}，init 待重建")
            st.rerun()

        if st.button("整夹删除", key="cleaning_remove_folder_confirm", width="stretch"):
            _confirm_folder_removal(source_id, remove_selected_folder)


@st.fragment
def _render_folder_restore_section(context: PageContext) -> None:
    """显示整夹删除恢复入口；只移动 folder_delete 中的完整目录。"""
    if not st.checkbox("整夹删除恢复", key="folder_restore_open"):
        return
    try:
        folders = _deleted_folders(context.data_root)
    except UI_ACTION_ERRORS as error:
        render_action_error("整夹删除扫描", error)
        return
    with st.container(border=True):
        if not folders:
            st.info("整夹删除区没有可恢复的文件夹")
            return
        labels = [f"{item.date_name} / {item.folder_name}（{item.file_count} 条）" for item in folders]
        selected_label = st.selectbox("选择整夹", labels, key="folder_restore_source")
        selected = folders[labels.index(selected_label)]
        st.caption("整夹恢复只移回 cosmic_data；shift 到「仿射校准」重建，init 到「数据集获取」重建")
        if not st.button("恢复整夹到 cosmic_data", key="folder_restore_confirm", width="stretch"):
            return
        try:
            result = restore_deleted_folder(
                context.data_root,
                context.state_file,
                selected.relative_path,
            )
            st.session_state.pop("folder_restore_source", None)
            _clear_date_cache()
            invalidate_ui_cache(*INVALIDATE_SPECTRA)
            set_flash(
                "cleaning",
                f"已恢复整夹 {selected.relative_path}（{result['restored_file_count']} 条）；"
                "shift 到「仿射校准」重建",
            )
            st.rerun()
        except UI_ACTION_ERRORS as error:
            render_action_error("整夹恢复", error)


def _save_grid_selection(
    context: PageContext, grid_key: str, folder_key: str, page_paths: set[str],
) -> None:
    """从 SQLite 读取审核草稿，保存当前网格的差集，无需重新计算日期门禁。"""
    event = st.session_state.get(grid_key)
    if not isinstance(event, dict) or event.get("event") != "selection":
        return
    state = load_pipeline_state(context.state_file)
    if state.cleaning.current_folder_key != folder_key:
        return
    chosen = {_normalize_relative_path(path) for path in event.get("selected_paths", [])}

    def remove(paths: set[str]) -> None:
        unmark_paths(state.cleaning, paths)

    def add(paths: set[str]) -> None:
        for path in paths:
            toggle_mark_path(state.cleaning, path)

    if _apply_page_selection(page_paths, state.cleaning.marked_paths, chosen, remove=remove, add=add):
        write_pipeline_state(context.state_file, state)
    # 组件回调先于片段重跑，重用刚读取并保存的状态。
    st.session_state["cleaning_grid_state"] = (context.state_file, state)


def _save_restore_selection(grid_key: str, page_paths: set[str]) -> None:
    """删除恢复区与主网格共用同一套页内选中差集逻辑。"""
    event = st.session_state.get(grid_key)
    if not isinstance(event, dict) or event.get("event") != "selection":
        return
    selected = set(st.session_state.get("restore_selected_paths", set()))
    chosen = {_normalize_relative_path(path) for path in event.get("selected_paths", [])}
    if not _apply_page_selection(
        page_paths, selected, chosen, remove=selected.difference_update, add=selected.update
    ):
        return
    st.session_state["restore_selected_paths"] = selected


ANALYSIS_EDITOR_KEY = "analysis_removal_editor"
ANALYSIS_REPORT_KEY = "analysis_removal_report_v3"


def _clear_analysis_editor_state() -> None:
    for key in list(st.session_state.keys()):
        if isinstance(key, str) and key.startswith(ANALYSIS_EDITOR_KEY):
            st.session_state.pop(key, None)


def _run_analysis_removal_analysis(context: PageContext, mapping, gate) -> None:
    from ramanv2.data.heterogeneity import analyze_library

    def update(message: str, done: int, total: int) -> None:
        progress.progress(progress_ratio(done, total), text=f"{message}（{done}/{total}）")

    try:
        with st.status("正在分析全库光谱…", expanded=True) as status:
            progress = st.progress(0.0, text="扫描来源文件夹")
            report = analyze_library(
                context.shift_root,
                None,
                mapping,
                cosmic_folder_keys=set(gate.cosmic_folder_keys),
                progress_callback=update,
                input_config=InputConfig(bad_bands=context.bad_bands),
            )
            status.update(
                label=(
                    f"已扫描 {report.scanned_folders} 个文件夹 / {report.scanned_samples} 条光谱"
                ),
                state="complete",
                expanded=False,
            )
    except UI_ACTION_ERRORS as error:
        render_action_error("分析", error)
        return
    st.session_state[ANALYSIS_REPORT_KEY] = report
    _clear_analysis_editor_state()
    st.rerun()


def _render_skipped_spectra(errors: tuple[str, ...]) -> None:
    """展示预处理失败被跳过的光谱；没有跳过项时不渲染。"""
    if not errors:
        return
    with st.expander(f"跳过的光谱（{len(errors)} 条）", expanded=False):
        for error in errors[:50]:
            st.write(error)
        if len(errors) > 50:
            st.caption(f"另有 {len(errors) - 50} 条未显示")


def _render_analysis_removal_section(context: PageContext, state: PipelineState) -> None:
    """全库高异常分析、预览勾选与二次确认剔除，只在清洗完成后出现。"""
    if not st.checkbox("全库高异常剔除", key="analysis_removal_open"):
        return
    import pandas as pd
    from ramanv2.data.heterogeneity import HeterogeneityReport
    from ramanv2.pipeline.anomaly_removal import check_analysis_gate, execute_analysis_removal, plot_analysis_evidence

    try:
        mapping = context.dataset_mapping()
    except UI_ACTION_ERRORS as error:
        render_action_error("Profile 配置加载", error)
        return
    gate = check_analysis_gate(
        context.data_root,
        context.shift_root,
        None,
        context.init_root,
        mapping,
        state.cleaning.folder_catalog,
        state.cleaning.completed_folder_keys,
        hierarchy=context.hierarchy,
    )
    report = st.session_state.get(ANALYSIS_REPORT_KEY)
    if not isinstance(report, HeterogeneityReport):
        report = None

    with st.container(border=True):
        if not gate.ready_enable:
            st.warning("当前还不能进行全库分析：")
            for issue in gate.issues[:8]:
                st.write(f"- {issue}")
            if len(gate.issues) > 8:
                st.caption(f"另有 {len(gate.issues) - 8} 条问题未显示，修正后重试")
            if report is not None and st.button("清除已有分析结果", key="analysis_clear_stale"):
                st.session_state.pop(ANALYSIS_REPORT_KEY, None)
                _clear_analysis_editor_state()
                st.rerun()
            return

        actions = st.columns([1, 1, 2])
        if actions[0].button(
            "重新分析" if report is not None else "开始分析",
            key="analysis_run",
            width="stretch",
        ):
            _run_analysis_removal_analysis(context, mapping, gate)
        if report is not None and actions[1].button(
            "清除分析结果",
            key="analysis_clear",
            width="stretch",
        ):
            st.session_state.pop(ANALYSIS_REPORT_KEY, None)
            _clear_analysis_editor_state()
            st.rerun()

        if report is None:
            return

        st.caption(f"已扫描 {report.scanned_folders} 个文件夹，共 {report.scanned_samples} 条光谱")
        if not report.folders:
            st.info("未发现需复核的异常谱")
            _render_skipped_spectra(report.errors)
            return

        folder_frame = pd.DataFrame(report.folder_records())
        sample_frame = pd.DataFrame(report.sample_records())
        auto_count = int(sample_frame["auto_candidate"].sum())
        candidates = sample_frame[sample_frame["reason"] != ""]
        metrics = st.columns(3)
        metrics[0].metric("入选文件夹", len(folder_frame))
        metrics[1].metric("检出异常谱", auto_count)
        metrics[2].metric("跳过光谱", len(report.errors))
        st.caption("已默认勾选全部检出异常谱（少数样本子簇、局部异峰、成对偏离、整谱偏离），可按需取消后确认归档。")
        _render_skipped_spectra(report.errors)

        with st.expander("文件夹级判定", expanded=False):
            display_columns = [
                "folder_key",
                "label",
                "genus",
                "source_kind",
                "n_samples",
                "minority_count",
                "minority_fraction",
                "cluster_separation",
                "dispersion_ratio",
                "auto_candidate_count",
            ]
            st.dataframe(
                folder_frame[display_columns].sort_values(
                    ["auto_candidate_count", "n_samples"],
                    ascending=[False, False],
                ),
                hide_index=True,
                width="stretch",
            )

        show_all = st.checkbox(
            "显示入选文件夹的全部样本",
            value=False,
            key=f"analysis_show_all_{report.generated_at}",
        )
        review_frame = (sample_frame if show_all else candidates).sort_values(
            ["auto_candidate", "distance_to_centroid"],
            ascending=[False, False],
        )
        editor_frame = pd.DataFrame(
            {
                "剔除": review_frame["auto_candidate"].astype(bool).to_numpy(),
                "文件夹": review_frame["folder_key"].to_numpy(),
                "样本": review_frame["file_name"].to_numpy(),
                "判定": review_frame["reason"].to_numpy(),
                "最大偏差位置 (cm⁻¹)": pd.to_numeric(review_frame["peak_wn"]).round(1).to_numpy(),
                "偏差 (SNV)": pd.to_numeric(review_frame["peak_delta"]).round(2).to_numpy(),
                "稳健 Z": pd.to_numeric(review_frame["robust_z"]).round(1).to_numpy(),
                "到质心": review_frame["distance_to_centroid"].round(3).to_numpy(),
            },
            index=review_frame["sample_id"].to_numpy(),
        )
        editor_key = f"{ANALYSIS_EDITOR_KEY}_{report.generated_at}_{int(show_all)}"
        edited = st.data_editor(
            editor_frame,
            hide_index=True,
            width="stretch",
            disabled=[column for column in editor_frame.columns if column != "剔除"],
            column_config={
                "剔除": st.column_config.CheckboxColumn("剔除", width="small"),
            },
            key=editor_key,
        )
        selected_ids = [
            str(sample_id)
            for sample_id, remove in zip(edited.index, edited["剔除"].astype(bool))
            if remove
        ]
        preview_id = st.selectbox(
            "光谱对照", editor_frame.index.tolist(), index=None, placeholder="选择一条光谱查看对照图",
            key=f"analysis_preview_{report.generated_at}_{int(show_all)}",
        )
        if preview_id:
            sample = report.samples_by_id[preview_id]
            image = BytesIO()
            plot_analysis_evidence(report.folders_by_key[sample.folder_key], sample, image, report.feature_axis)
            st.image(image.getvalue(), width="stretch")
        selected_frame = sample_frame[sample_frame["sample_id"].isin(selected_ids)]
        cosmic_count = int((selected_frame["source_kind"] == "cosmic").sum())
        extra_count = int((selected_frame["source_kind"] == "extra").sum())
        st.caption(
            f"已选 {len(selected_ids)} 条（cosmic {cosmic_count}，extra {extra_count}）；"
            "init 只标记待重建"
        )
        if st.button("重置为自动候选", key="analysis_reset_selection"):
            st.session_state.pop(editor_key, None)
            st.rerun()

        confirm = st.checkbox(
            "确认归档并移除选中光谱，init 标记待重建",
            value=False,
            key=f"analysis_confirm_{report.generated_at}_{int(show_all)}",
        )
        if st.button(
            "执行剔除",
            key="analysis_execute",
            disabled=not selected_ids or not confirm,
            width="stretch",
        ):
            def update_removal(message: str, done: int, total: int) -> None:
                removal_progress.progress(progress_ratio(done, total), text=f"{message}（{done}/{total}）")

            try:
                with st.status("正在归档并更新派生记录…", expanded=True) as status:
                    removal_progress = st.progress(0.0, text="准备归档")
                    result = execute_analysis_removal(
                        context.data_root,
                        context.shift_root,
                        None,
                        state,
                        context.state_file,
                        report,
                        selected_ids,
                        progress_callback=update_removal,
                    )
                    status.update(
                        label=f"剔除完成：{result['sample_count']} 条光谱（shift_data / cosmic_data）",
                        state="complete",
                        expanded=False,
                    )
                st.session_state.pop(ANALYSIS_REPORT_KEY, None)
                _clear_analysis_editor_state()
                _clear_date_cache()
                invalidate_ui_cache(*INVALIDATE_ALL)
                set_flash(
                    "cleaning",
                    f"已剔除 {result['sample_count']} 条光谱，init 待重建",
                )
                st.rerun()
            except UI_ACTION_ERRORS as error:
                render_action_error("剔除", error)


def _render_auxiliary_sections(
    context: PageContext, state: PipelineState, physical_catalog: dict[str, set[str]], *,
    include_analysis: bool = False,
) -> None:
    """渲染整夹恢复、文件夹移除、删除恢复与可选的全库异常剔除。"""
    _render_folder_restore_section(context)
    _render_folder_removal_section(context, physical_catalog)
    _render_restore_section(context)
    if include_analysis:
        _render_analysis_removal_section(context, state)


def render_cleaning_page(context: PageContext) -> None:
    st.title("数据清洗")
    if not context.data_root.is_dir():
        st.info("cosmic_data 不存在：请先到「宇宙射线去除」生成")
        return
    try:
        physical_catalog = {
            date: scan_review_folder_names(context.data_root / date) for date in scan_date_names(context.data_root)
        }
    except FileNotFoundError as error:
        st.error(str(error))
        return
    state = load_page_state(context)
    if reconcile_cleaning_records(context.data_root, state, physical_catalog=physical_catalog):
        _clear_date_cache()
        write_page_state(context, state)
    dates = [name for name, folders in physical_catalog.items() if folders]

    if st.button("重新扫描", key="cleaning_rescan"):
        _clear_date_cache()
        invalidate_ui_cache(*INVALIDATE_ALL)
        st.rerun()
    # 临时提示与复审入口占同一个固定位置，避免整页刷新后网格和恢复区的位置偏移。
    with st.container():
        render_flash("cleaning")
        _render_reopen_section(context, state, dates, physical_catalog)
    if not dates:
        st.warning("dataset/cosmic_data 下没有找到日期目录")
        _render_auxiliary_sections(context, state, physical_catalog)
        return

    pending_dates = [date_name for date_name in dates if date_name not in state.cleaning.completed_date_names]
    current_date = state.cleaning.current_date_name
    if current_date not in pending_dates:
        current_date = pending_dates[0] if pending_dates else None
        state.cleaning.current_date_name = current_date
        state.cleaning.current_folder_key = None
        if current_date is not None:
            write_page_state(context, state)

    if current_date is None:
        st.success("区间内所有文件夹已审核")
        _render_auxiliary_sections(context, state, physical_catalog, include_analysis=True)
        return

    try:
        catalog = _load_current_date(context, state, current_date, physical_catalog[current_date])
    except FileNotFoundError as error:
        st.error(str(error))
        return
    folders = _current_folders(catalog, state)
    if not folders:
        refresh_completed_dates(state.cleaning)
        state.cleaning.current_date_name = _next_pending_date(dates, state)
        state.cleaning.current_folder_key = None
        _clear_date_cache()
        write_page_state(context, state)
        st.rerun()

    folder_keys = {folder.key for folder in folders}
    if state.cleaning.current_folder_key not in folder_keys:
        state.cleaning.current_folder_key = folders[0].key
        write_page_state(context, state)
    current_index = next(index for index, folder in enumerate(folders) if folder.key == state.cleaning.current_folder_key)
    current_folder = folders[current_index]
    _render_current_folder(context, dates, catalog, current_folder)
    _render_auxiliary_sections(context, state, physical_catalog)
    st.caption("完成文件夹审核后可进行全库异常剔除")


@st.fragment
def _render_current_folder(
    context: PageContext,
    dates: list[str],
    catalog: dict[str, ReviewFolder],
    current_folder: ReviewFolder,
) -> None:
    """选谱和翻页只刷新当前文件夹；实际移除或完成审核后刷新整页。"""
    cached = st.session_state.pop("cleaning_grid_state", None)
    if cached is not None and cached[0] == context.state_file:
        state = cached[1]
    else:
        state = load_page_review_state(context)
    current_date = current_folder.date_name
    if state.cleaning.current_folder_key != current_folder.key:
        _clear_date_cache()
        st.rerun()
    page_key = f"cleaning_page_index:{current_folder.key}"
    page_count, page_index = resolve_page_bounds(
        len(current_folder.relative_paths),
        st.session_state.get(page_key, 0),
    )
    st.session_state[page_key] = page_index
    current_pending = state.cleaning.marked_paths.intersection(current_folder.relative_paths)
    date_total = len(catalog)
    date_done = sum(key in state.cleaning.completed_folder_keys for key in catalog)

    st.caption(
        f"当前日期 {current_date} · 当前文件夹 {current_folder.folder_name} · 点击光谱卡片切换移除状态"
    )
    metrics = st.columns(5)
    metrics[0].metric("当前日期", current_date)
    metrics[1].metric("当前文件夹", current_folder.folder_name)
    metrics[2].metric("剩余光谱", f"{len(current_folder.relative_paths)} 条")
    metrics[3].metric("当前夹待移除", f"{len(current_pending)} 条")
    metrics[4].metric("日期进度", f"{date_done} / {date_total}")

    with st.container(border=True):
        render_page_controls(
            page_index,
            page_count,
            key_prefix="cleaning_page",
            page_key=page_key,
        )
        row = st.columns(2)
        if row[0].button(
            "移除选中光谱",
            disabled=not current_pending,
            help="只移除已标记的光谱，继续审核本文件夹",
            width="stretch",
        ):
            try:
                state = load_page_state(context)
                result = commit_paths(
                    context.data_root,
                    state,
                    context.state_file,
                    current_pending,
                    shift_root=context.shift_root,
                )
            except UI_ACTION_ERRORS as error:
                render_action_error("移除", error)
            else:
                if result.missing_paths:
                    set_flash("cleaning", f"有 {len(result.missing_paths)} 条文件不存在，未移除", kind="warning")
                else:
                    set_flash("cleaning", f"已移除 {len(result.moved_paths)} 条光谱")
                _clear_date_cache()
                invalidate_ui_cache(*INVALIDATE_CLEANING_AFFINE_DATASET)
                st.rerun()
        if row[1].button(
            "完成当前夹",
            disabled=bool(current_pending),
            help="标记本文件夹已审核并进入下一个文件夹",
            width="stretch",
        ):
            state = load_page_state(context)
            _commit_current_folder(context, state, dates, catalog, current_folder)
            st.rerun()
        def remove_current_folder() -> None:
            state = load_page_state(context)
            result = commit_folder_items(context.data_root, state, context.state_file, current_folder)
            if result.missing_paths:
                st.warning(f"有 {len(result.missing_paths)} 条文件不存在，当前夹暂未完成")
            else:
                catalog.pop(current_folder.key, None)
                discard_removed_folder(state.cleaning, current_folder)
                _set_next_folder_or_date(state, dates, catalog)
                _clear_date_cache()
                invalidate_ui_cache(*INVALIDATE_CLEANING_DATASET)
                set_flash(
                    "cleaning",
                    f"已整夹删除 {current_folder.folder_name}，init 待重建",
                )
                write_page_state(context, state)
                st.rerun()

        if st.button("文件夹移除", width="stretch"):
            _confirm_folder_removal(current_folder.key, remove_current_folder)

    items = _folder_page_items(current_folder, page_index)
    page_paths = {item.relative_path for item in items}
    page_marked = state.cleaning.marked_paths.intersection(page_paths)
    grid_key = f"pipeline-grid-{current_folder.key}-{page_index}"
    render_spectrum_grid(
        _build_cards(context.data_root, items),
        selected_paths=page_marked,
        key=grid_key,
        on_change=lambda: _save_grid_selection(context, grid_key, current_folder.key, page_paths),
    )
