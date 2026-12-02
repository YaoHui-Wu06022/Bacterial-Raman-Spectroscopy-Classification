"""PB 补充与待入库光谱审核页。运行 python -m streamlit run tools/review_extra_data.py。"""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import re
import sys
from threading import Lock

import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from ramanv2.common.file_ops import move_files, preserve_paths, write_text_atomic  # noqa: E402
from ramanv2.common.paths import build_natural_key  # noqa: E402
from ramanv2.data.arc_data import list_arc_data_paths  # noqa: E402
from ramanv2.data.naming import EXTRA_MANUAL_DELETE_DIR_NAME, is_supplement_source_dir  # noqa: E402
from ramanv2.data.profiles import resolve_selection  # noqa: E402
from ramanv2.pipeline.anomaly_removal import _mark_full_init_pending  # noqa: E402
from ramanv2.pipeline.state import load_pipeline_state, pipeline_state_path_for_spec, write_pipeline_state  # noqa: E402
from ramanv2.ui.components.spectrum_grid import render_spectrum_grid  # noqa: E402
from ramanv2.ui.page_views.cleaning import PAGE_SIZE, _page_bounds, _render_page_controls, _spectrum_card  # noqa: E402


TEMPORARY_REVIEW_DIR = "临时查看"
TEMPORARY_REVIEW_START = {"AB": 10, "KP": 10, "SA": 7}
# 与 20261130 的 AB06、AB05、KP06、KP07 已逐谱核对，属于已入库副本。
TEMPORARY_DUPLICATE_FOLDERS = {"AB12", "AB17", "KP12", "KP14"}


def is_temporary_review_folder(folder: Path) -> bool:
    """临时页只纳入待审的短编号，跳过旧库副本和已入库的重命名副本。"""
    name = folder.name.upper()
    match = re.fullmatch(r"(AB|KP|SA)([0-9]{2})", name)
    return bool(
        match and int(match[2]) >= TEMPORARY_REVIEW_START[match[1]]
        and name not in TEMPORARY_DUPLICATE_FOLDERS
    )


@st.cache_resource
def _archive_lock():
    """同一审查服务的多个会话串行归档。"""
    return Lock()


def archive_spectra(review_root: Path, folder: Path, selected: set[str], state_path: Path | None) -> int:
    """归档当前组中的勾选谱，只有已入补充库的源变更才更新流水线状态。"""
    root = review_root.resolve()
    source = folder.resolve()
    archive_root = (root / EXTRA_MANUAL_DELETE_DIR_NAME).resolve()
    target = (archive_root / source.name).resolve()
    if (
        source.parent != root or not is_supplement_source_dir(source)
        or (state_path is None and not is_temporary_review_folder(source))
        or archive_root != root / EXTRA_MANUAL_DELETE_DIR_NAME or archive_root == source
        or target.parent != archive_root
    ):
        raise ValueError("来源或归档目录超出当前审查范围")
    files = {f.relative_to(root).as_posix(): f for f in list_arc_data_paths(source)}
    if not selected or not selected <= files.keys():
        raise ValueError("所选光谱已发生变化，请刷新后重新选择")
    moves = {files[path]: target / files[path].name for path in sorted(selected)}
    if any(p.resolve().parent != source or q.resolve().parent != target for p, q in moves.items()):
        raise ValueError("光谱路径超出当前文件夹")

    log = archive_root / "commit_log.jsonl"
    if log.resolve().parent != archive_root:
        raise ValueError("归档记录路径无效")
    state = load_pipeline_state(state_path) if state_path is not None else None
    record = {
        "committed_at": datetime.now(timezone.utc).isoformat(),
        "operation": "extra_manual_delete" if state_path is not None else "temporary_manual_delete",
        "files": [
            {"source": p.relative_to(root).as_posix(), "archive": q.relative_to(root).as_posix()}
            for p, q in moves.items()
        ],
    }
    with preserve_paths([log] if state_path is None else [state_path, log]):
        move_files(moves)
        try:
            previous = log.read_text(encoding="utf-8") if log.is_file() else ""
            write_text_atomic(log, previous + json.dumps(record, ensure_ascii=False) + "\n")
            if state_path is not None and state is not None:
                _mark_full_init_pending(state)
                write_pipeline_state(state_path, state)
            if not any(source.iterdir()):
                source.rmdir()
        except Exception:
            move_files({q: p for p, q in moves.items()})
            raise
    return len(moves)


def _store_grid_selection(grid_key: str, page_paths: set[str], marked_key: str) -> None:
    event = st.session_state.get(grid_key, {})
    if isinstance(event, dict) and event.get("event") == "selection":
        chosen = page_paths.intersection(event.get("selected_paths", []))
        st.session_state[marked_key] = (st.session_state[marked_key] - page_paths) | chosen


def render_review(dataset_dir: Path, state_path: Path) -> None:
    """按数据来源复用同一审谱网格，切换页码时保留选中状态。"""
    st.set_page_config(page_title="光谱审查", layout="wide")
    mode = st.sidebar.radio("审查范围", ("补充光谱", TEMPORARY_REVIEW_DIR))
    temporary_enable = mode == TEMPORARY_REVIEW_DIR
    review_root = dataset_dir / (TEMPORARY_REVIEW_DIR if temporary_enable else "extra_data")
    key_prefix = "temporary_review" if temporary_enable else "extra_review"
    marked_key = f"{key_prefix}_marked"
    message_key = f"{key_prefix}_message"
    st.title("临时光谱审查" if temporary_enable else "补充光谱审查")
    if message := st.session_state.pop(message_key, None):
        st.success(message)
    if not review_root.is_dir():
        st.info("未找到审查目录。")
        return
    folders = {
        folder.name: paths
        for folder in sorted(review_root.iterdir(), key=lambda item: build_natural_key(item.name))
        if is_supplement_source_dir(folder)
        and folder.resolve().parent == review_root.resolve()
        and (not temporary_enable or is_temporary_review_folder(folder))
        and (paths := list_arc_data_paths(folder, key=lambda item: build_natural_key(item.name)))
    }
    if not folders:
        st.info("当前没有可审查的光谱。")
        return
    name = st.selectbox(
        "待审文件夹" if temporary_enable else "补充组", folders,
        format_func=lambda key: f"{key} · {len(folders[key])} 条", key=f"{key_prefix}_folder",
    )
    paths = folders[name]
    marked = st.session_state.setdefault(marked_key, set())
    selected = marked.intersection(p.relative_to(review_root).as_posix() for p in paths)
    st.caption(f"点击卡片勾选或取消。当前组已选 {len(selected)} 条。")
    page_key = f"{key_prefix}_page:{name}"
    page_count, page_index = _page_bounds(len(paths), st.session_state.get(page_key, 0))
    _render_page_controls(page_index, page_count, key_prefix=key_prefix, page_key=page_key)
    if st.button("移除所选光谱", disabled=not selected, type="primary"):
        try:
            with _archive_lock():
                moved = archive_spectra(review_root, review_root / name, selected, None if temporary_enable else state_path)
        except (OSError, RuntimeError, ValueError) as error:
            st.error(f"移除失败：{error}")
        else:
            st.session_state[marked_key] = marked - selected
            st.session_state[message_key] = f"已移除 {moved} 条，保存在 manual_delete/{name}。"
            st.rerun()
    page = paths[page_index * PAGE_SIZE:(page_index + 1) * PAGE_SIZE]
    cards = [_spectrum_card(p, p.relative_to(review_root).as_posix(), p.name) for p in page]
    page_paths = {p.relative_to(review_root).as_posix() for p in page}
    grid_key = f"{key_prefix}_grid:{name}:{page_index}"
    render_spectrum_grid(
        cards, selected & page_paths, selected & page_paths, grid_key,
        on_change=lambda: _store_grid_selection(grid_key, page_paths, marked_key),
    )


if __name__ == "__main__":
    spec = resolve_selection("PB", project_root=PROJECT_ROOT).spec
    render_review(spec.directory, pipeline_state_path_for_spec(spec))
