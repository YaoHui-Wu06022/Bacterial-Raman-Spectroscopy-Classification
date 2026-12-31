from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from ramanv2.data.datasets import load_dataset_registry, write_dataset_config
from ramanv2.common.file_ops import write_json
from ramanv2.data.naming import BEAD_FOLDER_NAME, FOLDER_DELETE_RELATIVE
from ramanv2.pipeline.cleaning import ReviewFolder
from ramanv2.pipeline.folder_ingest import FolderIngestRequest, run_folder_ingest, scan_raw_batches
from ramanv2.ui.page_views import cleaning, cosmic_removal


def test_dataset_id_cannot_shadow_another_id_or_directory(tmp_path):
    write_dataset_config(tmp_path / "First", "First", [], dataset_id="ONE")
    second = tmp_path / "Second"
    config = write_dataset_config(second, "Second", [], dataset_id="TWO")
    original = config.read_bytes()
    for conflict in ("ONE", "First", "first"):
        with pytest.raises(ValueError, match="冲突"):
            write_dataset_config(second, "Changed", [], dataset_id=conflict)
        assert config.read_bytes() == original
    write_dataset_config(second, "Second", [], dataset_id="Second")
    assert load_dataset_registry(tmp_path).resolve("Second").dataset_dir == second
    write_json(config, {"dataset_id": "first"})
    with pytest.raises(ValueError, match="冲突"):
        load_dataset_registry(tmp_path)
    config.write_text("{", encoding="utf-8")
    with pytest.raises(ValueError, match="Second"):
        load_dataset_registry(tmp_path)


def test_archived_raw_folder_is_not_reimported(tmp_path):
    write_dataset_config(tmp_path / "Sample", "Sample", [])
    spec = load_dataset_registry(tmp_path).resolve()
    source = spec.raw_dir / "20240101/A1"
    archive = spec.cosmic_dir / FOLDER_DELETE_RELATIVE / "20240101/A1"
    for directory in (source, archive):
        directory.mkdir(parents=True)
        (directory / "sample.arc_data").write_text("400 1\n401 2\n", encoding="utf-8")
    scan = scan_raw_batches(spec.raw_dir, spec.cosmic_dir)
    assert not any(batch.pending for batch in scan.batches)
    with pytest.raises(ValueError, match="整夹"):
        run_folder_ingest(FolderIngestRequest(spec, source, "20240101", "A1", apply=True))
    assert not (spec.cosmic_dir / "20240101/A1").exists()
    assert (archive / "sample.arc_data").is_file()


def test_raw_scan_reused_until_manual_rescan(tmp_path, monkeypatch):
    def render(context):
        from ramanv2.ui.page_views.cosmic_removal import render_cosmic_removal_page
        render_cosmic_removal_page(context)

    context = SimpleNamespace(
        dataset_spec=SimpleNamespace(directory=tmp_path),
        raw_root=tmp_path / "raw_data", data_root=tmp_path / "cosmic_data",
    )
    scan = MagicMock(wraps=scan_raw_batches)
    monkeypatch.setattr(cosmic_removal, "scan_raw_batches", scan)
    app = AppTest.from_function(render, args=(context,), default_timeout=20).run()
    app.run()
    assert not app.exception and scan.call_count == 1
    app.button(key="cosmic_rescan").click().run()
    assert not app.exception and scan.call_count == 2


def test_bead_requires_confirmation_and_disallows_folder_removal(monkeypatch):
    ui = MagicMock(session_state={})
    ui.button.side_effect = lambda *args, **kwargs: kwargs.get("key") == "remove_marked"
    monkeypatch.setattr(cleaning, "st", ui)
    confirm = MagicMock()
    monkeypatch.setattr(cleaning, "_confirm_bead_removal", confirm)
    commit = MagicMock()
    monkeypatch.setattr(cleaning, "commit_paths", commit)
    context = SimpleNamespace(state_file=Path("unused"))
    key = f"20240101/{BEAD_FOLDER_NAME}"
    paths = {f"{key}/one.arc_data"}
    folder = ReviewFolder(key, "20240101", BEAD_FOLDER_NAME, tuple(paths))
    cleaning._render_removal_actions(context, folder, paths, {})
    confirm.assert_called_once_with(context, paths)
    commit.assert_not_called()
    assert not any(
        call.kwargs.get("key") == "remove_current_folder" and not call.kwargs.get("disabled")
        for call in ui.button.call_args_list
    )


def test_analysis_selection_survives_filters_and_reset(monkeypatch):
    state = {}
    monkeypatch.setattr(cleaning.st, "session_state", state)
    frame = pd.DataFrame({
        "sample_id": ["a", "b", "c"], "auto_candidate": [True, True, False],
        "reason": ["peak", "peak", ""], "distance_to_centroid": [3., 2., 1.],
        "folder_key": "folder", "file_name": ["a", "b", "c"],
        "peak_wn": 1., "peak_delta": 1., "robust_z": 1.,
    })
    changes = iter([{"a": False}, {"c": True}, {}, {}])

    def edit(data, **kwargs):
        edited = data.copy()
        for sample, checked in next(changes).items():
            edited.loc[sample, "剔除"] = checked
        return edited

    monkeypatch.setattr(cleaning.st, "data_editor", edit)
    for show_all, expected in ((False, {"b"}), (True, {"b", "c"}), (False, {"b", "c"})):
        visible, selected = cleaning._render_analysis_editor(frame, "report", show_all)
        assert set(selected) == expected and expected <= set(visible)
    cleaning._clear_analysis_editor_state()
    assert set(cleaning._render_analysis_editor(frame, "report", False)[1]) == {"a", "b"}
