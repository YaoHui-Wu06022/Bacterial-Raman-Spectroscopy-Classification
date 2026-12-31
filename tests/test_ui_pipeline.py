from types import SimpleNamespace

import pytest
from streamlit.testing.v1 import AppTest

from ramanv2.common.file_ops import write_json
from ramanv2.data.datasets import DatasetSpec
from ramanv2.data.hierarchy_spec import HierarchySpec
from ramanv2.data.naming import BEAD_FOLDER_NAME
from ramanv2.pipeline import dataset_sync, init_builder, lineage
from ramanv2.pipeline.state import PipelineState, write_pipeline_state


def test_regeneration_requires_review_and_fresh_shift(tmp_path):
    from ramanv2.ui.page_views.affine_calibration import _collect_folder_changes

    spec = DatasetSpec("DEMO", "Demo", tmp_path, tmp_path / "样例", (), HierarchySpec.flat())
    dates = {"20250101", "20250102"}
    date, source = "20250102", "20250102/A01"
    state = PipelineState(affine_completed_dates=dates.copy())
    path = lineage.lineage_path(spec.cosmic_dir)
    for day in dates:
        for root in (spec.cosmic_dir, spec.shift_dir):
            folder = root / day / "A01"
            folder.mkdir(parents=True)
            (folder / "cell1.arc_data").write_text("400 1\n401 2\n", encoding="utf-8")
        write_json(spec.shift_dir / day / "shift/affine.json", {"status": "manual_approved", "scale": 1, "offset": 0})
        lineage.record_affine_approval(spec.cosmic_dir, day, 1, 1, 0, shift_dir=spec.shift_dir / day)
        lineage.mark_folders_reviewed(spec.cosmic_dir, [f"{day}/A01"])
    init_builder.run_full_init(spec, state, path, None, selected_test_folders=[source])
    new_file = spec.cosmic_dir / source / "cell1.arc_data"
    new_file.write_text("400 5\n401 6\n", encoding="utf-8")
    payload = lineage.load_folder_lineage(spec.cosmic_dir)
    lineage.record_cosmic_regeneration(payload, source, bead=False)
    lineage.write_folder_lineage(spec.cosmic_dir, payload)
    roots = spec.cosmic_dir, spec.shift_dir, spec.init_dir
    for reviewed in (False, True):
        if reviewed:
            lineage.mark_folders_reviewed(spec.cosmic_dir, [source])
            # 仅回填旧的日期参数，不能代替真正重建普通谱。
            lineage.record_affine_approval(spec.cosmic_dir, date, 1, 1, 0)
            assert _collect_folder_changes(str(spec.cosmic_dir), 1)[0]["is_shift_pending"]
        candidates = dataset_sync.collect_date_update_candidates(*roots, state.dataset_builds["full_init"])
        assert candidates[-1]["status"] == "shift_missing"
        with pytest.raises(ValueError, match="shift"):
            dataset_sync.run_date_dataset_update(*roots, None, state, path, [date], hierarchy=spec.hierarchy)
        with pytest.raises(ValueError, match="shift"):
            init_builder.run_full_init(spec, state, path, None, selected_test_folders=[source])
    state.affine_completed_dates.remove(date)
    with pytest.raises(ValueError, match=date):
        init_builder.run_full_init(spec, state, path, None, selected_test_folders=[])
    assert next(spec.init_test_dir.rglob("cell1.arc_data")).read_bytes() != new_file.read_bytes()
    (spec.shift_dir / source / new_file.name).write_bytes(new_file.read_bytes())
    lineage.record_affine_approval(spec.cosmic_dir, date, 2, 1, 0, shift_dir=spec.shift_dir / date)
    assert not _collect_folder_changes(str(spec.cosmic_dir), 2)[0]["is_shift_pending"]
    dataset_sync.run_date_dataset_update(*roots, None, state, path, [date], hierarchy=spec.hierarchy)
    assert next(spec.init_test_dir.rglob("cell1.arc_data")).read_bytes() == new_file.read_bytes()
    lineage.remove_source_folder(spec.cosmic_dir, source)
    assert dataset_sync.collect_date_update_candidates(*roots, state.dataset_builds["full_init"])[-1]["status"] == "changed"
    dataset_sync.run_date_dataset_update(*roots, None, state, path, [date], hierarchy=spec.hierarchy)
    assert not list(spec.init_test_dir.rglob("cell1.arc_data"))
    assert state.dataset_builds["full_init"]["test_exports"] == []


def test_test_selection_survives_navigation_and_explicit_clear():
    def render():
        from types import SimpleNamespace
        import streamlit as st
        from ramanv2.ui.page_views.dataset_acquisition import _render_test_selection

        if st.checkbox("显示", True):
            spec = SimpleNamespace(default_test_folders=("20250101/A01",))
            context = SimpleNamespace(state_file="demo", dataset_spec=spec)
            _render_test_selection(context, ["20250101/A01", "20250101/A02"], "selection", "独测")

    app = AppTest.from_function(render, default_timeout=20).run()
    for selected in (["20250101/A01"], ["20250101/A02"], []):
        app.multiselect[0].set_value(selected).run()
        app.checkbox[0].uncheck().run()
        app.checkbox[0].check().run()
        assert not app.exception and app.multiselect[0].value == selected
    app.button(key="selection_reset_defaults").click().run()
    assert app.multiselect[0].value == ["20250101/A01"]


def test_test_selection_keeps_hidden_dates_and_isolates_datasets():
    def render():
        from types import SimpleNamespace
        import streamlit as st
        from ramanv2.ui.page_views.dataset_acquisition import _render_test_selection

        dataset = st.selectbox("数据集", ["demo", "other"])
        candidates = ["20250102/A01"]
        if st.checkbox("首日", True):
            candidates.extend(["20250101/A01", "20250101/A02"])
        spec = SimpleNamespace(default_test_folders=("20250101/A01",))
        context = SimpleNamespace(state_file=dataset, dataset_spec=spec)
        _render_test_selection(context, candidates, "selection", "独测")

    app = AppTest.from_function(render, default_timeout=20).run()
    app.multiselect[0].set_value(["20250101/A02"]).run()
    app.checkbox[0].uncheck().run()
    assert app.multiselect[0].value == []
    app.checkbox[0].check().run()
    assert app.multiselect[0].value == ["20250101/A02"]
    app.selectbox[0].set_value("other").run()
    assert not app.exception and app.multiselect[0].value == ["20250101/A01"]


def test_mixed_bead_dates_offer_identity_without_prior_edits(tmp_path, monkeypatch):
    from ramanv2.ui.page_views import affine_calibration

    def render(context):
        from ramanv2.ui.page_views.affine_calibration import render_affine_calibration_page
        render_affine_calibration_page(context)

    context = SimpleNamespace(data_root=tmp_path / "cosmic_data", shift_root=tmp_path / "shift_data")
    context.state_file = lineage.lineage_path(context.data_root)
    catalog = {"20250101": {"A01", BEAD_FOLDER_NAME}, "20250102": {"A01"}, "20250103": {"A01"}}
    state = PipelineState()
    for date, folders in catalog.items():
        for folder in folders:
            path = context.data_root / date / folder
            path.mkdir(parents=True)
            (path / "cell1.arc_data").write_text("400 1\n401 2\n", encoding="utf-8")
        if date == "20250102":
            state.cleaning.completed_date_names.add(date)
            state.cleaning.completed_folder_keys.add(f"{date}/A01")
    monkeypatch.setattr(affine_calibration, "load_checked_page_state", lambda ctx: (state, catalog))
    write_pipeline_state(context.state_file, state)
    app = AppTest.from_function(render, args=(context,), default_timeout=20).run()
    assert not app.exception and "1 个" in app.button(key="affine_identity_rebuild_confirm").label
    assert not context.shift_root.exists()
    app.button(key="affine_identity_rebuild_confirm").click().run()
    assert not app.exception and [path.name for path in context.shift_root.iterdir()] == ["20250102"]
    # 同库中有小球且已有旧参数的日期，普通谱未审核时也不能手动重建。
    write_json(context.shift_root / "20250101/shift/affine.json", {"status": "manual_approved", "scale": 1, "offset": 0})
    expander = affine_calibration.st.expander
    monkeypatch.setattr(affine_calibration.st, "expander", lambda *args, **kwargs: expander(*args, expanded=True, **kwargs))
    app = AppTest.from_function(render, args=(context,), default_timeout=20).run()
    assert not app.exception and app.selectbox(key="affine_rebuild_date").options == ["20250102"]
