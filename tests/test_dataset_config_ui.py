"""数据集配置页的分类层级保存流程。"""

from dataclasses import replace
from unittest.mock import Mock

import pytest
from streamlit.testing.v1 import AppTest

from ramanv2.common import file_ops
from ramanv2.common.file_ops import read_json, write_json
from ramanv2.data.dataset_mapping import DatasetMapping
from ramanv2.data.datasets import load_dataset_registry, write_dataset_config
from ramanv2.ui import app, read_cache


def test_dataset_config_edits_and_switches_taxonomy(tmp_path, monkeypatch):
    dataset_root = tmp_path / "dataset"
    dataset = dataset_root / "PB"
    (dataset / "raw_data").mkdir(parents=True)
    (dataset_root / "Sample" / "cosmic_data").mkdir(parents=True)
    monkeypatch.setattr(app, "DATASET_ROOT", dataset_root)

    ui = AppTest.from_string("from ramanv2.ui.app import main\nmain()").run()
    assert not ui.exception
    assert ui.title[0].value == "数据集配置"
    assert ui.selectbox[0].options == ["PB（PB） · 未配置", "Sample（Sample） · 未配置"]
    assert ui.radio[0].value == 1
    assert not ui.dataframe

    ui.radio[0].set_value(2).run()
    editor_key = ui.dataframe[0].key
    assert list(ui.dataframe[0].value.columns) == ["上层类别", "末层类别"]

    def save():
        next(button for button in ui.button if button.label == "保存数据集配置").click().run()

    row = {"上层类别": "Enterobacter", "末层类别": "ECL"}
    ui.session_state[editor_key] = {
        "edited_rows": {}, "added_rows": [row, {**row, "末层类别": "ecl"}], "deleted_rows": [],
    }
    save()
    assert "末层类别重复" in ui.error[0].value
    assert not (dataset / "taxonomy.json").exists()

    ui.session_state[editor_key] = {"edited_rows": {}, "added_rows": [row], "deleted_rows": []}
    ui.session_state["active_page"] = "数据集配置"
    next(field for field in ui.text_input if field.label.startswith("上层名称")).set_value("属")
    save()
    assert not ui.exception
    assert not ui.error
    assert "taxonomy.json" in ui.success[0].value
    spec = load_dataset_registry(dataset.parent).resolve("PB")
    assert [level.display_name for level in spec.hierarchy.levels] == ["属", "类别"]
    assert spec.taxonomy_mapping.rows == {"ECL": {"parent": "Enterobacter", "class": "ECL"}}
    assert ui.dataframe[0].value.iloc[0]["末层类别"] == "ECL"

    ui.session_state[editor_key] = {
        "edited_rows": {"0": {"末层类别": "ECA"}}, "added_rows": [], "deleted_rows": [],
    }
    save()
    assert read_json(dataset / "taxonomy.json")["rows"] == {"ECA": {"parent": "Enterobacter", "class": "ECA"}}

    ui.radio[0].set_value(1).run()
    save()
    config = read_json(dataset / "dataset.json")
    assert "taxonomy" not in config
    assert load_dataset_registry(dataset.parent).resolve("PB").is_flat
    assert (dataset / "taxonomy.json").is_file()
    ui.radio[0].set_value(2).run()
    assert ui.dataframe[0].value.iloc[0]["末层类别"] == "ECA"


def test_taxonomy_save_restores_both_files_on_failure(tmp_path, monkeypatch):
    dataset = tmp_path / "PB"
    taxonomy = "labels/taxonomy.json"
    mapping = DatasetMapping(("genus", "species"), "species", "genus", {
        "ECL": {"genus": "Enterobacter", "species": "ECL"},
    })
    config_path = write_dataset_config(dataset, "PB", [], taxonomy=taxonomy, taxonomy_mapping=mapping)
    taxonomy_path = dataset / taxonomy
    original_config = config_path.read_bytes()
    original_taxonomy = taxonomy_path.read_bytes()
    publish_file = file_ops.publish_file

    def fail_config_publish(source, target):
        if source.name == target.name == "dataset.json":
            raise OSError("config publish failed")
        return publish_file(source, target)

    monkeypatch.setattr(file_ops, "publish_file", fail_config_publish)
    updated = replace(mapping, rows={"ECL": {"genus": "Enterobacter", "species": "ECA"}})
    with pytest.raises(OSError, match="config publish failed"):
        write_dataset_config(dataset, "Updated", [], taxonomy_mapping=updated)

    assert config_path.read_bytes() == original_config
    assert taxonomy_path.read_bytes() == original_taxonomy


def test_navigation_registry_reuses_files_and_refreshes_nested_taxonomy(tmp_path, monkeypatch):
    dataset = tmp_path / "PB"
    taxonomy = "labels/taxonomy.json"
    mapping = DatasetMapping(("genus", "species"), "species", "genus", {
        "ECL": {"genus": "Enterobacter", "species": "ECL"},
    })
    write_dataset_config(dataset, "PB", [], taxonomy=taxonomy, taxonomy_mapping=mapping)
    load = Mock(wraps=load_dataset_registry)
    monkeypatch.setattr(read_cache, "load_dataset_registry", load)
    for _ in range(2):
        spec = read_cache.load_page_dataset_registry(tmp_path).resolve("PB")
        assert spec.taxonomy_mapping.rows == mapping.rows
    assert load.call_count == 1

    changed = replace(mapping, rows={"ABC": {"genus": "Alternate", "species": "ABC"}})
    write_json(dataset / taxonomy, changed.to_payload())
    spec = read_cache.load_page_dataset_registry(tmp_path).resolve("PB")
    assert spec.taxonomy_mapping.rows == changed.rows
    assert load.call_count == 2
