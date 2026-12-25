"""数据集发现与 dataset.json 配置。

数据集是 ``dataset/<id>/`` 下含 ``cosmic_data`` 或 ``raw_data`` 的目录；
远程训练包也可以只靠 ``dataset.json`` 识别。配置了 ``taxonomy`` 时从分类文件派生层级，
否则按目录前缀组织单层类别。
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from ramanv2.core.config import DEFAULT_BAD_BANDS
from ramanv2.common.file_ops import publish_files, read_json, write_json
from ramanv2.data.naming import PIPELINE_DIR_NAME
from ramanv2.common.paths import DATASET_ROOT
from ramanv2.data.dataset_mapping import DatasetMapping, from_folder_prefix, resolve_taxonomy_path
from ramanv2.spectra.cosmic import FolderCosmicOptions
from ramanv2.data.folder_cosmic import (
    build_folder_cosmic_options,
    build_folder_cosmic_payload,
)
from ramanv2.data.hierarchy_spec import HierarchySpec, build_projected_hierarchy


DATASET_CONFIG_FILE_NAME = "dataset.json"
DATASET_RAW_DIR_NAME = "raw_data"
# 数据集根目录下由流水线、训练与推理管理的保留子目录，不作为可选补充目录列出。
DATASET_RESERVED_SUBDIR_NAMES = frozenset(
    {
        DATASET_RAW_DIR_NAME,
        "cosmic_data",
        "shift_data",
        "init",
        "init_test",
        "train",
        "test",
        "fig_init",
        "fig_train",
        "inference_data",
        "analysis_delete",
        PIPELINE_DIR_NAME,
    }
)
@dataclass(frozen=True)
class DatasetSpec:
    """一个可独立维护的数据集及其目录布局。"""

    dataset_id: str
    display_name: str
    base_dir: Path
    directory: Path
    bad_bands: tuple[tuple[float, float], ...]
    hierarchy: HierarchySpec
    is_default: bool = False
    supplement_dir: str | None = None
    taxonomy_path: Path | None = None
    taxonomy_mapping: DatasetMapping | None = None
    cosmic_removal: FolderCosmicOptions = field(default_factory=FolderCosmicOptions)
    default_test_folders: tuple[str, ...] | None = None

    @property
    def is_flat(self) -> bool:
        return self.hierarchy.is_flat

    @cached_property
    def dataset_dir(self) -> Path:
        return self.directory.resolve()

    @property
    def cosmic_dir(self) -> Path:
        return self.dataset_dir / "cosmic_data"

    @property
    def raw_dir(self) -> Path:
        return self.dataset_dir / DATASET_RAW_DIR_NAME

    @property
    def shift_dir(self) -> Path:
        return self.dataset_dir / "shift_data"

    @property
    def init_dir(self) -> Path:
        return self.dataset_dir / "init"

    @property
    def init_test_dir(self) -> Path:
        return self.dataset_dir / "init_test"

    @property
    def fig_dir(self) -> Path:
        return self.dataset_dir / "fig_init"

    @property
    def metadata_dir(self) -> Path:
        return self.dataset_dir / PIPELINE_DIR_NAME

    @property
    def config_path(self) -> Path:
        return self.dataset_dir / DATASET_CONFIG_FILE_NAME

    @property
    def supplement_path(self) -> Path | None:
        return self.resolve_subdir(self.supplement_dir)

    def resolve_subdir(self, relative: str | None) -> Path | None:
        if relative is None or not str(relative).strip():
            return None
        target = (self.dataset_dir / relative).resolve()
        if target != self.dataset_dir and self.dataset_dir not in target.parents:
            raise ValueError(f"数据集路径不能越界：{relative}")
        return target

    def hierarchy_signature(self) -> str:
        return self.hierarchy.signature()

    def load_mapping(self) -> DatasetMapping:
        """复用注册时读取的分类表，单层数据集按现有来源目录读取前缀。"""
        if self.taxonomy_mapping is not None:
            return self.taxonomy_mapping
        roots = (self.cosmic_dir, self.raw_dir, self.init_dir)
        source = next((path for path in roots if path.is_dir()), self.init_dir)
        return from_folder_prefix(source, "class", label_root=self.init_dir)


@dataclass(frozen=True)
class DatasetRegistry:
    """扫描 ``dataset`` 目录得到的数据集集合。"""

    datasets: tuple[DatasetSpec, ...]
    default_dataset_id: str

    @classmethod
    def load(
        cls,
        dataset_root: Path | str | None = None,
    ) -> "DatasetRegistry":
        root = _resolve_dataset_root(dataset_root)
        specs: list[DatasetSpec] = []
        if root.is_dir():
            for directory in sorted(root.iterdir(), key=lambda path: path.name):
                if not directory.is_dir():
                    continue
                # 源目录存在即可先配置，远程训练包可直接用 dataset.json 注册。
                if (
                    (directory / "cosmic_data").is_dir()
                    or (directory / DATASET_RAW_DIR_NAME).is_dir()
                    or (directory / DATASET_CONFIG_FILE_NAME).is_file()
                ):
                    specs.append(_build_spec(directory, root))
        if not specs:
            raise FileNotFoundError(
                f"dataset 下没有包含 cosmic_data、raw_data 或 dataset.json 的数据集：{root}"
            )
        default_id = next(
            (spec.dataset_id for spec in specs if spec.is_default),
            specs[0].dataset_id,
        )
        registry = cls(datasets=tuple(specs), default_dataset_id=default_id)
        registry.validate()
        return registry

    def list_datasets(self) -> list[DatasetSpec]:
        return list(self.datasets)

    def resolve(self, dataset_id: str | None = None) -> DatasetSpec:
        key = self.default_dataset_id if dataset_id is None else str(dataset_id).strip()
        if key == "":
            key = self.default_dataset_id
        for spec in self.datasets:
            if spec.dataset_id == key or spec.directory.name == key:
                return spec
        raise KeyError(f"未知数据集：{key}")

    def validate(self) -> None:
        if not self.datasets:
            raise ValueError("没有可用数据集")
        ids: set[str] = set()
        for spec in self.datasets:
            if spec.dataset_id in ids:
                raise ValueError(f"dataset_id 重复：{spec.dataset_id}")
            ids.add(spec.dataset_id)
        if self.default_dataset_id not in ids:
            raise ValueError(f"默认数据集未注册：{self.default_dataset_id}")


def load_dataset_registry(
    dataset_root: Path | str | None = None,
) -> DatasetRegistry:
    return DatasetRegistry.load(dataset_root)


def load_dataset_config(dataset_dir: Path | str) -> dict[str, Any]:
    """读取 dataset.json；不存在时返回目录名与默认坏区。"""
    directory = Path(dataset_dir).resolve()
    path = directory / DATASET_CONFIG_FILE_NAME
    if not path.is_file():
        return {
            "display_name": directory.name,
            "bad_bands": [list(item) for item in DEFAULT_BAD_BANDS],
        }
    payload = read_json(path)
    if not isinstance(payload, Mapping):
        raise ValueError(f"dataset.json 必须是 JSON 对象：{path}")
    return dict(payload)


def write_dataset_config(
    dataset_dir: Path | str,
    display_name: str,
    bad_bands: tuple[tuple[float, float], ...] | list[list[float]],
    *,
    dataset_id: str | None = None,
    taxonomy: str | None = None,
    taxonomy_mapping: DatasetMapping | None = None,
    level_names: Sequence[str] | None = None,
    cosmic_removal: Mapping[str, Any] | None = None,
    is_default: bool = False,
) -> Path:
    """保存数据集配置；传入分类映射时一并发布，空路径解除分类表关联。"""
    directory = Path(dataset_dir).resolve()
    payload = load_dataset_config(directory)
    payload.update({
        "dataset_id": str(dataset_id).strip() if dataset_id else directory.name,
        "display_name": str(display_name).strip() or directory.name,
        "bad_bands": [[float(start), float(end)] for start, end in bad_bands],
    })
    if is_default:
        payload["default"] = True
    else:
        payload.pop("default", None)
    if taxonomy == "":
        payload.pop("taxonomy", None)
        payload.pop("level_names", None)
    elif taxonomy is not None:
        resolve_taxonomy_path(taxonomy, directory)
        payload["taxonomy"] = taxonomy
    if level_names is not None:
        if len(level_names) == 0:
            payload.pop("level_names", None)
        else:
            normalized = _read_level_names(list(level_names), len(level_names))
            assert normalized is not None
            payload["level_names"] = list(normalized)
    if cosmic_removal is not None:
        options = build_folder_cosmic_options(cosmic_removal)
        if options == FolderCosmicOptions():
            payload.pop("cosmic_removal", None)
        else:
            payload["cosmic_removal"] = build_folder_cosmic_payload(options)
    _validate_bad_bands(payload["bad_bands"])
    path = directory / DATASET_CONFIG_FILE_NAME
    if taxonomy_mapping is None:
        write_json(path, payload)
    else:
        taxonomy_path = resolve_taxonomy_path(payload.get("taxonomy"), directory)
        if taxonomy_path is None or taxonomy_path == path:
            raise ValueError("保存分类表需要独立的 taxonomy JSON 文件路径")
        if len(taxonomy_mapping.levels) > 2:
            raise ValueError("分类表最多支持两层")
        _read_level_names(payload.get("level_names"), len(taxonomy_mapping.levels))
        directory.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=directory) as temporary:
            staging = Path(temporary)
            staged_taxonomy = write_json(staging / "taxonomy.json", taxonomy_mapping.to_payload())
            staged_config = write_json(staging / DATASET_CONFIG_FILE_NAME, payload)
            publish_files({taxonomy_path: staged_taxonomy, path: staged_config})
    return path


def annotate_dataset_build(report: dict[str, Any], spec: DatasetSpec) -> dict[str, Any]:
    """把层级与坏区签名写入构建报告，供 UI 判断是否待重建。"""
    report["hierarchy_signature"] = spec.hierarchy_signature()
    report["hierarchy"] = spec.hierarchy.to_payload()
    report["bad_bands"] = [list(item) for item in spec.bad_bands]
    return report


def resolve_project_root_for_dataset_dir(dataset_dir: Path | str) -> Path:
    """从数据集目录向上定位项目根；兼容旧根与 ``dataset/<id>`` 布局。"""
    dataset_root = Path(dataset_dir).resolve()
    has_data_root = (dataset_root / "cosmic_data").is_dir() or (dataset_root / DATASET_RAW_DIR_NAME).is_dir()
    if has_data_root and dataset_root.parent.name == "dataset":
        return dataset_root.parent.parent
    return dataset_root.parent


def _build_spec(
    directory: Path,
    base_dir: Path,
) -> DatasetSpec:
    config = load_dataset_config(directory)
    dataset_id = str(config.get("dataset_id", "")).strip() or directory.name
    bad_bands = _read_bad_bands(config.get("bad_bands"))
    if any(config.get(key) for key in ("label_source", "taxonomy_labels", "hierarchy")):
        raise ValueError(f"请将旧分类配置迁移为 dataset.json.taxonomy：{directory}")
    taxonomy_path = resolve_taxonomy_path(config.get("taxonomy"), directory)
    mapping = DatasetMapping.from_payload(read_json(taxonomy_path)) if taxonomy_path else None
    if mapping is not None and len(mapping.levels) > 2:
        raise ValueError(f"taxonomy 的 levels 最多支持两层：{taxonomy_path}")
    expected_levels = len(mapping.levels) if mapping is not None else 1
    configured_level_names = _read_level_names(config.get("level_names"), expected_levels)
    if mapping is not None:
        display_names = (
            dict(zip(mapping.levels, configured_level_names))
            if configured_level_names is not None
            else mapping.labels
        )
        hierarchy = build_projected_hierarchy(
            mapping,
            mapping.levels,
            mapping.levels[:-1],
            display_names,
        )
    else:
        hierarchy = (
            HierarchySpec.flat(configured_level_names[0])
            if configured_level_names is not None
            else HierarchySpec.flat()
        )
    cosmic_removal = build_folder_cosmic_options(config.get("cosmic_removal"))
    default_test_folders = config.get("default_test_folders")
    if "default_test_folders" in config and (
        not isinstance(default_test_folders, list)
        or any(not isinstance(source, str) or not source.strip() for source in default_test_folders)
    ):
        raise ValueError(f"dataset.json.default_test_folders 必须是来源文件夹字符串列表：{directory}")
    configured_supplement = config.get("supplement_dir")
    supplement_dir = (
        str(configured_supplement).strip() or None
        if isinstance(configured_supplement, str)
        else None
    )
    return DatasetSpec(
        dataset_id=dataset_id,
        display_name=str(config.get("display_name", "")).strip() or dataset_id,
        base_dir=base_dir.resolve(),
        directory=directory.resolve(),
        bad_bands=bad_bands,
        hierarchy=hierarchy,
        is_default=bool(config.get("default", False)),
        supplement_dir=supplement_dir,
        taxonomy_path=taxonomy_path,
        taxonomy_mapping=mapping,
        cosmic_removal=cosmic_removal,
        default_test_folders=None if default_test_folders is None else tuple(default_test_folders),
    )


def _read_level_names(value: Any, expected_count: int) -> tuple[str, ...] | None:
    """校验 dataset.json 中的自定义层级显示名。"""
    if value is None:
        return None
    if expected_count not in (1, 2):
        raise ValueError("dataset.json.level_names 仅支持 1 或 2 个层级名称")
    if not isinstance(value, list) or len(value) != expected_count:
        raise ValueError(f"dataset.json.level_names 必须包含 {expected_count} 个层级名称")
    names = tuple(str(item).strip() for item in value if isinstance(item, str) and item.strip())
    if len(names) != expected_count:
        raise ValueError("dataset.json.level_names 的每一项都必须是非空字符串")
    return names


def _read_bad_bands(value: Any) -> tuple[tuple[float, float], ...]:
    if value is None:
        return DEFAULT_BAD_BANDS
    if not isinstance(value, list):
        raise ValueError("dataset.json.bad_bands 必须是列表")
    bands = tuple((float(item[0]), float(item[1])) for item in value if isinstance(item, (list, tuple)) and len(item) == 2)
    if not bands:
        return DEFAULT_BAD_BANDS
    _validate_bad_bands([list(item) for item in bands])
    return bands


def _validate_bad_bands(bands: list[list[float]]) -> None:
    for start, end in bands:
        if not start < end:
            raise ValueError(f"坏区起点必须小于终点：{start}-{end}")


def _resolve_dataset_root(dataset_root: Path | str | None) -> Path:
    root = DATASET_ROOT if dataset_root is None else Path(dataset_root)
    return root.resolve()
