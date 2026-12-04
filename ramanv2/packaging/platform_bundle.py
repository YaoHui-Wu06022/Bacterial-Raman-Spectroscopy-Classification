"""为远程训练平台导出光谱数据 npz 与源码 ZIP 平台包。"""

from __future__ import annotations

import os
import shutil
from contextlib import nullcontext
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path
from typing import BinaryIO
from zipfile import ZIP_DEFLATED, BadZipFile, ZipFile
from zlib import error as ZlibError

import numpy as np

from ramanv2.data.arc_data import (
    is_arc_data_name,
    is_hidden_dir_name,
    read_arc_data,
    write_arc_data,
)
from ramanv2.common.file_ops import (
    create_temporary_path,
    publish_directories,
    publish_files,
)
from ramanv2.common.paths import PROJECT_ROOT
from ramanv2.data.dataset_mapping import MAPPING_FILE_NAME, resolve_taxonomy_path
from ramanv2.data.profiles import DatasetProfile, DatasetSelection, resolve_selection
from ramanv2.packaging.archive import build_package_archive


STAGE_INIT = "init"
STAGE_INIT_TEST = "init_test"
DATA_ARCHIVE_NAME = "data.npz"
ARCHIVE_VERSION = 1
DATA_ARCHIVE_COMPRESS_LEVEL = 1


def build_platform_bundle(
    profile_id: str,
    output_dir: Path | str,
    project_root: Path | str = PROJECT_ROOT,
) -> dict[str, object]:
    """原子生成只含光谱数据的 data.npz 和源码 ramanv2.zip。"""
    selection = resolve_selection(profile_id=profile_id, project_root=project_root)
    stage_dirs = _resolve_stage_dirs(selection)
    config_files = _resolve_config_files(selection)

    target_dir = Path(output_dir).resolve()
    target_dir.mkdir(parents=True, exist_ok=True)
    stage_source_keys = {
        name: sha256(os.fsencode(os.path.normcase(str(source_dir.resolve())))).hexdigest()
        for name, (_archive_root, source_dir) in stage_dirs.items()
    }
    previous_archive = _find_previous_data_archive(
        target_dir,
        stage_dirs[STAGE_INIT][0].as_posix(),
        stage_source_keys[STAGE_INIT],
    )
    temporary_dir = create_temporary_path(target_dir)
    temporary_dir.mkdir(parents=True, exist_ok=False)
    try:
        sample_counts = _build_data_archive(
            stage_dirs,
            config_files,
            temporary_dir / DATA_ARCHIVE_NAME,
            stage_source_keys=stage_source_keys,
            previous_archive=previous_archive,
        )
        package_path = temporary_dir / "ramanv2.zip"
        build_package_archive(Path(project_root).resolve() / "ramanv2", package_path)
        final_paths = {
            target_dir / DATA_ARCHIVE_NAME: temporary_dir / DATA_ARCHIVE_NAME,
            target_dir / "ramanv2.zip": package_path,
        }
        publish_files(final_paths)
    except Exception:
        shutil.rmtree(temporary_dir, ignore_errors=True)
        raise
    shutil.rmtree(temporary_dir, ignore_errors=True)
    data_path = target_dir / DATA_ARCHIVE_NAME
    package_path = target_dir / "ramanv2.zip"
    return {
        "profile_id": selection.profile.profile_id,
        "dataset_name": selection.profile.dataset_name,
        "source_init": str(stage_dirs[STAGE_INIT][1].resolve()),
        "source_dirs": {
            name: str(source_dir.resolve())
            for name, (_archive_root, source_dir) in stage_dirs.items()
        },
        "config_files": {
            archive_path.as_posix(): str(source_path.resolve())
            for archive_path, source_path in config_files
        },
        "sample_count": sum(sample_counts.values()),
        "sample_counts": sample_counts,
        "data_archive": {
            "output_path": str(data_path),
            "file_size": data_path.stat().st_size,
        },
        "package_archive": {
            "output_path": str(package_path),
            "file_size": package_path.stat().st_size,
        },
    }


def restore_data_archive(
    archive_path: Path | str,
    project_root: Path | str = PROJECT_ROOT,
) -> dict[str, object]:
    """把 data.npz 恢复为 dataset 下的 init/init_test 文本光谱与配置文件。"""
    source_path = Path(archive_path).resolve()
    root_dir = Path(project_root).resolve()
    try:
        with np.load(source_path, allow_pickle=False) as archive:
            version = int(archive["version"])
            if version != ARCHIVE_VERSION:
                raise ValueError(f"数据包版本不兼容：{version}")
            stage_names = [str(item) for item in archive["stage_names"]]
            stage_roots = [str(item) for item in archive["stage_roots"]]
            sample_stages = np.asarray(archive["sample_stages"], dtype=np.int64)
            offsets = np.asarray(archive["offsets"], dtype=np.int64)
            paths = [str(item) for item in archive["paths"]]
            wavenumbers = np.asarray(archive["wavenumbers"], dtype=np.float32)
            intensities = np.asarray(archive["intensities"], dtype=np.float32)
            config_paths = [str(item) for item in archive["config_paths"]]
            config_contents = [str(item) for item in archive["config_contents"]]
    except (KeyError, ValueError, OSError, BadZipFile) as error:
        raise ValueError(f"数据包无效：{source_path}") from error
    if not stage_roots or len(stage_roots) != len(stage_names):
        raise ValueError(f"数据包缺少阶段信息：{source_path}")
    if offsets.shape != (len(paths) + 1,) or sample_stages.shape != (len(paths),):
        raise ValueError(f"数据包索引长度不一致：{source_path}")
    if int(offsets[0]) != 0 or int(offsets[-1]) != intensities.size or np.any(offsets[1:] <= offsets[:-1]):
        raise ValueError(f"数据包偏移量无效：{source_path}")
    if intensities.ndim != 1 or wavenumbers.shape != intensities.shape:
        raise ValueError(f"数据包波数与强度长度不一致：{source_path}")

    if len(config_paths) != len(config_contents):
        raise ValueError(f"数据包配置索引长度不一致：{source_path}")

    temporary_dirs: dict[int, tuple[Path, Path]] = {}
    temporary_configs: dict[Path, Path] = {}
    try:
        for stage_index, stage_root in enumerate(stage_roots):
            target_dir = _resolve_archive_path(root_dir, stage_root)
            temporary_dir = create_temporary_path(target_dir)
            temporary_dir.mkdir(parents=True, exist_ok=False)
            temporary_dirs[stage_index] = (temporary_dir, target_dir)
        for sample_index, sample_path in enumerate(paths):
            stage_index = int(sample_stages[sample_index])
            if stage_index not in temporary_dirs:
                raise ValueError(f"数据包阶段索引无效：{stage_index}")
            start = int(offsets[sample_index])
            end = int(offsets[sample_index + 1])
            target_path = _resolve_archive_path(temporary_dirs[stage_index][0], sample_path)
            write_arc_data(
                target_path,
                wavenumbers[start:end],
                intensities[start:end],
                fmt="%.8f",
            )
        for config_path, content in zip(config_paths, config_contents):
            target = _resolve_archive_path(root_dir, config_path)
            if target in temporary_configs:
                raise ValueError(f"数据包配置路径重复：{config_path}")
            temporary_configs[target] = create_temporary_path(target)
            temporary_configs[target].write_text(content, encoding="utf-8", newline="")
        with publish_directories({target: temporary for temporary, target in temporary_dirs.values()}):
            publish_files(temporary_configs)
    finally:
        for temporary in temporary_configs.values():
            temporary.unlink(missing_ok=True)
        for temporary_dir, _target_dir in temporary_dirs.values():
            if temporary_dir.exists():
                shutil.rmtree(temporary_dir, ignore_errors=True)

    sample_counts = {
        stage_name: int(np.count_nonzero(sample_stages == stage_index))
        for stage_index, stage_name in enumerate(stage_names)
    }
    return {
        "sample_count": len(paths),
        "sample_counts": sample_counts,
        "stage_roots": stage_roots,
        "config_paths": config_paths,
    }


def _archive_root(profile: DatasetProfile) -> Path:
    """返回数据集在归档中的根目录。"""
    return Path("dataset") / profile.dataset_dir_name


def _resolve_stage_dirs(
    selection: DatasetSelection,
) -> dict[str, tuple[Path, Path]]:
    """返回打包阶段及其 (归档根, 源目录)。

    ``init`` 必需；profile 测试集存在时一并打包，缺失时跳过。
    """
    profile = selection.profile
    dataset_dir = selection.dataset_dir
    archive_root = _archive_root(profile)
    init_dir = dataset_dir / profile.root_init
    if not init_dir.is_dir():
        raise FileNotFoundError(f"缺少 profile init 目录：{init_dir}")
    stages: dict[str, tuple[Path, Path]] = {
        STAGE_INIT: (archive_root / profile.root_init, init_dir),
    }
    profile_test_dir = dataset_dir / profile.root_init_test
    if profile_test_dir.is_dir():
        stages[STAGE_INIT_TEST] = (
            archive_root / profile.root_init_test,
            profile_test_dir,
        )
    return stages


def _resolve_config_files(
    selection: DatasetSelection,
) -> list[tuple[Path, Path]]:
    """返回数据集根下的配置文件及其归档目标路径。"""
    dataset_archive_root = Path("dataset") / selection.spec.directory.name
    candidates = [
        (dataset_archive_root / "dataset.json", selection.spec.config_path),
        (dataset_archive_root / "hierarchy.json", selection.spec.hierarchy_path),
    ]
    config_files = [(archive_path, source) for archive_path, source in candidates if source.is_file()]
    taxonomy = resolve_taxonomy_path(selection.spec.label_source, selection.spec.dataset_dir)
    if taxonomy is not None:
        config_files.append((dataset_archive_root / taxonomy.relative_to(selection.spec.dataset_dir), taxonomy))
    elif str(selection.spec.label_source.get("kind", "")).strip().lower() == "folder_prefix":
        mapping_source = selection.spec.metadata_dir / MAPPING_FILE_NAME
        if mapping_source.is_file():
            config_files.append(
                (dataset_archive_root / selection.spec.metadata_dir.name / MAPPING_FILE_NAME, mapping_source)
            )
    return config_files


def _scan_stage_files(source_dir: Path) -> list[tuple[Path, str, int, int]]:
    """单次扫描阶段目录下的光谱文件及其相对路径、大小和修改时间。"""
    collected: list[tuple[Path, str, int, int]] = []
    if not source_dir.is_dir():
        return collected
    for current, directory_names, _file_names in os.walk(os.fspath(source_dir)):
        directory_names[:] = sorted(
            name for name in directory_names if not is_hidden_dir_name(name)
        )
        current_path = Path(current)
        with os.scandir(current) as entries:
            for entry in entries:
                if not entry.is_file() or not is_arc_data_name(entry.name):
                    continue
                stat = entry.stat()
                full_path = current_path / entry.name
                collected.append(
                    (
                        full_path,
                        full_path.relative_to(source_dir).as_posix(),
                        stat.st_size,
                        stat.st_mtime_ns,
                    )
                )
    collected.sort(key=lambda item: item[0])
    return collected


def _find_previous_data_archive(
    target_dir: Path,
    expected_init_root: str,
    expected_init_source_key: str,
) -> Path | None:
    """查找同数据集最近一次生成的 data.npz，用于增量复用未变更光谱。"""
    candidates: list[Path] = []
    current_archive = target_dir / DATA_ARCHIVE_NAME
    if current_archive.is_file():
        candidates.append(current_archive)
    parent = target_dir.parent
    if parent.is_dir():
        siblings: list[tuple[int, Path]] = []
        for entry in parent.iterdir():
            if entry == target_dir or not entry.is_dir() or entry.name.startswith("."):
                continue
            archive_path = entry / DATA_ARCHIVE_NAME
            if archive_path.is_file():
                try:
                    siblings.append((archive_path.stat().st_mtime_ns, archive_path))
                except OSError:
                    continue
        siblings.sort(key=lambda item: item[0], reverse=True)
        candidates.extend(path for _mtime, path in siblings)

    for candidate in candidates:
        try:
            with np.load(candidate, allow_pickle=False) as archive:
                if int(archive["version"]) != ARCHIVE_VERSION:
                    continue
                if not {"file_sizes", "file_mtimes_ns", "stage_source_keys"}.issubset(archive.files):
                    continue
                stage_map = dict(
                    zip(
                        (str(item) for item in archive["stage_names"]),
                        zip(map(str, archive["stage_roots"]), map(str, archive["stage_source_keys"])),
                    )
                )
                if stage_map.get(STAGE_INIT) == (expected_init_root, expected_init_source_key):
                    return candidate
        except (KeyError, TypeError, ValueError, OSError, EOFError, BadZipFile, ZlibError):
            continue
    return None


def _load_reusable_archive(
    source: BinaryIO,
    *,
    stage_names: list[str],
    stage_roots: list[str],
    stage_source_keys: list[str],
    sample_stages: np.ndarray,
    sample_paths: list[str],
    file_sizes: np.ndarray,
    file_mtimes_ns: np.ndarray,
    config_paths: list[str],
    config_contents: list[str],
) -> tuple[str, dict[tuple[str, str], tuple[int, int, int, int]], np.ndarray | None, np.ndarray | None]:
    """读取并校验旧数据载荷，返回整包复用资格或逐谱索引。"""
    try:
        with np.load(source, allow_pickle=False) as archive:
            if int(archive["version"]) != ARCHIVE_VERSION:
                return "none", {}, None, None
            prev_stages = [str(item) for item in archive["stage_names"]]
            prev_roots = [str(item) for item in archive["stage_roots"]]
            prev_source_keys = [str(item) for item in archive["stage_source_keys"]]
            prev_sample_stages = np.asarray(archive["sample_stages"], dtype=np.int64)
            prev_offsets = np.asarray(archive["offsets"], dtype=np.int64)
            prev_paths = [str(item) for item in archive["paths"]]
            prev_sizes = np.asarray(archive["file_sizes"], dtype=np.int64)
            prev_mtimes = np.asarray(archive["file_mtimes_ns"], dtype=np.int64)
            prev_config_paths = [str(item) for item in archive["config_paths"]]
            prev_config_contents = [str(item) for item in archive["config_contents"]]
            prev_wavenumbers = np.asarray(archive["wavenumbers"], dtype=np.float32)
            prev_intensities = np.asarray(archive["intensities"], dtype=np.float32)
            sample_count = len(prev_paths)
            if (
                len(prev_stages) != len(prev_roots) or len(prev_stages) != len(prev_source_keys)
                or len(set(prev_stages)) != len(prev_stages)
                or prev_sample_stages.shape != (sample_count,)
                or np.any((prev_sample_stages < 0) | (prev_sample_stages >= len(prev_stages)))
                or prev_offsets.shape != (sample_count + 1,)
                or prev_sizes.shape != (sample_count,)
                or prev_mtimes.shape != (sample_count,)
                or int(prev_offsets[0]) != 0
                or int(prev_offsets[-1]) != prev_intensities.size
                or np.any(prev_offsets[1:] <= prev_offsets[:-1])
                or np.any(np.diff(prev_offsets) < 2)
                or prev_wavenumbers.ndim != 1
                or prev_intensities.shape != prev_wavenumbers.shape
                or len(set(zip(prev_sample_stages, prev_paths))) != sample_count
            ):
                return "none", {}, None, None
            if (
                prev_stages == stage_names
                and prev_roots == stage_roots
                and prev_source_keys == stage_source_keys
                and prev_paths == sample_paths
                and prev_config_paths == config_paths
                and prev_config_contents == config_contents
                and np.array_equal(prev_sample_stages, sample_stages)
                and np.array_equal(prev_sizes, file_sizes)
                and np.array_equal(prev_mtimes, file_mtimes_ns)
            ):
                return "exact", {}, None, None
    except (KeyError, TypeError, ValueError, OSError, EOFError, BadZipFile, ZlibError):
        return "none", {}, None, None

    stage_sources = dict(zip(stage_names, zip(stage_roots, stage_source_keys)))
    reusable_index: dict[tuple[str, str], tuple[int, int, int, int]] = {}
    for index, rel_path in enumerate(prev_paths):
        stage_idx = int(prev_sample_stages[index])
        stage_name = prev_stages[stage_idx]
        if stage_sources.get(stage_name) == (prev_roots[stage_idx], prev_source_keys[stage_idx]):
            reusable_index[(stage_name, rel_path)] = (
                int(prev_sizes[index]),
                int(prev_mtimes[index]),
                int(prev_offsets[index]),
                int(prev_offsets[index + 1]),
            )
    return "partial", reusable_index, prev_wavenumbers, prev_intensities


def _write_npz_archive(output_path: Path, arrays: dict[str, np.ndarray]) -> None:
    """以低压缩级 ZIP_DEFLATED 写出标准 .npz，保持与 np.load 完全兼容。"""
    with ZipFile(
        output_path,
        "w",
        compression=ZIP_DEFLATED,
        compresslevel=DATA_ARCHIVE_COMPRESS_LEVEL,
    ) as archive:
        for key, array in arrays.items():
            with archive.open(f"{key}.npy", "w", force_zip64=True) as stream:
                np.lib.format.write_array(stream, np.asanyarray(array), allow_pickle=False)


def _build_data_archive(
    stage_dirs: dict[str, tuple[Path, Path]],
    config_files: list[tuple[Path, Path]],
    output_path: Path | str,
    *,
    stage_source_keys: dict[str, str],
    previous_archive: Path | None = None,
) -> dict[str, int]:
    """把各阶段光谱写入单个 data.npz，并尽量增量复用上次未变更的光谱。"""
    stage_names: list[str] = []
    stage_roots: list[str] = []
    sample_stages: list[int] = []
    sample_paths: list[str] = []
    file_sizes: list[int] = []
    file_mtimes_ns: list[int] = []
    scanned_items: list[tuple[str, Path, str, int, int]] = []
    sample_counts: dict[str, int] = {}
    for stage_name, (stage_root, source_dir) in stage_dirs.items():
        files = _scan_stage_files(source_dir)
        if not files:
            if stage_name == STAGE_INIT:
                raise RuntimeError(f"init 目录中没有 .arc_data 光谱：{source_dir}")
            continue
        stage_index = len(stage_names)
        stage_names.append(stage_name)
        stage_roots.append(stage_root.as_posix())
        for source_path, rel_path, size, mtime_ns in files:
            scanned_items.append((stage_name, source_path, rel_path, size, mtime_ns))
            sample_stages.append(stage_index)
            sample_paths.append(rel_path)
            file_sizes.append(size)
            file_mtimes_ns.append(mtime_ns)
        sample_counts[stage_name] = len(files)
    if not sample_paths:
        raise RuntimeError("数据包没有可打包的光谱")

    config_paths: list[str] = []
    config_contents: list[str] = []
    for archive_path, source_path in config_files:
        config_paths.append(archive_path.as_posix())
        config_contents.append(source_path.read_text(encoding="utf-8"))

    sample_stages_array = np.asarray(sample_stages, dtype=np.int16)
    file_sizes_array = np.asarray(file_sizes, dtype=np.int64)
    file_mtimes_array = np.asarray(file_mtimes_ns, dtype=np.int64)
    target_path = Path(output_path)

    source_keys = [stage_source_keys[name] for name in stage_names]
    reusable_index, prev_wavenumbers, prev_intensities = {}, None, None
    try:
        source = previous_archive.open("rb") if previous_archive is not None else nullcontext()
    except OSError:
        source = nullcontext()
    with source as previous_file:
        if previous_file is not None:
            reuse_mode, reusable_index, prev_wavenumbers, prev_intensities = _load_reusable_archive(
                previous_file,
                stage_names=stage_names,
                stage_roots=stage_roots,
                stage_source_keys=source_keys,
                sample_stages=sample_stages_array,
                sample_paths=sample_paths,
                file_sizes=file_sizes_array,
                file_mtimes_ns=file_mtimes_array,
                config_paths=config_paths,
                config_contents=config_contents,
            )
            if reuse_mode == "exact":
                # 拷贝刚校验过的同一个文件句柄，避免校验后路径被其他发布操作替换。
                previous_file.seek(0)
                with target_path.open("wb") as output:
                    shutil.copyfileobj(previous_file, output)
                return sample_counts

    offsets: list[int] = [0]
    wavenumber_parts: list[np.ndarray] = []
    intensity_parts: list[np.ndarray] = []
    for stage_name, source_path, rel_path, size, mtime_ns in scanned_items:
        cached = reusable_index.get((stage_name, rel_path))
        if cached is not None and cached[0] == size and cached[1] == mtime_ns:
            start, end = cached[2], cached[3]
            wavenumber_part = prev_wavenumbers[start:end]
            intensity_part = prev_intensities[start:end]
        else:
            wavenumbers, intensities = read_arc_data(source_path)
            if wavenumbers.size < 2 or intensities.size != wavenumbers.size:
                raise ValueError(f"无效光谱文件：{source_path}")
            wavenumber_part = np.asarray(wavenumbers, dtype=np.float32)
            intensity_part = np.asarray(intensities, dtype=np.float32)
        wavenumber_parts.append(wavenumber_part)
        intensity_parts.append(intensity_part)
        offsets.append(offsets[-1] + wavenumber_part.size)

    _write_npz_archive(
        target_path,
        {
            "version": np.asarray(ARCHIVE_VERSION),
            "created_at": np.asarray(datetime.now(timezone.utc).isoformat()),
            "stage_names": np.asarray(stage_names, dtype=np.str_),
            "stage_roots": np.asarray(stage_roots, dtype=np.str_),
            "stage_source_keys": np.asarray(source_keys, dtype=np.str_),
            "sample_stages": sample_stages_array,
            "offsets": np.asarray(offsets, dtype=np.int64),
            "paths": np.asarray(sample_paths, dtype=np.str_),
            "file_sizes": file_sizes_array,
            "file_mtimes_ns": file_mtimes_array,
            "wavenumbers": np.concatenate(wavenumber_parts),
            "intensities": np.concatenate(intensity_parts),
            "config_paths": np.asarray(config_paths, dtype=np.str_),
            "config_contents": np.asarray(config_contents, dtype=np.str_),
        },
    )
    return sample_counts


def _resolve_archive_path(root_dir: Path, relative_text: str) -> Path:
    """解析数据包内的相对路径，拒绝越出项目根目录的目标。"""
    if not str(relative_text).strip():
        raise ValueError("数据包包含空路径")
    relative = Path(relative_text)
    target = (root_dir / relative).resolve()
    if relative.anchor or root_dir not in target.parents:
        raise ValueError(f"数据包路径越界：{relative_text}")
    return target


__all__ = [
    "DATA_ARCHIVE_NAME",
    "build_platform_bundle",
    "restore_data_archive",
]
