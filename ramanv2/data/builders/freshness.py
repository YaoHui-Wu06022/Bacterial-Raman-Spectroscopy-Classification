"""训练集和独测集各自随母本发布指纹，读取前检查来源是否变化。"""

from pathlib import Path

from ramanv2.common.file_ops import fingerprint_paths, read_json, write_json
from ramanv2.data.arc_data import iter_arc_data_paths, iter_arc_dirs
from ramanv2.data.naming import CANONICAL_FOLDER_PATTERN, parse_training_source


_SOURCE_FILE = ".source.json"


def validate_source_split(first: set[str], second: set[str]) -> None:
    """仅按标准来源夹判重，类别目录同名是正常的。"""
    sources = {name.upper() for name in first if CANONICAL_FOLDER_PATTERN.fullmatch(name)}
    overlap = sources.intersection(name.upper() for name in second)
    if overlap:
        raise ValueError(f"训练和独测包含相同来源，请检查 init 与 init_test。重复来源 {', '.join(sorted(overlap))}")


def source_fingerprint(source_dir: Path) -> str:
    return fingerprint_paths(iter_arc_data_paths(source_dir, recursive=True), source_dir)


def record_build_source(staging_dir: Path, source_dir: Path, fingerprint: str) -> None:
    """发布前再次核验，拒绝把构建期间发生变化的母本标记为已同步。"""
    if source_fingerprint(source_dir) != fingerprint:
        raise ValueError(f"构建期间 {source_dir.name} 已变化，请重新生成")
    source = source_dir.name if source_dir.parent == staging_dir.parent else str(source_dir.resolve())
    write_json(staging_dir / _SOURCE_FILE, {"source": source, "fingerprint": fingerprint})


def validate_processed_dir(directory: Path) -> None:
    """外部独立目录不要求母本。旧版无指纹时检查是否仍包含已移出的来源。"""
    marker = directory / _SOURCE_FILE
    if marker.is_file():
        record = read_json(marker)
        source_dir = directory.parent / record["source"]
        if source_fingerprint(source_dir) == record["fingerprint"]:
            return
    else:
        source_name = {"train": "init", "test": "init_test"}.get(directory.name)
        if not source_name or not (directory.parent / source_name).is_dir():
            return
        source_dir = directory.parent / source_name
        sources = {folder.name.casefold() for folder, _ in iter_arc_dirs(source_dir)}
        for path in iter_arc_data_paths(directory, recursive=True):
            source, _ = parse_training_source(path, fallback_to_parent_enable=False)
            if source and source not in sources:
                break
        else:
            return
    raise ValueError(f"{source_dir.name} 已变化，请在「数据集获取」重新生成 {directory.name}")
