"""文件读写、原子发布与目录移动工具。

业务模块负责生成和校验内容，本模块只负责在最终路径上安全读写、替换或移动文件。
"""

from __future__ import annotations

import json
import hashlib
import os
import shutil
import stat
import time
from collections.abc import Iterable
from contextlib import contextmanager
from pathlib import Path
from typing import Any
from uuid import uuid4


def _remove_readonly(function, path, error) -> None:
    """快照会继承 Windows 只读属性；仅在权限错误时清除属性并重试删除。"""
    if not isinstance(error[1], PermissionError):
        raise error[1]
    Path(path).chmod(stat.S_IREAD | stat.S_IWRITE | stat.S_IEXEC)
    function(path)


def remove_path(path: Path) -> None:
    if path.is_dir():
        shutil.rmtree(path, onerror=_remove_readonly)
    else:
        try:
            path.unlink(missing_ok=True)
        except PermissionError as error:
            _remove_readonly(os.unlink, path, (type(error), error, error.__traceback__))


def remove_empty_parent_directories(directory: Path, root: Path) -> None:
    """自下而上删除不再包含条目的父目录，兼容 Windows 采集目录的只读属性。"""
    parent = directory
    while parent != root and root in parent.parents:
        if not parent.is_dir():
            parent = parent.parent
            continue
        try:
            has_entries = any(parent.iterdir())
        except PermissionError:
            parent.chmod(0o700)
            has_entries = any(parent.iterdir())
        if has_entries:
            break
        try:
            parent.rmdir()
        except PermissionError:
            parent.chmod(0o700)
            parent.rmdir()
        parent = parent.parent


def create_temporary_path(target_path: Path | str) -> Path:
    """为目标文件或目录创建同级临时路径，调用方负责写入内容。"""
    target = Path(target_path).resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    return target.with_name(f".{target.name}.{uuid4().hex}.tmp")


def rename_directory(source_path: Path | str, target_path: Path | str) -> None:
    """在 Windows 下重命名目录并短暂重试文件锁。"""
    source = Path(source_path).resolve()
    target = Path(target_path).resolve()
    for attempt, delay in enumerate((0.0, 0.05, 0.2, 0.5, 1.0)):
        if delay:
            time.sleep(delay)
        try:
            os.rename(source, target)
            return
        except PermissionError:
            if attempt == 4:
                raise


def publish_file(temp_path: Path | str, target_path: Path | str) -> Path:
    """原子替换一个文件；目标被其他会话短暂占用时退避重试。"""
    temporary = Path(temp_path).resolve()
    target = Path(target_path).resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    for attempt, delay in enumerate((0.0, 0.05, 0.2, 0.5, 1.0)):
        if delay:
            time.sleep(delay)
        try:
            os.replace(temporary, target)
            return target
        except PermissionError:
            if attempt == 4:
                raise


def write_text_atomic(target_path: Path | str, text: str) -> Path:
    """以同级临时文件原子替换文本；目标被其他会话短暂占用时退避重试。"""
    target = Path(target_path).resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    # 采集目录在 Windows 上可能继承只读属性，先确保目录与旧文件可写。
    try:
        target.parent.chmod(0o700)
    except OSError:
        pass
    if target.exists():
        try:
            target.chmod(0o600)
        except OSError:
            pass
    temporary = create_temporary_path(target)
    try:
        # 固定 LF，避免 Windows 的 CRLF 让同一份文件在不同平台哈希不一致。
        temporary.write_text(text, encoding="utf-8", newline="\n")
        return publish_file(temporary, target)
    finally:
        if temporary.exists():
            try:
                temporary.unlink()
            except OSError:
                pass


def publish_directory(temp_path: Path | str, target_path: Path | str) -> Path:
    """用已验证的临时目录替换一个目标。"""
    target = Path(target_path).resolve()
    with publish_directories({target: Path(temp_path)}):
        pass
    return target


@contextmanager
def stage_directory(target: Path):
    """先写同级临时目录，全部成功后再发布，构建失败时保留旧结果。"""
    temporary = create_temporary_path(target)
    temporary.mkdir()
    try:
        yield temporary
        publish_directory(temporary, target)
    finally:
        if temporary.exists():
            shutil.rmtree(temporary, ignore_errors=True)


@contextmanager
def publish_directories(directories: dict[Path, Path | None]):
    """发布目录或移除指定目录，在登记完成前保留原目录备份。"""
    pairs = [(target.resolve(), temp.resolve() if temp is not None else None) for target, temp in directories.items()]
    backups: list[tuple[Path, Path]] = []
    published: list[Path] = []
    try:
        for target, temporary in pairs:
            target.parent.mkdir(parents=True, exist_ok=True)
            if target.exists():
                backup = create_temporary_path(target)
                rename_directory(target, backup)
                backups.append((target, backup))
            if temporary is not None:
                rename_directory(temporary, target)
                published.append(target)
        yield
    except Exception:
        for target in reversed(published):
            remove_path(target)
        for target, backup in reversed(backups):
            rename_directory(backup, target)
        raise
    else:
        for _, backup in backups:
            remove_path(backup)
    finally:
        for _, temporary in pairs:
            if temporary is not None and temporary.exists():
                remove_path(temporary)


@contextmanager
def preserve_paths(paths: list[Path], *, backup_dir: Path | None = None):
    """失败时恢复明确列出的目标；可把快照放到同卷的独立目录。"""
    targets = list(dict.fromkeys(path.resolve() for path in paths))
    if any(path == path.parent for path in targets):
        raise ValueError("不能为文件系统根目录创建操作快照")
    if any(parent in child.parents for parent in targets for child in targets):
        raise ValueError("操作快照目标不能互相包含")
    snapshots: list[tuple[Path, Path, bool]] = []
    rollback_failed = False
    try:
        for target in targets:
            backup = create_temporary_path(target if backup_dir is None else backup_dir / target.name)
            existed = target.exists()
            snapshots.append((target, backup, existed))
            if target.is_dir():
                shutil.copytree(target, backup)
            elif existed:
                shutil.copy2(target, backup)
        try:
            yield
        except Exception:
            try:
                for target, backup, existed in reversed(snapshots):
                    if target.exists():
                        remove_path(target)
                    if existed:
                        target.parent.mkdir(parents=True, exist_ok=True)
                        os.replace(backup, target)
            except Exception:
                rollback_failed = True  # 保留剩余快照，不能在回滚失败时清掉唯一备份。
                raise
            raise
    finally:
        if not rollback_failed:
            for _, backup, _ in snapshots:
                if backup.exists():
                    remove_path(backup)


def publish_files(files: dict[Path | str, Path | str]) -> None:
    """替换多个文件；任一替换失败时恢复已发布文件。"""
    backups: list[tuple[Path, Path]] = []
    published: list[Path] = []
    pairs = [(Path(target).resolve(), Path(temp).resolve()) for target, temp in files.items()]
    try:
        for target, temporary in pairs:
            target.parent.mkdir(parents=True, exist_ok=True)
            if target.exists():
                backup = target.with_name(f".{target.name}.{uuid4().hex}.backup")
                publish_file(target, backup)
                backups.append((target, backup))
            publish_file(temporary, target)
            published.append(target)
    except Exception:
        for target in reversed(published):
            target.unlink(missing_ok=True)
        for target, backup in reversed(backups):
            if backup.exists() and not target.exists():
                publish_file(backup, target)
        raise
    else:
        for _, backup in backups:
            backup.unlink(missing_ok=True)
    finally:
        for _, temporary in pairs:
            temporary.unlink(missing_ok=True)


def move_files(files: dict[Path, Path]) -> None:
    """预检查全部归档目标，再移动文件；中途失败则恢复已移动的源文件。"""
    for source, target in files.items():
        if not source.is_file():
            raise FileNotFoundError(f"源文件不存在：{source}")
        if target.exists():
            raise FileExistsError(f"归档目标已存在：{target}")
    moved = []
    created_dirs = set()
    try:
        for source, target in files.items():
            parent = target.parent
            while not parent.exists():
                created_dirs.add(parent)
                parent = parent.parent
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(source), str(target))
            moved.append((source, target))
    except Exception:
        for source, target in reversed(moved):
            source.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(target), str(source))
        for directory in sorted(created_dirs, key=lambda path: len(path.parts), reverse=True):
            if directory.is_dir() and not any(directory.iterdir()):
                directory.rmdir()
        raise


def read_json(path: Path | str) -> Any:
    """读取 UTF-8 JSON 文件并返回解析结果。"""
    return json.loads(Path(path).read_text(encoding="utf-8"))


def fingerprint_paths(paths: Iterable[Path], root: Path) -> str:
    """按相对名、大小和 mtime 生成稳定指纹，不读取光谱内容。"""
    digest = hashlib.sha256()
    relative_paths = ((path.relative_to(root).as_posix(), path) for path in paths)
    for name, path in sorted(relative_paths):
        stat = path.stat()
        digest.update(name.encode("utf-8"))
        digest.update(str(stat.st_size).encode("ascii"))
        digest.update(str(stat.st_mtime_ns).encode("ascii"))
    return digest.hexdigest()


def file_sha256(path: Path | str) -> str:
    """分块计算文件 sha256，避免大文件整体读入内存。"""
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path: Path | str, payload: Any) -> Path:
    """以两空格缩进原子写入 JSON，并保留末尾换行。"""
    text = json.dumps(payload, ensure_ascii=False, indent=2) + "\n"
    return write_text_atomic(path, text)


def append_json_line(path: Path | str, payload: Any) -> None:
    """以 UTF-8 向日志追加一条完整的 JSON 记录。"""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(payload, ensure_ascii=False) + "\n")


__all__ = [
    "append_json_line",
    "create_temporary_path",
    "file_sha256",
    "fingerprint_paths",
    "publish_directory",
    "publish_directories",
    "publish_file",
    "publish_files",
    "preserve_paths",
    "move_files",
    "read_json",
    "remove_empty_parent_directories",
    "remove_path",
    "rename_directory",
    "write_json",
    "write_text_atomic",
]
