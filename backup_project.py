"""每月备份项目到同级的研究生课题备份目录。"""

from datetime import date
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import ZIP_DEFLATED, ZipFile


PROJECT_DIR = Path(__file__).resolve().parent
BACKUP_DIR = PROJECT_DIR.parent / "研究生课题备份"
BID_DIR = Path("dataset", "bacteriaID")
SCRIPT_SUFFIXES = {".py", ".ps1", ".cmd", ".bat", ".sh"}


def _raise_walk_error(error: OSError) -> None:
    raise error


def _write_project_archive(project_dir: Path, archive_path: Path) -> None:
    """保留项目目录结构，bacteriaID 内只写入脚本。"""
    with ZipFile(archive_path, "w", ZIP_DEFLATED, compresslevel=1, strict_timestamps=False) as archive:
        for directory, subdirectories, filenames in project_dir.walk(on_error=_raise_walk_error):
            is_bid = directory.relative_to(project_dir).is_relative_to(BID_DIR)
            if not is_bid:
                archive.write(directory, directory.relative_to(project_dir.parent).as_posix())

            for name in subdirectories:
                if (directory / name).is_junction():
                    raise OSError(f"备份遇到目录联接：{directory / name}")

            for name in filenames:
                path = directory / name
                if is_bid and path.suffix.lower() not in SCRIPT_SUFFIXES:
                    continue
                if path.is_symlink():
                    raise OSError(f"备份遇到符号链接：{path}")

                before = path.stat()
                archive.write(path, path.relative_to(project_dir.parent).as_posix())
                after = path.stat()
                if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
                    raise OSError(f"备份期间文件发生变化：{path}")


def backup_project(project_dir: Path, backup_dir: Path, today: date) -> Path:
    """先写临时包并校验内容，再发布当月 ZIP。"""
    project_dir = project_dir.resolve()
    backup_dir = backup_dir.resolve()
    if backup_dir.is_relative_to(project_dir):
        raise ValueError("备份目录必须位于项目目录外")

    backup_dir.mkdir(parents=True, exist_ok=True)
    archive_path = backup_dir / f"{project_dir.name}_{today:%Y-%m}.zip"
    if archive_path.is_file():
        print(f"当月备份已存在：{archive_path}")
        return archive_path

    with NamedTemporaryFile(dir=backup_dir, prefix=f"{archive_path.stem}_", suffix=".part", delete=False) as temporary:
        temporary_path = Path(temporary.name)
    try:
        _write_project_archive(project_dir, temporary_path)
        with ZipFile(temporary_path) as archive:
            damaged_member = archive.testzip()
            if damaged_member is not None:
                raise OSError(f"备份校验失败：{damaged_member}")

        # Windows 上 rename 遇到同名目标会失败，避免并发运行时覆盖成品。
        try:
            temporary_path.rename(archive_path)
        except FileExistsError:
            print(f"当月备份已存在：{archive_path}")
        else:
            print(f"备份完成：{archive_path}")
    finally:
        temporary_path.unlink(missing_ok=True)
    return archive_path


if __name__ == "__main__":
    backup_project(PROJECT_DIR, BACKUP_DIR, date.today())
