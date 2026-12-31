"""生成包含源码、Windows 启动器和安装工具的可复制 ZIP。"""

import os
import shutil
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen
from zipfile import ZIP_DEFLATED, ZipFile

from ramanv2.common.file_ops import file_sha256, publish_file
from ramanv2.common.paths import PROJECT_ROOT
from ramanv2.packaging.archive import build_package_archive


UV_WHEEL_URL = (
    "https://files.pythonhosted.org/packages/43/0e/eba3b430e236a062ecb6a3fc953071ef62fd02fd978edfd69be8c498c25d/"
    "uv-0.12.4-py3-none-win_amd64.whl"
)
UV_WHEEL_SHA256 = "a49cf2bde46a181f3d22927221a8e9f1254c38b7d810a3d3a697c42f5053537f"


def build_windows_launcher() -> Path:
    """在临时目录编译并检查 ZIP，再替换正式发布文件。"""
    root = PROJECT_ROOT
    output = root / "output" / "windows_ui" / "RamanUI-win-x64.zip"
    output.parent.mkdir(parents=True, exist_ok=True)
    compiler = Path(os.environ["WINDIR"]) / "Microsoft.NET" / "Framework64" / "v4.0.30319" / "csc.exe"
    with TemporaryDirectory(dir=output.parent) as temporary:
        stage = Path(temporary)
        subprocess.run(
            [compiler, "/nologo", "/codepage:65001", "/target:exe", "/platform:x64",
             "/out:RamanUI.exe", os.path.relpath(root / "windows" / "Launcher.cs", stage)],
            cwd=stage, check=True,
        )
        wheel = stage / "uv.whl"
        with urlopen(UV_WHEEL_URL, timeout=60) as response, wheel.open("wb") as file:
            shutil.copyfileobj(response, file)
        if file_sha256(wheel) != UV_WHEEL_SHA256:
            raise ValueError("uv 下载文件的 SHA-256 校验失败")
        zip_path = build_package_archive(root / "ramanv2", stage / output.name)
        with ZipFile(wheel) as uv, ZipFile(zip_path, "a", compression=ZIP_DEFLATED) as archive:
            for name in ("app.py", "requirements-ui.txt", "使用手册.md", ".streamlit/config.toml"):
                archive.write(root / name, name)
            archive.write(stage / "RamanUI.exe", "RamanUI.exe")
            archive.write(root / "windows/launch_ui.py", "_launcher/launch_ui.py")
            binary = next(name for name in uv.namelist() if name.endswith("/scripts/uv.exe"))
            archive.writestr("_launcher/uv.exe", uv.read(binary))
            for name in uv.namelist():
                if ".dist-info/licenses/" in name and not name.endswith("/"):
                    archive.writestr("_launcher/" + name.split("/licenses/", 1)[1], uv.read(name))
        with ZipFile(zip_path) as archive:
            if (invalid := archive.testzip()) is not None:
                raise ValueError(f"启动包校验失败 {invalid}")
        return publish_file(zip_path, output)


if __name__ == "__main__":
    print(build_windows_launcher())
