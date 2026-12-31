"""为 Windows 启动包选择并验证 PyTorch 后端。"""

import json
import os
import re
import subprocess
import sys
from pathlib import Path


RUNTIME_DIR = Path(".raman-runtime")
UV = [r".\_launcher\uv.exe", "--no-config", "--system-certs"]
AMD_INDEX = "https://stable.repo.amd.com/rocm/whl-next/"
AMD_TORCH_VERSION = "2.15.0+rocm10.2.0"
# ROCm 10.2 Windows 包按 LLVM 架构提供设备 wheel，避免下载其它设备的运行库。
AMD_ARCHITECTURES = (
    ("gfx1201", r"\b(?:RX\s+9070|PRO\s+R9700)\b"),
    ("gfx1200", r"\bRX\s+9060\b"),
    ("gfx1150", r"\bRadeon\s+(?:890M|880M)\b"),
    ("gfx1151", r"\bRadeon\s+(?:8065S|8060S|8050S|8040S)\b"),
    ("gfx1152", r"\bRadeon\s+(?:860M|840M)\b"),
    ("gfx1100", r"\b(?:RX\s+7900(?:\s|$)|PRO\s+W(?:7900D?|7800)\b)"),
    ("gfx1101", r"\b(?:RX\s+(?:7800|7700)|PRO\s+W7700)\b"),
    ("gfx1102", r"\b(?:RX\s+7600|PRO\s+W7600)\b"),
)
GPU_PROBE = """
import sys
import torch

backend = torch.version.hip if sys.argv[1] == 'rocm' else torch.version.cuda
if not backend or not torch.cuda.is_available():
    raise RuntimeError(f'{sys.argv[1]} unavailable in PyTorch {torch.__version__}')
model = torch.nn.Conv1d(1, 2, 3, device='cuda')
inputs = torch.ones(2, 1, 8, device='cuda', requires_grad=True)
model(inputs).square().mean().backward()
torch.cuda.synchronize()
if not torch.isfinite(inputs.grad).all().item():
    raise RuntimeError('GPU smoke test returned non-finite gradients')
print(f'GPU: {torch.cuda.get_device_name(0)}, PyTorch {torch.__version__}')
"""


def load_display_adapters() -> list[dict]:
    """从 Windows CIM 读取显卡和设备驱动版本。"""
    powershell = Path(os.environ["SystemRoot"]) / "System32/WindowsPowerShell/v1.0/powershell.exe"
    command = (
        "[Console]::OutputEncoding = [Text.Encoding]::UTF8; "
        "ConvertTo-Json -Compress -InputObject @(Get-CimInstance Win32_VideoController | "
        "Select-Object Name, PNPDeviceID, DriverVersion, ConfigManagerErrorCode)"
    )
    try:
        result = subprocess.run(
            [powershell, "-NoProfile", "-NonInteractive", "-Command", command],
            capture_output=True, encoding="utf-8-sig", check=True, timeout=20,
        )
        return json.loads(result.stdout) or []
    except (OSError, ValueError, subprocess.SubprocessError) as error:
        print(f"无法读取显卡信息。{error}")
        return []


def _resolve_nvidia_backend(has_adapter: bool) -> tuple[str, tuple[str, ...]] | None:
    nvidia_smi = Path(os.environ["SystemRoot"]) / "System32/nvidia-smi.exe"
    try:
        result = subprocess.run(
            [nvidia_smi, "--query-gpu=compute_cap", "--format=csv,noheader"],
            capture_output=True, encoding="utf-8", check=True, timeout=10,
        )
        capability = tuple(map(int, result.stdout.splitlines()[0].split(".")))
    except (OSError, ValueError, IndexError, subprocess.SubprocessError):
        if not has_adapter:
            return None
        capability = None
    # Maxwell、Pascal、Volta 使用仍包含对应内核的 CUDA 12.6 wheel。
    if capability is not None and (5, 0) <= capability < (7, 5):
        return "cuda126", ("--torch-backend", "cu126", "--only-binary", ":all:", "torch<2.15")
    return "cuda", ("--torch-backend", "auto", "--only-binary", ":all:")


def _resolve_gpu_backends(adapters: list[dict], windows_build: int) -> list[tuple[str, tuple[str, ...]]]:
    """返回可尝试的 NVIDIA 和 AMD 后端，CPU 由启动流程统一处理。"""
    backends = []
    enabled = [adapter for adapter in adapters if adapter["ConfigManagerErrorCode"] == 0]
    has_nvidia = any("VEN_10DE" in (adapter["PNPDeviceID"] or "").upper() for adapter in enabled)
    if has_nvidia or not adapters:
        nvidia = _resolve_nvidia_backend(has_nvidia)
        if nvidia:
            backends.append(nvidia)
    architectures = set()
    for adapter in enabled:
        if "VEN_1002" not in (adapter["PNPDeviceID"] or "").upper():
            continue
        name = adapter["Name"] or ""
        architecture = next((arch for arch, pattern in AMD_ARCHITECTURES if re.search(pattern, name, re.I)), None)
        if architecture is None:
            continue
        driver = adapter["DriverVersion"] or ""
        version = tuple(map(int, driver.split("."))) if re.fullmatch(r"\d+\.\d+\.\d+\.\d+", driver) else ()
        # Adrenalin 26.11.2 为不同设备提供两个驱动版本，分别比较对应分支。
        minimum = (32, 0, 32029, 2010) if version >= (32, 0, 30000) else (32, 0, 21045, 29003)
        if windows_build < 26200 or version < minimum:
            print(f"检测到 {name}，当前驱动 {driver or '未知'}。ROCm 10.2 需要 Windows 11 25H2 和 Adrenalin 26.11.2 或更新版本。")
            continue
        architectures.add(architecture)
    if architectures:
        extras = ",".join(f"device-{arch}" for arch in sorted(architectures))
        backends.append(("rocm", ("--index", AMD_INDEX, f"torch[{extras}]=={AMD_TORCH_VERSION}")))
    return backends


def _install_requirements(python: Path, options: tuple[str, ...]) -> None:
    env = os.environ.copy()
    env.pop("UV_TORCH_BACKEND", None)
    subprocess.run(
        [*UV, "pip", "install", "--python", python, "-r", "requirements-ui.txt", *options],
        env=env, check=True,
    )


def _ensure_backend(python: Path, options: tuple[str, ...], backend: str = "cpu", hardware: tuple | None = None) -> bool:
    """仅复用同一驱动和依赖下已验证的环境。安装异常或 GPU 验证失败时不写缓存。"""
    environment = python.parents[1]
    packages = environment / "Lib/site-packages"
    stamp = environment / ".raman-ready"
    requirements = Path("requirements-ui.txt").read_text(encoding="utf-8")

    def signature() -> bytes:
        state = [requirements, options, hardware, python.stat().st_mtime_ns, packages.stat().st_mtime_ns]
        return json.dumps(state, sort_keys=True).encode()

    def has_cpu_wheel() -> bool:
        return backend.startswith("cuda") and any(packages.glob("torch-*+cpu.dist-info"))

    if (
        stamp.is_file() and (backend == "cpu" or hardware)
        and all((packages / name / "__init__.py").is_file() for name in ("torch", "streamlit"))
        and stamp.read_bytes() == signature()
    ):
        return not has_cpu_wheel()

    # auto 可能因驱动过旧安装 CPU wheel，只在环境变化后再尝试替换。
    retry = ("--reinstall-package", "torch") if has_cpu_wheel() else ()
    _install_requirements(python, options + retry)
    is_supported = not has_cpu_wheel()
    if is_supported and backend != "cpu":
        subprocess.run([python, "-s", "-X", "utf8", "-c", GPU_PROBE, backend], check=True, timeout=60)
    temporary = stamp.with_suffix(".tmp")
    temporary.write_bytes(signature())
    temporary.replace(stamp)
    return is_supported


def prepare_python(adapters: list[dict], windows_build: int) -> Path:
    """选择可通过卷积和反传验证的 GPU 环境，失败时保留 CPU 启动路径。"""
    for backend, options in _resolve_gpu_backends(adapters, windows_build):
        print(f"正在准备 PyTorch {backend.upper()} 环境。")
        environment = RUNTIME_DIR / f"venv-{backend}"
        python = environment / "Scripts/python.exe"
        try:
            if not python.is_file():
                subprocess.run([*UV, "venv", "--python", "3.12", "--managed-python", environment], check=True)
            hardware = (adapters, windows_build) if adapters else None
            if _ensure_backend(python, options, backend, hardware):
                return python
            print("未安装 CUDA 版 PyTorch，更新显卡驱动后会重试。")
        except (OSError, subprocess.SubprocessError) as error:
            detail = f"退出码 {error.returncode}，请查看上方日志。" if isinstance(error, subprocess.CalledProcessError) else str(error)
            print(f"{backend.upper()} 环境安装或 GPU 验证失败。{detail}")
    print("使用 CPU 版 PyTorch 启动。")
    python = RUNTIME_DIR / "venv/Scripts/python.exe"
    _ensure_backend(python, ("--torch-backend", "cpu", "--only-binary", ":all:"))
    return python


def main() -> int:
    python = prepare_python(load_display_adapters(), sys.getwindowsversion().build)
    print("正在启动 Raman UI。关闭此窗口可停止服务。")
    return subprocess.run([
        python, "-s", "-X", "utf8", "-m", "streamlit", "run", "app.py",
        "--server.address=127.0.0.1", "--server.headless=false", "--browser.gatherUsageStats=false",
    ], env={**os.environ, "STREAMLIT_SERVER_SHOW_EMAIL_PROMPT": "false"}).returncode


if __name__ == "__main__":
    raise SystemExit(main())
