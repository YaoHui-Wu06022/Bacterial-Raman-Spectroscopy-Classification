import subprocess

from windows import launch_ui


def test_windows_launcher_selects_cuda_and_supported_rocm(monkeypatch):
    monkeypatch.setenv("SystemRoot", "C:/Windows")
    nvidia = {"Name": "NVIDIA GeForce GTX 1080", "PNPDeviceID": "PCI\\VEN_10DE", "ConfigManagerErrorCode": 0}
    amd = {
        "Name": "AMD Radeon RX 7700 XT", "PNPDeviceID": "PCI\\VEN_1002",
        "DriverVersion": "32.0.21016.1010", "ConfigManagerErrorCode": 0,
    }
    monkeypatch.setattr(launch_ui.subprocess, "run", lambda *args, **kwargs: subprocess.CompletedProcess([], 0, "6.1\n"))
    assert [backend for backend, _ in launch_ui._resolve_gpu_backends([nvidia, amd], 26200)] == ["cuda126"]

    candidate = {**amd, "DriverVersion": "32.0.32029.2010"}
    assert not launch_ui._resolve_gpu_backends([candidate], 26100)
    [(backend, options)] = launch_ui._resolve_gpu_backends([candidate], 26200)
    assert backend == "rocm"
    assert f"torch[device-gfx1101]=={launch_ui.AMD_TORCH_VERSION}" in options
    apu = {**candidate, "Name": "AMD Radeon 8060S Graphics"}
    [(backend, options)] = launch_ui._resolve_gpu_backends([apu], 26200)
    assert f"torch[device-gfx1151]=={launch_ui.AMD_TORCH_VERSION}" in options
    monkeypatch.setattr(launch_ui.subprocess, "run", lambda *args, **kwargs: subprocess.CompletedProcess([], 0, "8.6\n"))
    assert [backend for backend, _ in launch_ui._resolve_gpu_backends([nvidia, candidate], 26200)] == ["cuda", "rocm"]


def test_windows_launcher_requires_gpu_probe_to_pass(tmp_path, monkeypatch):
    monkeypatch.setattr(launch_ui, "RUNTIME_DIR", tmp_path)
    monkeypatch.setattr(launch_ui, "_resolve_gpu_backends", lambda *_: [("cuda", ("--torch-backend", "auto"))])
    gpu = tmp_path / "venv-cuda/Scripts/python.exe"
    gpu.parent.mkdir(parents=True)
    gpu.touch()
    installs = []
    monkeypatch.setattr(launch_ui, "_install_requirements", lambda python, options: installs.append((python, options)))

    def probe(args, **kwargs):
        assert args[0] == gpu and args[-1] == "cuda"
        if is_failure_enabled:
            raise subprocess.CalledProcessError(1, args)

    monkeypatch.setattr(launch_ui.subprocess, "run", probe)
    is_failure_enabled = False
    assert launch_ui.prepare_python([], 26200) == gpu
    is_failure_enabled = True
    assert launch_ui.prepare_python([], 26200) == tmp_path / "venv/Scripts/python.exe"
    assert installs[-1][1][:2] == ("--torch-backend", "cpu")
