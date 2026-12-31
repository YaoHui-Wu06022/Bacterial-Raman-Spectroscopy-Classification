import subprocess
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from windows import launch_ui


def test_first_launch_opens_browser_without_email_prompt(monkeypatch):
    monkeypatch.setattr(launch_ui.sys, "getwindowsversion", lambda: SimpleNamespace(build=26200), raising=False)
    monkeypatch.setattr(launch_ui, "load_display_adapters", lambda: [])
    monkeypatch.setattr(launch_ui, "prepare_python", lambda *_: "python.exe")
    run = Mock(return_value=SimpleNamespace(returncode=0))
    monkeypatch.setattr(subprocess, "run", run)
    assert launch_ui.main() == 0
    assert "--server.headless=false" in run.call_args.args[0]
    assert run.call_args.kwargs["env"]["STREAMLIT_SERVER_SHOW_EMAIL_PROMPT"] == "false"


def test_missing_cim_uses_nvidia_smi_without_guessing_gpu(monkeypatch):
    monkeypatch.setenv("SystemRoot", "Windows")
    run = Mock(side_effect=[OSError(), SimpleNamespace(stdout="6.1\n"), OSError()])
    monkeypatch.setattr(subprocess, "run", run)
    adapters = launch_ui.load_display_adapters()
    assert launch_ui._resolve_gpu_backends(adapters, 26200)[0][0] == "cuda126"
    assert launch_ui._resolve_gpu_backends([], 26200) == []


@pytest.mark.parametrize("cpu_wheel", [False, True])
def test_relaunch_reuses_verified_install_and_rechecks_changes(tmp_path, monkeypatch, cpu_wheel):
    monkeypatch.chdir(tmp_path)
    requirements = tmp_path / "requirements-ui.txt"
    requirements.write_text("torch\n", encoding="utf-8")
    for name in ("venv", "venv-cuda"):
        environment = launch_ui.RUNTIME_DIR / name
        (environment / "Scripts").mkdir(parents=True)
        (environment / "Scripts/python.exe").touch()
        packages = environment / "Lib/site-packages"
        for package in ("torch", "streamlit"):
            (packages / package).mkdir(parents=True)
            (packages / package / "__init__.py").touch()
    if cpu_wheel:
        (packages / "torch-2.9+cpu.dist-info").mkdir()
    adapters = [dict(ConfigManagerErrorCode=0, PNPDeviceID="VEN_10DE", DriverVersion="1")]
    monkeypatch.setattr(launch_ui, "_resolve_gpu_backends", lambda *_: [("cuda", ("--torch-backend", "auto"))])
    install = Mock()
    probe = Mock()
    monkeypatch.setattr(launch_ui, "_install_requirements", install)
    monkeypatch.setattr(subprocess, "run", probe)
    expected = "venv" if cpu_wheel else "venv-cuda"
    assert launch_ui.prepare_python(adapters, 26200).parents[1].name == expected
    assert install.called and (cpu_wheel or probe.called)
    install.reset_mock()
    probe.reset_mock()
    assert launch_ui.prepare_python(adapters, 26200).parents[1].name == expected
    install.assert_not_called()
    probe.assert_not_called()
    adapters[0]["DriverVersion"] = "2"
    probe.side_effect = subprocess.CalledProcessError(1, "gpu")
    assert launch_ui.prepare_python(adapters, 26200).parents[1].name == "venv"
    assert install.called
    if not cpu_wheel:
        probe.side_effect = None
        assert launch_ui.prepare_python(adapters, 26200).parents[1].name == "venv-cuda"
    install.reset_mock()
    requirements.write_text("torch\nnumpy\n", encoding="utf-8")
    launch_ui.prepare_python(adapters, 26200)
    assert install.called
