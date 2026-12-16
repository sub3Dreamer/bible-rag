from unittest.mock import patch

from scripts.benchmark_service_resources import resources, timing


def test_process_and_device_memory_use_mib(monkeypatch):
    monkeypatch.setenv("SystemRoot", r"C:\Windows")
    with patch("scripts.benchmark_service_resources.command", side_effect=[
        '{"python":1048576,"ollama":2097152}', "0, 512\n1, 128\n",
    ]):
        assert resources() == dict(python_working_set_mib=1.0, ollama_working_set_mib=2.0,
                                   gpu_0_used_mib=512, gpu_1_used_mib=128)


def test_gpu_query_failure_preserves_memory_and_leaves_vram_absent(monkeypatch):
    monkeypatch.setenv("SystemRoot", r"C:\Windows")
    with patch("scripts.benchmark_service_resources.command", side_effect=[
        '{"python":1048576,"ollama":2097152}', FileNotFoundError(),
    ]):
        assert resources() == dict(python_working_set_mib=1.0, ollama_working_set_mib=2.0)


def test_timing_uses_shared_percentile_calculation():
    assert timing([10, 20, 30]) == dict(n=3, mean=20, p50=20, p95=29)
