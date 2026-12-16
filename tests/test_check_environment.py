from types import SimpleNamespace

import pytest

from scripts.check_environment import linux_candidates, read_pins


@pytest.mark.parametrize("lines", [[], ["a>=1"], ["a==1.*"], ["a-b==1", "a_b==1"]])
def test_require_exact_unique_pins(lines):
    with pytest.raises(ValueError):
        read_pins(lines)


def test_linux_candidates_only_include_active_unpinned_markers():
    pins = read_pins(["A==1", "B_C==2"])
    packages = {"a": SimpleNamespace(requires=[
        "b-c; sys_platform == 'linux'", "other; sys_platform == 'win32'",
        "linux_lib; platform_machine == 'x86_64'", "optional; extra == 'test'",
    ])}
    assert linux_candidates(packages, pins) == ["linux-lib"]
