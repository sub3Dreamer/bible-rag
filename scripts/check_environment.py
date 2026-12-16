"""Compare installed packages with the Windows snapshot without network access."""
from importlib import metadata
import json
from pathlib import Path
import platform
import subprocess
import sys

from packaging.markers import default_environment
from packaging.requirements import Requirement
from packaging.utils import canonicalize_name


def read_pins(lines):
    pins = {}
    for line in lines:
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        req = Requirement(line)
        name = canonicalize_name(req.name)
        specs = list(req.specifier)
        if (req.marker or req.extras or req.url or len(specs) != 1
                or specs[0].operator != "==" or "*" in specs[0].version or name in pins):
            raise ValueError("Expected unique exact pins")
        pins[name] = specs[0].version
    if not pins:
        raise ValueError("Empty requirements")
    return pins


def linux_candidates(packages, pins):
    # Evaluate metadata from the installed wheels, not a Linux dependency resolution.
    target = dict(default_environment(), sys_platform="linux", platform_system="Linux",
                  os_name="posix", platform_machine="x86_64", extra="")
    missing = set()
    for name in pins.keys() & packages.keys():
        for line in packages[name].requires or []:
            req = Requirement(line)
            dependency = canonicalize_name(req.name)
            if dependency not in pins and req.marker and req.marker.evaluate(target):
                missing.add(dependency)
    return sorted(missing)


def main():
    path = Path(__file__).resolve().parents[1] / "requirements.txt"
    pins = read_pins(path.read_text(encoding="utf-8-sig").splitlines())
    packages = {canonicalize_name(d.name): d for d in metadata.distributions()}
    missing = sorted(pins.keys() - packages.keys())
    changed = sorted(k for k in pins.keys() & packages.keys() if packages[k].version != pins[k])
    extra = sorted(packages.keys() - pins.keys() - {"pip"})
    check = subprocess.run(
        [sys.executable, "-B", "-m", "pip", "--isolated", "--disable-pip-version-check", "check"],
        capture_output=True, timeout=60,
    )
    runtime = platform.system() == "Windows" and sys.version_info[:3] == (3, 12, 15)
    print(json.dumps(dict(python=platform.python_version(), system=platform.system(),
                          runtime_match=runtime, pins=len(pins), missing=missing,
                          changed=changed, extra=extra, pip_check=check.returncode,
                          linux_candidates=linux_candidates(packages, pins))))
    return int(not runtime or bool(missing or changed or extra or check.returncode))


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as exc:
        raise SystemExit(f"Environment check failed ({type(exc).__name__})") from None
