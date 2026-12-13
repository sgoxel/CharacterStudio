"""Start portable ComfyUI without a per-file installed-package metadata scan."""
import csv
import functools
import importlib.metadata
import io
import os
from pathlib import Path, PurePosixPath
import runpy
import sys


def package_names(distribution):
    declared = distribution.read_text('top_level.txt')
    if declared:
        return declared.split()
    record = distribution.read_text('RECORD')
    sources = distribution.read_text('SOURCES.txt') if not record else None
    paths = (row[0] for row in csv.reader(io.StringIO(record)) if row) if record else (sources or '').splitlines()
    candidates = {}
    for entry in paths:
        parts = PurePosixPath(entry).parts
        if not parts: continue
        first = parts[0]
        # Ignore scripts, dist-info, shared data and paths outside the package.
        name = first if len(parts) > 1 else first.split('.')[0]
        if not name.isidentifier(): continue
        if len(parts) == 1 and not first.endswith(('.py', '.pyd', '.so')): continue
        candidates[name] = first
    # Installed top-level modules/directories must exist. Check each package
    # once, rather than stat every header, tensor kernel and data file in it.
    return [name for name, entry in candidates.items() if Path(distribution.locate_file(entry)).exists()]


@functools.lru_cache(maxsize=1)
def packages_distributions():
    result = {}
    for distribution in importlib.metadata.distributions():
        name = distribution.metadata.get('Name')
        if name:
            for package in package_names(distribution):
                result.setdefault(package, []).append(name)
    return result


def instance_name(port):
    return rf"Local\CharacterStudioV2-ComfyUI-{port}"


def _claim_instance(port):
    from ctypes import WinDLL, get_last_error, WinError, wintypes

    kernel = WinDLL("kernel32", use_last_error=True)
    kernel.CreateMutexW.argtypes = [wintypes.LPVOID, wintypes.BOOL, wintypes.LPCWSTR]
    kernel.CreateMutexW.restype = wintypes.HANDLE
    kernel.CloseHandle.argtypes = [wintypes.HANDLE]
    handle = kernel.CreateMutexW(None, False, instance_name(port))
    error = get_last_error()
    if not handle:
        raise WinError(error)
    if error == 183:  # ERROR_ALREADY_EXISTS
        kernel.CloseHandle(handle)
        raise SystemExit(f"ComfyUI is already starting or running on port {port}.")
    return kernel, handle


def main():
    importlib.metadata.packages_distributions = packages_distributions
    script = Path(sys.argv[1]).resolve()
    sys.argv = [str(script), *sys.argv[2:]]
    sys.path.insert(0, str(script.parent))
    os.chdir(script.parent)
    if os.name != "nt":
        runpy.run_path(str(script), run_name='__main__')
        return
    import argparse
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--port", type=int, default=8188)
    options, _ = parser.parse_known_args(sys.argv[1:])
    kernel, handle = _claim_instance(options.port)
    try:
        runpy.run_path(str(script), run_name='__main__')
    finally:
        kernel.CloseHandle(handle)


if __name__ == '__main__': main()
