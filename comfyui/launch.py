"""Check ComfyUI and start it in a visible console window (portable install, same command as v1).

is_online() asks GET <comfy_url>/system_stats without a proxy. request_start() starts ComfyUI
in a background thread unless it already answers or is already starting. request_restart() stops
the ComfyUI processes first (the ComfyUI main.py and the Studio's console wrapper, found by their
command lines) and then starts it the same way. Progress and the last failure are kept here and
reported by snapshot() to the server's /api/state.
"""
import json
import os
import re
import signal
import subprocess
import threading
import time
import urllib.request
from pathlib import Path
from urllib.parse import urlsplit

from .comfy_runtime import instance_name

HERE = Path(__file__).resolve().parent
ONLINE_CACHE_SECONDS = 2.0
START_LIMIT_SECONDS = 15 * 60
LOG_TAIL_BYTES = 256 * 1024
EXIT_MARKER = re.compile(r"\[ComfyUI exited with code (-?\d+)\]")
ANSI = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]")
CREATE_NEW_CONSOLE = getattr(subprocess, "CREATE_NEW_CONSOLE", 0)
CREATE_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)
STOP_LIMIT_SECONDS = 20
CONSOLE_WRAPPER = "comfy_console.py"
NO_PROXY = urllib.request.build_opener(urllib.request.ProxyHandler({}))

_lock = threading.Lock()
_online_cache = {"url": None, "at": 0.0, "online": False}
_state = {"starting": False, "stopping": False, "progress": "", "failure": ""}


class LaunchError(Exception):
    """ComfyUI cannot be started with the current settings; the message is for the user."""


def probe(comfy_url):
    """True when ComfyUI answers GET /system_stats with HTTP 200 within 2 seconds."""
    try:
        with NO_PROXY.open(comfy_url.rstrip("/") + "/system_stats", timeout=2) as response:
            return response.status == 200
    except Exception:
        return False


def is_online(comfy_url):
    """probe() with a result cache of about two seconds."""
    now = time.monotonic()
    with _lock:
        if _online_cache["url"] == comfy_url and now - _online_cache["at"] < ONLINE_CACHE_SECONDS:
            return _online_cache["online"]
    online = probe(comfy_url)
    with _lock:
        _online_cache.update(url=comfy_url, at=time.monotonic(), online=online)
    return online


def snapshot(comfy_url):
    """The comfy object of /api/state: url, online, starting, message."""
    with _lock:
        stopping = _state["stopping"]
    online = False if stopping else is_online(comfy_url)
    with _lock:
        starting, progress, failure = _state["starting"], _state["progress"], _state["failure"]
    if stopping:
        message = progress or "Stopping ComfyUI..."
    elif starting:
        message = progress or "Starting ComfyUI..."
    elif online:
        message = "ComfyUI is running."
    elif failure:
        message = failure
    else:
        message = "ComfyUI is not running. Press Start ComfyUI."
    return {"url": comfy_url, "online": online, "starting": starting, "message": message}


def _paths(settings):
    comfy = Path(settings["comfy_path"])
    portable = comfy.parent
    return comfy, portable, portable / "python_embeded" / "python.exe"


def _problem(settings):
    comfy, _portable, python = _paths(settings)
    if not (comfy / "main.py").is_file():
        return f"ComfyUI main.py not found in {comfy}. Check the ComfyUI folder in Settings."
    if not python.is_file():
        return f"Portable Python not found at {python}. Check the ComfyUI folder in Settings."
    return None


def _port(comfy_url):
    parts = urlsplit(comfy_url)
    return parts.port or (443 if parts.scheme == "https" else 80)


def _read_log_tail(path):
    """Cleaned text at the end of the ComfyUI log (ANSI codes removed, \\r treated as a line break)."""
    try:
        with open(path, "rb") as handle:
            handle.seek(0, os.SEEK_END)
            size = handle.tell()
            handle.seek(max(0, size - LOG_TAIL_BYTES))
            raw = handle.read()
    except OSError:
        return ""
    text = raw.decode("utf-8", errors="replace")
    return ANSI.sub("", text).replace("\r\n", "\n").replace("\r", "\n")


def _last_lines(path, count=10):
    lines = [line for line in _read_log_tail(path).split("\n") if line.strip()]
    return "\n".join(lines[-count:])


def request_start(settings, root):
    """Start ComfyUI unless it answers or is starting. Returns the comfy snapshot; raises LaunchError."""
    url = settings["comfy_url"]
    if is_online(url):
        return snapshot(url)
    problem = None
    with _lock:
        if not _state["starting"]:
            problem = _problem(settings)
            if problem:
                _state["failure"] = problem
            else:
                _state.update(starting=True, progress="Starting ComfyUI...", failure="")
                threading.Thread(target=_run, args=(settings, Path(root)),
                                 name="comfyui-start", daemon=True).start()
    if problem:
        raise LaunchError(problem)
    return snapshot(url)

def restarting():
    """True while a restart is stopping or starting ComfyUI (runs must wait)."""
    with _lock:
        return _state["stopping"] or _state["starting"]


def _process_rows():
    """[(pid, command line)] of the processes on this machine (Windows: PowerShell CIM; elsewhere: ps)."""
    if os.name == "nt":
        script = ("Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" | "
                  "Select-Object ProcessId,CommandLine | ConvertTo-Json -Compress")
        try:
            done = subprocess.run(["powershell.exe", "-NoProfile", "-NonInteractive", "-Command", script],
                                  capture_output=True, text=True, timeout=30, creationflags=CREATE_NO_WINDOW)
            data = json.loads(done.stdout or "[]")
        except (OSError, subprocess.SubprocessError, ValueError):
            return []
        if isinstance(data, dict):
            data = [data]
        if not isinstance(data, list):
            return []
        return [(item["ProcessId"], item.get("CommandLine") or "") for item in data
                if isinstance(item, dict) and isinstance(item.get("ProcessId"), int)]
    try:
        done = subprocess.run(["ps", "-eo", "pid=,args="], capture_output=True, text=True, timeout=20)
    except (OSError, subprocess.SubprocessError):
        return []
    rows = []
    for line in done.stdout.splitlines():
        parts = line.strip().split(None, 1)
        if len(parts) == 2 and parts[0].isdecimal():
            rows.append((int(parts[0]), parts[1]))
    return rows


def list_processes(comfy_path):
    """[(pid, command line)] of ComfyUI: its main.py (in comfy_path) or the Studio's console wrapper."""
    main = str(Path(comfy_path) / "main.py")
    needles = [main, CONSOLE_WRAPPER]
    if os.name == "nt":
        needles = [needle.replace("/", "\\").lower() for needle in needles]
    found = []
    for pid, command in _process_rows():
        if pid == os.getpid():
            continue
        text = command.replace("/", "\\").lower() if os.name == "nt" else command
        if any(needle in text for needle in needles):
            found.append((pid, command))
    return found


def _stop_process(pid):
    """Ends one process and its children (Windows: taskkill /T /F; elsewhere: SIGTERM, then SIGKILL)."""
    if os.name == "nt":
        try:
            subprocess.run(["taskkill", "/PID", str(pid), "/T", "/F"], capture_output=True, timeout=30,
                           creationflags=CREATE_NO_WINDOW)
        except (OSError, subprocess.SubprocessError):
            pass
        return
    try:
        os.kill(pid, signal.SIGTERM)
    except OSError:
        return
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        try:
            os.kill(pid, 0)
        except OSError:
            return
        time.sleep(0.2)
    try:
        os.kill(pid, signal.SIGKILL)
    except OSError:
        pass


def _set_progress(text):
    with _lock:
        _state["progress"] = text


def _restart(settings, root):
    """Stops ComfyUI and starts it again. Runs in a background thread; failures go to the snapshot."""
    url = settings["comfy_url"]
    try:
        found = list_processes(settings["comfy_path"])
        _set_progress(f"Stopping ComfyUI ({len(found)} process{'' if len(found) == 1 else 'es'})...")
        for pid, _command in found:
            _stop_process(pid)
        deadline = time.monotonic() + STOP_LIMIT_SECONDS
        while probe(url):
            if time.monotonic() >= deadline:
                if not found:
                    raise LaunchError(f"ComfyUI still answers at {url} and no ComfyUI process was found to stop. "
                                      "Close the program that runs it, then press Restart ComfyUI again.")
                raise LaunchError(f"ComfyUI still answers at {url} after it was stopped. "
                                  "Close its window and press Restart ComfyUI again.")
            time.sleep(0.5)
        with _lock:
            _state["stopping"] = False
            _online_cache.update(url=None)
        problem = _problem(settings)
        if problem:
            raise LaunchError(problem)
    except LaunchError as error:
        with _lock:
            _state.update(starting=False, stopping=False, progress="", failure=str(error))
        return
    except Exception as error:  # a bug must not leave the page waiting forever
        with _lock:
            _state.update(starting=False, stopping=False, progress="", failure=f"Restart failed: {error}")
        return
    _set_progress("Starting ComfyUI...")
    _run(settings, root)


def request_restart(settings, root):
    """Stop ComfyUI and start it again in the background. Returns the comfy snapshot (starting or stopping)."""
    url = settings["comfy_url"]
    with _lock:
        if _state["starting"] or _state["stopping"]:
            raise LaunchError("ComfyUI is already starting or restarting.")
        _state.update(starting=True, stopping=True, progress="Stopping ComfyUI...", failure="")
    threading.Thread(target=_restart, args=(settings, Path(root)), name="comfyui-restart", daemon=True).start()
    return snapshot(url)


def _runtime_exists(comfy_path, port):
    if os.name == "nt":
        from ctypes import WinDLL, get_last_error, WinError, wintypes

        kernel = WinDLL("kernel32", use_last_error=True)
        kernel.OpenMutexW.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.LPCWSTR]
        kernel.OpenMutexW.restype = wintypes.HANDLE
        kernel.CloseHandle.argtypes = [wintypes.HANDLE]
        handle = kernel.OpenMutexW(0x00100000, False, instance_name(port))
        if handle:
            kernel.CloseHandle(handle)
            return True
        error = get_last_error()
        if error != 2:  # ERROR_FILE_NOT_FOUND
            raise WinError(error)
    for _pid, command in list_processes(comfy_path):
        if CONSOLE_WRAPPER in command.casefold():
            continue  # The console can stay open after the Python runtime exits.
        configured = re.search(r'--port[ =]+["\x27]?(\d+)', command)
        if (int(configured[1]) if configured else 8188) == port:
            return True
    return False


def _run(settings, root):
    url = settings["comfy_url"]
    comfy, portable, python = _paths(settings)
    log = Path(root) / "logs" / "comfyui.log"
    try:
        port = _port(url)
        online = probe(url)
        if not online and _runtime_exists(comfy, port):
            _set_progress("ComfyUI is already starting. Waiting for it to respond...")
            deadline = time.monotonic() + START_LIMIT_SECONDS
            while not probe(url):
                if time.monotonic() >= deadline or not _runtime_exists(comfy, port):
                    raise LaunchError("The existing ComfyUI process did not come online. Check its console.")
                time.sleep(4)
            online = True
        if online or probe(url):
            with _lock:
                _state.update(starting=False, progress="", failure="")
                _online_cache.update(url=None)
            return
        log.parent.mkdir(parents=True, exist_ok=True)
        # Clear the previous run's log first: an old exit marker in it would look like this start failing.
        log.write_text("ComfyUI is starting in its own window.\n", encoding="utf-8")
        runtime_args = [str(python), "-X", "utf8", "-s", str(HERE / "comfy_runtime.py"), str(comfy / "main.py"),
                        "--windows-standalone-build", "--listen", "127.0.0.1", "--port", str(port),
                        "--disable-auto-launch", "--use-pytorch-cross-attention", "--max-upload-size", "1024"]
        command = [str(python), "-X", "utf8", "-s", str(HERE / "comfy_console.py"), str(log), *runtime_args]
        environment = {**os.environ, "PYTHONUNBUFFERED": "1"}
        process = subprocess.Popen(command, cwd=str(portable), stdin=subprocess.DEVNULL,
                                   creationflags=CREATE_NEW_CONSOLE, close_fds=True, env=environment)
        started = time.monotonic()
        while True:
            waited = int(time.monotonic() - started)
            if probe(url):
                with _lock:
                    _state.update(starting=False, progress="", failure="")
                    _online_cache.update(url=None)
                return
            tail = _read_log_tail(log)
            exited = EXIT_MARKER.search(tail)
            if exited:
                raise RuntimeError(f"ComfyUI stopped while starting (exit code {exited.group(1)}). "
                                   f"See the ComfyUI window.")
            if process.poll() is not None:
                raise RuntimeError(f"The ComfyUI window closed while ComfyUI was starting "
                                   f"(exit code {process.returncode}).")
            if waited >= START_LIMIT_SECONDS:
                raise RuntimeError("ComfyUI did not answer within 15 minutes. Check the ComfyUI window.")
            lines = [line for line in tail.split("\n") if line.strip()]
            last = lines[-1][:140] if lines else ""
            with _lock:
                _state["progress"] = f"Starting ComfyUI... {waited}s" + (f" | {last}" if last else "")
            time.sleep(2)
    except Exception as error:
        message = str(error)
        last = _last_lines(log)
        if last:
            message += f"\nLast lines of {log}:\n{last}"
        with _lock:
            _state.update(starting=False, progress="", failure=message)
