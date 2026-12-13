"""Run ComfyUI in this visible console window and keep a copy of its output for the Studio.

Usage: python comfy_console.py <log file> <ComfyUI command...>
Everything ComfyUI prints appears here as usual (colours, progress bars) and is also written
to the log file, which the Studio reads for its progress line and freeze check.
Closing this window stops ComfyUI, like the normal ComfyUI terminal.
"""
import os
import subprocess
import sys

def disable_quick_edit():
    """Prevent mouse selection from suspending this console's output drain.

    stdin is DEVNULL, so use the real console input buffer rather than stdin.
    Preserve all other input modes, including normal Ctrl+C handling.
    """
    if os.name != 'nt':
        return False
    try:
        import ctypes
        from ctypes import wintypes
        import msvcrt

        kernel32 = ctypes.WinDLL('kernel32', use_last_error=True)
        kernel32.GetConsoleMode.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD)]
        kernel32.GetConsoleMode.restype = wintypes.BOOL
        kernel32.SetConsoleMode.argtypes = [wintypes.HANDLE, wintypes.DWORD]
        kernel32.SetConsoleMode.restype = wintypes.BOOL
        with open('CONIN$', 'r') as keyboard:
            handle = wintypes.HANDLE(msvcrt.get_osfhandle(keyboard.fileno()))
            mode = wintypes.DWORD()
            if not kernel32.GetConsoleMode(handle, ctypes.byref(mode)):
                return False
            # Microsoft requires EXTENDED_FLAGS when changing QUICK_EDIT_MODE.
            return bool(kernel32.SetConsoleMode(handle, (mode.value | 0x0080) & ~0x0040))
    except (OSError, ValueError):
        return False  # No console (e.g. redirected launch); continue normal startup.


log, command = sys.argv[1], sys.argv[2:]
os.system('chcp 65001 >nul & title ComfyUI')  # UTF-8 text; also switches the console to ANSI colour mode
disable_quick_edit()
# Write to this window itself: stdout may be inherited from the Studio (redirected to its log file).
try:
    out_stream = open('CONOUT$', 'wb', buffering=0)
except OSError:
    out_stream = sys.stdout.buffer
try:  # colours: let the window interpret ComfyUI's ANSI colour codes
    import ctypes, msvcrt
    handle, mode = msvcrt.get_osfhandle(out_stream.fileno()), ctypes.c_uint32()
    if ctypes.windll.kernel32.GetConsoleMode(handle, ctypes.byref(mode)):
        ctypes.windll.kernel32.SetConsoleMode(handle, mode.value | 0x0001 | 0x0004)  # processed output + virtual terminal
except Exception:
    pass
with open(log, 'wb') as copy:
    process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                               env={**os.environ, 'PYTHONUNBUFFERED': '1'})
    while True:
        chunk = os.read(process.stdout.fileno(), 4096)  # chunks, so progress bars (\r) show live
        if not chunk:
            break
        out_stream.write(chunk)
        out_stream.flush()
        copy.write(chunk)
        copy.flush()
    code = process.wait()
    note = f'\r\n[ComfyUI exited with code {code}]\r\n'.encode()
    hint = b'Press Enter to close this window.\r\n'
    copy.write(note)
    out_stream.write(note + hint)
    out_stream.flush()
try:
    with open('CONIN$') as keyboard:  # stdin is not this window's keyboard either
        keyboard.readline()
except OSError:
    pass
