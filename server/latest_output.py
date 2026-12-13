"""One successful output bundle, outside Git history and native Studio outputs."""
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile
import threading
from zipfile import ZipFile, ZIP_DEFLATED

REPO = "sgoxel/CharacterStudio"
TAG = "latest-output"
LIMIT = 48 * 1024 * 1024
TOKEN = re.compile(r"gh[pousr]_[A-Za-z0-9]{25,}|AKIA[A-Z0-9]{16}|sk-(?:proj-)?[A-Za-z0-9_-]{28,}|-----BEGIN [A-Z ]*PRIVATE KEY-----")
DRIVE = re.compile(r"(?:(?<![A-Za-z0-9])[A-Za-z]:[\\/]+|\\\\[A-Za-z0-9._-]+\\)")
LOCK = threading.Lock()

def _clean(value, roots):
    if isinstance(value, str):
        for base, token in roots:
            value = re.sub(r"[\\/]+".join(re.escape(part) for part in base.split("/")),
                           lambda _: token, value, flags=re.I)
        # Machine-specific path values not covered by the portable roots are
        # intentionally omitted instead of exposing private filesystem paths.
        if DRIVE.search(value):
            return "__LOCAL_PATH_REQUIRED__"
        if TOKEN.search(value):
            raise ValueError("Workflow contains a possible credential; latest was not uploaded.")
        return value
    if isinstance(value, list):
        return [_clean(x, roots) for x in value]
    if isinstance(value, dict):
        return {k: _clean(v, roots) for k, v in value.items()}
    return value

def bundle(root, character, stage, outputs, workflow, *, comfy, master, finished):
    root=Path(root).resolve()
    character=Path(character).resolve(strict=True)
    if not character.is_relative_to(root/'output'):
        raise ValueError("Expected current Studio character output folder.")
    tag=f"Stage{stage:03d}"
    media=[]
    seen=set()
    for rows in outputs.values():
        for row in rows:
            relative=Path(row.get("file",""))
            if relative.is_absolute() or len(relative.parts) < 2 or relative.parts[0] != tag:
                continue
            ext=relative.suffix.lower()
            if ext not in {".glb",".png",".jpg",".jpeg",".webp"}:
                continue
            path=(character/relative).resolve(strict=True)
            if not path.is_relative_to(character/tag) or not path.is_file() or path in seen:
                continue
            seen.add(path);media.append((path,ext))
    if not media:
        return None
    # Limit archive size and copy only actual declared stage outputs, not
    # temporary node previews, inputs, other stages, or the character manifest.
    media.sort(key=lambda q:q[1]!=".glb")
    if sum(p.stat().st_size for p,_ in media)>LIMIT or len(media)>24:
        raise ValueError("Latest stage outputs exceed the public bundle limit.")
    comfy=Path(comfy)
    roots=[(comfy.as_posix(),"__COMFYUI_ROOT__"),(root.as_posix(),"__STUDIO_ROOT__")]
    clean=json.dumps(_clean(workflow,roots),ensure_ascii=False,indent=2).encode("utf-8")
    if TOKEN.search(clean.decode("utf-8")):
        raise ValueError("Workflow contains a possible credential; latest was not uploaded.")
    at=root/'output'/'latest';at.mkdir(parents=True,exist_ok=True)
    with LOCK, tempfile.TemporaryDirectory(dir=at) as scratch:
        tmp=Path(scratch)
        files=[]
        with ZipFile(tmp/'latest.zip','w',compression=ZIP_DEFLATED,compresslevel=3) as z:
            for i,(path,ext) in enumerate(media,1):
                name=f"{'model' if ext=='.glb' else 'preview'}-{i:02d}{ext}"
                content=path.read_bytes()
                files.append({"name":name,"sha256":hashlib.sha256(content).hexdigest(),"bytes":len(content)})
                z.writestr(name,content)
            z.writestr("latest-workflow.json",clean)
            z.writestr("latest.json",json.dumps(dict(stage_id=stage,master=Path(master).name,finished=finished,files=files,
                       workflow_sha256=hashlib.sha256(clean).hexdigest()),indent=2))
        (tmp/'latest-workflow.json').write_bytes(clean)
        os.replace(tmp/'latest.zip',at/'latest.zip')
        os.replace(tmp/'latest-workflow.json',at/'latest-workflow.json')
    return at

def publish(root, folder):
    config=Path(root)/'settings'/'latest_publish.json'
    if not config.is_file():
        return False
    data=json.loads(config.read_text(encoding="utf-8-sig"))
    if data!={"public_repo":REPO,"enabled":True}:
        return False
    # Fixed destination with the user's explicit opt-in. Never create a repo,
    # push a branch, or use another account/store if there is an auth failure.
    with LOCK:
        p=subprocess.run(["gh","release","upload",TAG,str(folder/'latest.zip'),
                          str(folder/'latest-workflow.json'),"--repo",REPO,"--clobber"],
                         capture_output=True,timeout=180,check=False)
        if p.returncode:
            raise RuntimeError("GitHub latest upload failed; local latest copy was retained.")
    return True
