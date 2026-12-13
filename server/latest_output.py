"""One successful output bundle, outside Git history and native Studio outputs."""
import hashlib
from io import BytesIO
import json
import math
import os
from pathlib import Path
import re
import struct
import subprocess
import tempfile
import threading
import zlib
from zipfile import ZipFile, ZIP_DEFLATED

REPO = "sgoxel/CharacterStudio"
TAG = "latest-output"
LIMIT = 48 * 1024 * 1024
REVIEW_LIMIT = 12 * 1024 * 1024
REVIEW_COUNT = 12
TOKEN = re.compile(r"gh[pousr]_[A-Za-z0-9]{25,}|github_pat_[A-Za-z0-9_]{20,}|AKIA[A-Z0-9]{16}|sk-(?:proj-)?[A-Za-z0-9_-]{28,}|-----BEGIN [A-Z ]*PRIVATE KEY-----")
DRIVE = re.compile(r"(?:(?<![A-Za-z0-9])[A-Za-z]:[\\/]+|\\\\[A-Za-z0-9._-]+\\)")
HASH = re.compile(r"[0-9a-f]{64}")
LOCK = threading.Lock()

# Publish only matching declared saver outputs, never arbitrary references, temp files or logs.
REVIEW_NODES = {
    "3026": {
        "OUTPUT : Automatic alignment analysis with reference points": "alignment-rulers",
        "OUTPUT : Reference and mesh alignment rulers with eye comparison": "alignment-rulers",
    },
    "6717": {"OUTPUT : Fitted outline on reference": "fitted-outline"},
    "6720": {"OUTPUT : Six reference views with fitted mesh outlines": "six-view-fitted-outlines"},
    "7602": {"OUTPUT : Face profile comparison": "face-profile-comparison"},
    "3016": {
        "OUTPUT : Eye-fitted front preview": "eye-fit-front",
        "OUTPUT : Fitted MPFB front paint preview": "fitted-front-paint",
    },
}
for id_, title in ((3181, "MPFB_Animated_Master_Review"),
                   (3186, "MPFB_PlayCanvas_Web_Review"),
                   (7103, "Generated_PlayCanvas_Web_Review")):
    for offset, view in enumerate(("Front", "Left65", "Back", "Right65")):
        REVIEW_NODES[str(id_ + offset)] = {
            f"OUTPUT : {view} {title}": f"{title.lower().replace('_', '-')}-{view.lower()}"
        }

PNG = b"\x89PNG\r\n\x1a\n"
# Fixed-format visual chunks; profiles, text, EXIF, timestamps and private chunks are not exported.
PNG_VISUAL = {b"IHDR", b"PLTE", b"IDAT", b"IEND", b"tRNS", b"gAMA", b"cHRM", b"sRGB", b"sBIT"}
PNG_FIXED = {b"IHDR": 13, b"IEND": 0, b"gAMA": 4, b"cHRM": 32, b"sRGB": 1}


def _clean(value, roots):
    if isinstance(value, str):
        for base, token in roots:
            value = re.sub(r"[\\/]+".join(re.escape(part) for part in base.split("/")),
                           lambda _: token, value, flags=re.I)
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


def _transcode(content, allowed):
    from PIL import Image, ImageCms, ImageOps
    try:
        with Image.open(BytesIO(content)) as source:
            if (source.format not in allowed or getattr(source, "n_frames", 1) != 1
                    or source.width * source.height > 32_000_000):
                raise ValueError("Unsupported public review image.")
            oriented = ImageOps.exif_transpose(source)
            rgba = oriented.convert("RGBA")
            profile = source.info.get("icc_profile")
            if profile:  # render colors into sRGB; do not publish the original profile metadata
                if not isinstance(profile, bytes) or len(profile) > 4 * 1024 * 1024:
                    raise ValueError("Invalid public review color profile.")
                color = oriented if oriented.mode in {"L", "RGB", "CMYK"} else oriented.convert("RGB")
                managed = ImageCms.profileToProfile(color, BytesIO(profile), ImageCms.createProfile("sRGB"),
                                                    outputMode="RGB")
                rgba = managed.convert("RGBA")
                rgba.putalpha(oriented.convert("RGBA").getchannel("A"))
            pixels = Image.frombytes("RGBA", rgba.size, rgba.tobytes())
            buff = BytesIO()
            pixels.save(buff, format="PNG")
            return buff.getvalue()
    except (Image.DecompressionBombError, ImageCms.PyCMSError):
        raise ValueError("Public review image could not be normalized safely.") from None


def _image(content, ext):
    """Return metadata-free publishable image bytes, preserving unprofiled PNG pixel chunks."""
    if ext != ".png":
        content = _transcode(content, {"JPEG", "WEBP"})
    if not content.startswith(PNG):
        raise ValueError("Invalid public review PNG signature.")
    view, chunks, end, has_data, icc = memoryview(content), [PNG], 8, False, False
    while end + 12 <= len(view):
        start = end
        size, kind = struct.unpack_from(">I4s", view, start)
        end = start + 12 + size
        if end > len(view) or ((start == 8) != (kind == b"IHDR")):
            break
        if kind in PNG_VISUAL:
            if kind in PNG_FIXED and size != PNG_FIXED[kind]:
                break
            if kind in {b"PLTE", b"tRNS", b"sBIT"} and size > {
                    b"PLTE": 768, b"tRNS": 256, b"sBIT": 5}[kind]:
                break
            if zlib.crc32(view[start + 4:end - 4]) != struct.unpack_from(">I", view, end - 4)[0]:
                break
            chunks.append(view[start:end])
        elif kind[:1].isupper():  # unknown critical chunk: never publish an invalid partial image
            break
        if kind == b"iCCP":
            icc = True
        if kind == b"IDAT":
            has_data = True
        if kind == b"IEND" and has_data:
            # ICC carries private profile names or text; preserve its visual effect instead of the metadata.
            return _transcode(content, {"PNG"}) if icc else b"".join(chunks)
    raise ValueError("Invalid or incomplete public review PNG.")


def _safe_file(character, stage, file, allowed):
    if not isinstance(file, str):
        return None
    tag = f"Stage{stage:03d}"
    relative = Path(file)
    if relative.is_absolute() or len(relative.parts) < 2 or relative.parts[0] != tag or ".." in relative.parts:
        return None
    parent = (character / tag).resolve()
    path = (character / relative).resolve()
    if not parent.is_relative_to(character) or not path.is_relative_to(parent):
        return None
    return path if path.is_file() and path.suffix.lower() in allowed else None


def _n(value):
    return round(value, 7) if type(value) in {int, float} and -1e10 < value < 1e10 and math.isfinite(value) else None


def _numbers(data, keys):
    if not isinstance(data, dict):
        return {}
    result = {}
    for key in keys:
        v = data.get(key)
        if type(v) is bool:
            result[key] = v
        elif _n(v) is not None:
            result[key] = _n(v)
        elif isinstance(v, list) and len(v) <= 4 and all(_n(x) is not None for x in v):
            result[key] = [_n(x) for x in v]
    return result


def _read_glb(path):
    if not path:
        return {}
    with path.open("rb") as fh:
        header = fh.read(20)
        if len(header) != 20:
            return {}
        magic, version, _, size, kind = struct.unpack("<4sIII4s", header)
        if (magic, version, kind) != (b"glTF", 2, b"JSON") or size > 4 * 1024 * 1024:
            return {}
        doc = json.loads(fh.read(size))
    return doc if isinstance(doc, dict) else {}


def _validate_glb(content):
    # Keep native extras intact for review, but withhold the release on a raw metadata leak.
    if len(content) < 20:
        raise ValueError("Invalid public model.")
    magic, version, _, size, kind = struct.unpack_from("<4sIII4s", content)
    if (magic, version, kind) != (b"glTF", 2, b"JSON") or not 0 < size <= min(len(content) - 20, 8 * 1024 * 1024):
        raise ValueError("Invalid or oversized public model metadata.")
    pending = [json.loads(content[20:20 + size])]
    while pending:
        v = pending.pop()
        if isinstance(v, dict):
            if any(key in v and v[key] for key in ("prompt", "inputsUsed", "samplerSeeds", "workflow", "raw_log")):
                raise ValueError("Public model metadata contains a private execution field.")
            pending.extend(v)
            pending.extend(v.values())
        elif isinstance(v, list):
            pending.extend(v)
        elif isinstance(v, str) and (DRIVE.search(v) or TOKEN.search(v) or v.lower().startswith("file:") or
                                    re.search(r"(?<![A-Za-z0-9_/])/(?:Users|home|tmp|mnt|workspace|private|root)/", v)):
            raise ValueError("Public model metadata contains a local path or possible credential.")


def _fit_metrics(path):
    """Copy only fixed keys and validated scalar/enum values from the native Stage 26 receipt."""
    profile = (_read_glb(path).get("extras") or {}).get("cs_mpfb_body_profile") or {}
    if not isinstance(profile, dict):
        return {}
    result = {}
    op = profile.get("operation")
    if op in ("auto", "manual"):
        result["operation"] = op
    applied = profile.get("applied") or {}
    if isinstance(applied, dict):
        params = {}
        for name, field in {
            "cup_size": "phenotype/cupsize", "firmness": "phenotype/firmness",
            "chest_lift_mm": "surface/chest_rigid_lift_mm", "upper_chest_depth_mm": "surface/upper_chest_depth_mm",
            "ribcage_lift_mm": "surface/ribcage_lift_mm",
        }.items():
            v = applied.get(field)
            if isinstance(v, dict) and _n(v.get("value")) is not None:
                params[name] = _n(v["value"])
        if params:
            result["applied"] = params
    chest = profile.get("chest_alignment")
    if isinstance(chest, dict):
        values = _numbers(chest, ("lift_mm", "upper_depth_mm", "ribcage_lift_mm", "baseline_rmse_px",
                                  "heldout_rmse_px", "upper_slope_variation_px", "triangles", "folded_triangles",
                                  "affected_vertices", "apex_lift_mm"))
        if chest.get("status") in ("manual", "applied", "retained"):
            values["status"] = chest["status"]
        if chest.get("field_version") == "smooth_core_v2":
            values["field_version"] = chest["field_version"]
        if values:
            result["chest_alignment"] = values
    mirror = _numbers(profile.get("directional_body_mirror"), ("triangles", "flipped", "collapsed", "crossed",
                      "mirrored_vertices", "seam_vertices", "head_or_source_vertices_moved", "uv_and_indices_preserved"))
    if mirror:
        result["directional_body_mirror"] = mirror
    analysis = profile.get("alignment_analysis")
    if isinstance(analysis, dict):
        a = _numbers(analysis, ("workflow_revision", "ruler_interval_px", "display_tolerance_px"))
        for key in ("previous_glb_sha256", "current_native_geometry_sha256"):
            v = analysis.get(key)
            if isinstance(v, str) and HASH.fullmatch(v):
                a[key] = v
        if analysis.get("protocol") in ("marked_orthographic_v1", "marked_orthographic_v2"):
            a["protocol"] = analysis["protocol"]
        if analysis.get("unit") == "px at 1024 x 1024":
            a["unit"] = analysis["unit"]
        if analysis.get("origin") == "top-left":
            a["origin"] = analysis["origin"]
        if a:
            result["alignment_analysis"] = a
    return result


def review_record(character, stage, outputs, prompt, *, seconds, attempts, check=None):
    """Capture this successful stage's metrics and provenance, using only declared outputs."""
    character = Path(character).resolve()
    summary = {"stage_id": stage, "status": "done", "duration_seconds": _n(seconds),
               "attempts": _n(attempts), "checks": _numbers(check, ("valid", "threshold")), "images": []}
    for node_key, rows in outputs.items():
        node = prompt.get(node_key) or {}
        title = (node.get("_meta") or {}).get("title")
        label = REVIEW_NODES.get(node_key, {}).get(title)
        if label and node.get("class_type") == "SaveImageAdvanced":
            for row in rows[:1]:
                summary["images"].append((label, row.get("file")))
    if stage == 26 and prompt.get("3023", {}).get("class_type") == "Save3DAdvanced":
        rows = outputs.get("3023") or []
        try:
            metrics = _fit_metrics(_safe_file(character, stage, rows[0].get("file"), {".glb"})) if rows else {}
        except (OSError, ValueError, AttributeError, TypeError):
            metrics = {}
        if metrics:
            summary["mpfb_fit"] = metrics
    return summary


def bundle(root, character, stage, outputs, workflow, *, comfy, master, finished, review=()):
    root = Path(root).resolve()
    character = Path(character).resolve(strict=True)
    if not character.is_relative_to(root / "output"):
        raise ValueError("Expected current Studio character output folder.")
    media, seen = [], set()
    for rows in outputs.values():
        for row in rows:
            path = _safe_file(character, stage, row.get("file"), {".glb", ".png", ".jpg", ".jpeg", ".webp"})
            if path and path not in seen:
                seen.add(path)
                media.append(path)
    if not media:
        return None
    media.sort(key=lambda q: q.suffix.lower() != ".glb")
    if sum(p.stat().st_size for p in media) > LIMIT or len(media) > 24:
        raise ValueError("Latest stage outputs exceed the public bundle limit.")
    comfy = Path(comfy)
    roots = [(comfy.as_posix(), "__COMFYUI_ROOT__"), (root.as_posix(), "__STUDIO_ROOT__")]
    clean = json.dumps(_clean(workflow, roots), ensure_ascii=False, indent=2).encode("utf-8")
    if TOKEN.search(clean.decode("utf-8")):
        raise ValueError("Workflow contains a possible credential; latest was not uploaded.")
    at = root / "output" / "latest"
    at.mkdir(parents=True, exist_ok=True)
    with LOCK, tempfile.TemporaryDirectory(dir=at) as scratch:
        tmp = Path(scratch)
        files, release_names = [], {}
        review_total = output_total = review_count = 0
        summaries = []
        with ZipFile(tmp / "latest.zip", "w", compression=ZIP_DEFLATED, compresslevel=3) as z:
            def add(name, content):
                files.append({"name": name, "sha256": hashlib.sha256(content).hexdigest(), "bytes": len(content)})
                z.writestr(name, content)

            for i, path in enumerate(media, 1):
                model = path.suffix.lower() == ".glb"
                name = f"{'model' if model else 'preview'}-{i:02d}{'.glb' if model else '.png'}"
                content = path.read_bytes()
                if model:
                    _validate_glb(content)
                else:
                    content = _image(content, path.suffix.lower())
                output_total += len(content)
                if output_total > LIMIT:
                    raise ValueError("Sanitized latest stage outputs exceed the public bundle limit.")
                add(name, content)
                if not model:
                    release_names[path] = name

            # Most recent completed stages get priority. Reuse already sanitized same-stage images.
            for record in reversed(review):
                review_stage = record["stage_id"]
                summary = {k: v for k, v in record.items() if k != "images"}
                summary["images"] = []
                omitted = 0
                for label, relative in record["images"]:
                    path = _safe_file(character, review_stage, relative, {".png", ".jpg", ".jpeg", ".webp"})
                    name = release_names.get(path)
                    if name:
                        summary["images"].append({"kind": label, "name": name})
                        continue
                    if path is None or path.stat().st_size > REVIEW_LIMIT or review_count >= REVIEW_COUNT:
                        omitted += 1
                        continue
                    try:
                        content = _image(path.read_bytes(), path.suffix.lower())
                    except (OSError, ValueError):
                        omitted += 1
                        continue
                    if review_total + len(content) > REVIEW_LIMIT:
                        omitted += 1
                        continue
                    name = f"review/Stage{review_stage:03d}-{label}.png"
                    review_count += 1
                    review_total += len(content)
                    add(name, content)
                    release_names[path] = name
                    summary["images"].append({"kind": label, "name": name})
                if omitted:
                    summary["images_omitted"] = omitted
                summaries.append(summary)

            summary = json.dumps({"format": 1, "scope": "latest successful run", "final_stage_id": stage,
                                  "finished": finished, "stages": list(reversed(summaries))},
                                 indent=2, allow_nan=False).encode("utf-8")
            add("latest-review.json", summary)
            z.writestr("latest-workflow.json", clean)
            z.writestr("latest.json", json.dumps(dict(stage_id=stage, master=Path(master).name, finished=finished,
                       files=files, workflow_sha256=hashlib.sha256(clean).hexdigest()), indent=2))
        (tmp / "latest-workflow.json").write_bytes(clean)
        (tmp / "latest-review.json").write_bytes(summary)
        for filename in ("latest.zip", "latest-workflow.json", "latest-review.json"):
            os.replace(tmp / filename, at / filename)
    return at


def publish(root, folder):
    config = Path(root) / "settings" / "latest_publish.json"
    if not config.is_file():
        return False
    data = json.loads(config.read_text(encoding="utf-8-sig"))
    if data != {"public_repo": REPO, "enabled": True}:
        return False
    # Fixed explicitly opted-in destination; never upload source logs or filenames.
    with LOCK:
        p = subprocess.run(["gh", "release", "upload", TAG, str(folder / "latest.zip"),
                            str(folder / "latest-workflow.json"), str(folder / "latest-review.json"),
                            "--repo", REPO, "--clobber"], capture_output=True, timeout=180, check=False)
        if p.returncode:
            raise RuntimeError("GitHub latest upload failed; local latest copy was retained.")
    return True