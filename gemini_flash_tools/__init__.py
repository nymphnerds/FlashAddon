bl_info = {
    "name": "Gemini Flash Tools",
    "author": "Nymphs3D",
    "version": (0, 1, 0),
    "blender": (4, 2, 0),
    "location": "View3D > Sidebar > Gemini Flash",
    "description": "Standalone Gemini Flash image generation and character part extraction addon",
    "category": "3D View",
}

import base64
import json
import mimetypes
import os
import queue
import re
import tempfile
import threading
import time
import textwrap
from urllib.error import HTTPError, URLError
from urllib.parse import urlparse
from urllib.request import Request, urlopen

import bpy
from bpy.props import (
    BoolProperty,
    CollectionProperty,
    EnumProperty,
    IntProperty,
    PointerProperty,
    StringProperty,
)


LOCAL_HOSTS = {"localhost", "127.0.0.1", "::1"}
OPENROUTER_API_ROOT = "https://openrouter.ai/api/v1"
LOCAL_IMAGEGEN_OUTPUT_DIRNAME = "gemini_flash_tools_outputs"
EVENT_QUEUE = queue.Queue()

GEMINI_MODEL_IDS = {
    "gemini_2_5_flash_image": "google/gemini-2.5-flash-image",
    "gemini_3_1_flash_image_preview": "google/gemini-3.1-flash-image-preview",
    "gemini_3_pro_image_preview": "google/gemini-3-pro-image-preview",
}

GEMINI_PLANNER_MODEL_IDS = {
    "gemini_2_5_flash": "google/gemini-2.5-flash",
    "gemini_3_1_pro_preview": "google/gemini-3.1-pro-preview",
}

GEMINI_IMAGE_SIZE_MODELS = {
    "google/gemini-3.1-flash-image-preview",
    "google/gemini-3-pro-image-preview",
}

DEFAULT_PART_EXTRACTION_GUIDANCE = (
    "Preserve the exact illustration style, proportions, color palette, material details, and scale relationship from the reference image. "
    "Preserve the character's inferred body type and silhouette proportions from the master image, including short, squat, stout, bulky, chibi, or stylized proportions when present. "
    "Do not replace the character with a generic slim adult anatomy template. "
    "Match the same line weight, brush texture, paper texture, color softness, rendering flatness, and level of detail. "
    "Use the same media feel as the source image on a simple plain background. "
    "Do not convert the result into a 3D render, product render, glossy material render, realistic render, toy render, or studio product photo. "
    "Do not include unrelated body parts, heads, mannequins, labels, extra objects, scenery, or shadows."
)

GEMINI_IMAGE_ASSET_GUARDRAIL = (
    "Gemini image asset constraints: create an isolated asset/reference image only. "
    "Use a pure white or flat paper-white empty background. Do not generate scenery, landscapes, rooms, studio sets, "
    "floor planes, horizon lines, gradient backdrops, decorative frames, cast-shadow drama, text, labels, captions, "
    "watermarks, extra subjects, or unrelated props. Keep the subject fully visible, centered, uncluttered, and suitable for 3D modeling reference."
)


def _touch_ui():
    manager = getattr(bpy.context, "window_manager", None)
    if manager is None:
        return
    for window in manager.windows:
        for area in window.screen.areas:
            area.tag_redraw()


def _active_state(scene_name):
    scene = bpy.data.scenes.get(scene_name)
    if scene is None:
        return None
    return getattr(scene, "gemini_flash_state", None)


def _schedule_event_loop():
    if not bpy.app.timers.is_registered(_event_timer):
        bpy.app.timers.register(_event_timer, first_interval=0.1)


def _event_timer():
    processed = False
    while True:
        try:
            scene_name, payload = EVENT_QUEUE.get_nowait()
        except queue.Empty:
            break
        state = _active_state(scene_name)
        if state is not None:
            for key, value in payload.items():
                setattr(state, key, value)
            if "part_extraction_plan_json" in payload:
                _sync_part_extraction_items_from_plan(state)
        processed = True
    if processed:
        _touch_ui()
    return 0.1 if not EVENT_QUEUE.empty() else None


def _emit_status(scene_name, **changes):
    EVENT_QUEUE.put((scene_name, changes))
    _schedule_event_loop()


def _normalize_api_root(raw_value):
    value = (raw_value or "").strip()
    if not value:
        raise RuntimeError("API URL is required.")
    return value.rstrip("/")


def _online_access_enabled():
    value = getattr(bpy.app, "online_access", None)
    if value is not None:
        return bool(value)
    return True


def _require_network_access(api_root):
    parsed = urlparse(api_root)
    hostname = (parsed.hostname or "").strip().lower()
    if hostname and hostname not in LOCAL_HOSTS and not _online_access_enabled():
        raise RuntimeError("Enable Blender online access before using a remote API URL.")


def _http_error_detail_from_body(raw_body):
    detail = raw_body.decode("utf-8", errors="replace").strip()
    if not detail:
        return ""
    try:
        payload = json.loads(detail)
    except Exception:
        return detail
    if isinstance(payload, dict):
        extracted = payload.get("detail") or payload.get("message") or payload.get("error")
        if extracted:
            return str(extracted)
    return detail


def _http_call(method, url, payload=None, timeout=10, headers=None):
    body = None
    request_headers = dict(headers or {})
    if payload is not None:
        body = json.dumps(payload).encode("utf-8")
        request_headers.setdefault("Content-Type", "application/json")
    request = Request(url=url, data=body, headers=request_headers, method=method)
    try:
        with urlopen(request, timeout=timeout) as response:
            return response.status, response.headers.get("Content-Type", ""), response.read()
    except HTTPError as exc:
        detail = _http_error_detail_from_body(exc.read())
        raise RuntimeError(f"HTTP {exc.code}: {detail or exc.reason}") from exc
    except URLError as exc:
        parsed = urlparse(url)
        host = parsed.hostname or "unknown-host"
        port = parsed.port
        target = f"{host}:{port}" if port else host
        if host in LOCAL_HOSTS:
            raise RuntimeError(f"Could not reach local server at {target}.") from exc
        raise RuntimeError(f"Network error reaching {target}: {exc.reason}") from exc


def _addon_config_dir():
    return bpy.utils.user_resource("CONFIG", path="gemini_flash_tools", create=True)


def _openrouter_config_path():
    return os.path.join(_addon_config_dir(), "openrouter.json")


def _load_openrouter_api_key():
    path = _openrouter_config_path()
    try:
        with open(path, "r", encoding="utf-8") as handle:
            payload = json.load(handle)
    except Exception:
        return ""
    value = payload.get("openrouter_api_key") if isinstance(payload, dict) else ""
    return str(value or "").strip()


def _save_openrouter_api_key(value):
    path = _openrouter_config_path()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    payload = {"openrouter_api_key": (value or "").strip()}
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
        handle.write("\n")


def _on_openrouter_api_key_changed(self, context):
    try:
        _save_openrouter_api_key(getattr(self, "openrouter_api_key", ""))
    except Exception:
        pass


def _ensure_openrouter_api_key_loaded(state):
    if (getattr(state, "openrouter_api_key", "") or "").strip():
        return
    loaded = _load_openrouter_api_key()
    if loaded:
        state.openrouter_api_key = loaded


def _resolve_file_path(raw_path):
    path = (raw_path or "").strip()
    if not path:
        return ""
    if path.startswith("//"):
        blend_dir = os.path.dirname(bpy.data.filepath)
        if blend_dir:
            path = os.path.join(blend_dir, path[2:])
    return bpy.path.abspath(path)


def _sanitize_name_fragment(value, fallback="result"):
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "-", (value or "").strip()).strip("-._")
    return cleaned[:48] or fallback


def _path_leaf(raw_path):
    value = (raw_path or "").strip()
    if not value:
        return ""
    return os.path.basename(value.rstrip("/\\"))


def _imagegen_output_dir():
    path = os.path.join(tempfile.gettempdir(), LOCAL_IMAGEGEN_OUTPUT_DIRNAME)
    os.makedirs(path, exist_ok=True)
    return path


def _imagegen_output_path(provider="image", suffix=".png"):
    stamp = time.strftime("%Y%m%d-%H%M%S")
    stem = _sanitize_name_fragment(provider, fallback="image")
    suffix = suffix if str(suffix or "").startswith(".") else f".{suffix or 'png'}"
    candidate = os.path.join(_imagegen_output_dir(), f"{stamp}-{stem}{suffix}")
    if not os.path.exists(candidate):
        return candidate
    return os.path.join(_imagegen_output_dir(), f"{stamp}-{stem}-{int(time.time() * 1000) % 100000}{suffix}")


def _current_imagegen_folder(state):
    folder_path = (getattr(state, "imagegen_output_dir", "") or "").strip()
    if folder_path:
        return folder_path
    output_path = (getattr(state, "imagegen_output_path", "") or "").strip()
    if output_path:
        return os.path.dirname(output_path)
    return _imagegen_output_dir()


def _clear_folder_contents(folder_path):
    if not folder_path:
        return
    if not os.path.isdir(folder_path):
        return
    for name in os.listdir(folder_path):
        path = os.path.join(folder_path, name)
        if os.path.isfile(path):
            os.remove(path)


def _wrap_panel_text(text, width=44, max_lines=4):
    if not text:
        return []
    wrapped_lines = []
    for raw_line in text.strip().splitlines() or [""]:
        wrapped_lines.extend(
            textwrap.wrap(
                raw_line,
                width=width,
                break_long_words=False,
                break_on_hyphens=False,
            ) or [""]
        )
    if len(wrapped_lines) > max_lines:
        wrapped_lines = wrapped_lines[:max_lines]
        last = wrapped_lines[-1]
        max_last = max(1, width - 3)
        wrapped_lines[-1] = (last[:max_last] + "...") if len(last) > max_last else (last + "...")
    return wrapped_lines


def _draw_wrapped_lines(layout, text, *, prefix="", width=44, max_lines=4):
    if not (text or "").strip():
        return
    wrapped = _wrap_panel_text(text, width=width, max_lines=max_lines)
    for index, line in enumerate(wrapped):
        if index == 0 and prefix:
            layout.label(text=f"{prefix}{line}")
        else:
            layout.label(text=line)


def _gemini_model_id(state_or_snapshot):
    if isinstance(state_or_snapshot, dict):
        raw_value = (state_or_snapshot.get("gemini_model") or "").strip()
    else:
        raw_value = (getattr(state_or_snapshot, "gemini_model", "") or "").strip()
    return GEMINI_MODEL_IDS.get(raw_value, raw_value or GEMINI_MODEL_IDS["gemini_2_5_flash_image"])


def _gemini_model_label(model_id):
    if model_id == "google/gemini-2.5-flash-image":
        return "Gemini 2.5 Flash Image"
    if model_id == "google/gemini-3.1-flash-image-preview":
        return "Gemini 3.1 Flash Image"
    if model_id == "google/gemini-3-pro-image-preview":
        return "Gemini 3 Pro Image"
    return _path_leaf(model_id) or model_id


def _part_planner_model_id(state):
    raw_value = (getattr(state, "part_planner_model", "") or "").strip()
    return GEMINI_PLANNER_MODEL_IDS.get(raw_value, raw_value or GEMINI_PLANNER_MODEL_IDS["gemini_2_5_flash"])


def _part_planner_model_label(model_id):
    if model_id == "google/gemini-2.5-flash":
        return "Gemini 2.5 Flash"
    if model_id == "google/gemini-3.1-pro-preview":
        return "Gemini 3.1 Pro"
    return _path_leaf(model_id) or model_id


def _gemini_image_suffix(mime_type):
    value = (mime_type or "").lower()
    if "jpeg" in value or "jpg" in value:
        return ".jpg"
    if "webp" in value:
        return ".webp"
    return ".png"


def _gemini_safe_response_for_metadata(detail):
    safe_detail = json.loads(json.dumps(detail))
    for choice in safe_detail.get("choices", []) or []:
        message = choice.get("message") or {}
        for image in message.get("images", []) or []:
            image_url = image.get("image_url") or image.get("imageUrl") or {}
            if isinstance(image_url, dict) and image_url.get("url"):
                image_url["url"] = "<omitted>"
    return safe_detail


def _decode_image_data_url(data_url):
    value = (data_url or "").strip()
    if not value:
        raise RuntimeError("OpenRouter returned an empty image URL.")
    mime_type = "image/png"
    encoded = value
    if value.startswith("data:"):
        header, separator, encoded = value.partition(",")
        if not separator:
            raise RuntimeError("OpenRouter returned a malformed image data URL.")
        mime_type = header[5:].split(";", 1)[0] or mime_type
    try:
        return mime_type, base64.b64decode(encoded)
    except Exception as exc:
        raise RuntimeError("OpenRouter returned image data that could not be decoded.") from exc


def _gemini_guide_image_data_url(raw_path):
    path = _resolve_file_path(raw_path)
    if not path:
        return "", ""
    if not os.path.exists(path):
        raise RuntimeError(f"Missing guide image: {raw_path}")
    mime_type, _encoding = mimetypes.guess_type(path)
    mime_type = mime_type or "image/png"
    with open(path, "rb") as handle:
        encoded = base64.b64encode(handle.read()).decode("utf-8")
    return path, f"data:{mime_type};base64,{encoded}"


def _gemini_api_key(state):
    _ensure_openrouter_api_key_loaded(state)
    value = (getattr(state, "openrouter_api_key", "") or os.environ.get("OPENROUTER_API_KEY") or "").strip()
    if value:
        return value
    raise RuntimeError("Enter an OpenRouter API key or set OPENROUTER_API_KEY before using Gemini.")


def _gemini_snapshot(state):
    model_id = _gemini_model_id(state)
    snapshot = {
        "api_key": _gemini_api_key(state),
        "model_id": model_id,
        "model_label": _gemini_model_label(model_id),
        "aspect_ratio": (getattr(state, "gemini_aspect_ratio", "1:1") or "1:1").strip(),
        "image_size": (getattr(state, "gemini_image_size", "1K") or "1K").strip(),
    }
    if model_id not in GEMINI_IMAGE_SIZE_MODELS:
        snapshot["image_size"] = ""
    if bool(getattr(state, "gemini_use_guide_image", False)):
        guide_path, guide_data_url = _gemini_guide_image_data_url(getattr(state, "gemini_guide_image_path", ""))
        snapshot["guide_image_path"] = guide_path
        snapshot["guide_image_data_url"] = guide_data_url
    else:
        snapshot["guide_image_path"] = ""
        snapshot["guide_image_data_url"] = ""
    return snapshot


def _part_extraction_snapshot(state, source_image_path):
    snapshot = _gemini_snapshot(state)
    guide_path, guide_data_url = _gemini_guide_image_data_url(source_image_path)
    snapshot["guide_image_path"] = guide_path
    snapshot["guide_image_data_url"] = guide_data_url
    snapshot["part_planner_model"] = _part_planner_model_id(state)
    snapshot["part_planner_label"] = _part_planner_model_label(snapshot["part_planner_model"])
    snapshot["part_extraction_guidance"] = _strip_part_guidance_markers(
        (getattr(state, "part_extraction_guidance", "") or "").strip()
    )
    snapshot["part_extraction_style"] = (getattr(state, "image_style", "") or "").strip() if bool(getattr(state, "part_extraction_style_lock", True)) else ""
    snapshot["part_extraction_max_parts"] = max(1, int(getattr(state, "part_extraction_max_parts", 8)))
    snapshot["part_base_include_face"] = bool(getattr(state, "part_base_include_face", False))
    snapshot["part_base_include_eyes"] = bool(getattr(state, "part_base_include_face", False)) and bool(
        getattr(state, "part_base_include_eyes", False)
    )
    snapshot["part_include_eye_part"] = bool(getattr(state, "part_include_eye_part", False))
    return snapshot


def _resolved_imagegen_prompt(state):
    prompt = (getattr(state, "image_prompt", "") or "").strip()
    if prompt and GEMINI_IMAGE_ASSET_GUARDRAIL not in prompt:
        prompt = f"{prompt}\n\n{GEMINI_IMAGE_ASSET_GUARDRAIL}"
    return prompt


def _openrouter_text_from_image(api_key, model_id, image_data_url, prompt, *, timeout=1800):
    prompt = (prompt or "").strip()
    if not prompt:
        raise RuntimeError("Enter a planning prompt first.")
    payload = {
        "model": model_id,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {"type": "image_url", "image_url": {"url": image_data_url}},
                ],
            }
        ],
        "response_format": {"type": "json_object"},
        "temperature": 0.1,
        "stream": False,
    }
    headers = {"Authorization": f"Bearer {api_key}"}
    try:
        _, _, body = _http_call(
            "POST",
            f"{OPENROUTER_API_ROOT}/chat/completions",
            payload=payload,
            headers=headers,
            timeout=timeout,
        )
    except RuntimeError as exc:
        if "response_format" not in str(exc).lower():
            raise
        payload.pop("response_format", None)
        _, _, body = _http_call(
            "POST",
            f"{OPENROUTER_API_ROOT}/chat/completions",
            payload=payload,
            headers=headers,
            timeout=timeout,
        )
    try:
        detail = json.loads(body.decode("utf-8"))
    except Exception as exc:
        raise RuntimeError("OpenRouter returned invalid JSON.") from exc
    text_parts = []
    for choice in detail.get("choices", []) or []:
        message = choice.get("message") or {}
        content = message.get("content")
        if isinstance(content, str):
            text_parts.append(content.strip())
        elif isinstance(content, list):
            for item in content:
                if isinstance(item, dict) and item.get("type") == "text":
                    text_parts.append(str(item.get("text") or "").strip())
    text = "\n".join(part for part in text_parts if part).strip()
    if not text:
        raise RuntimeError("Planner did not return text.")
    return text, detail


def _gemini_request_image(snapshot, prompt, output_label):
    prompt = (prompt or "").strip()
    if not prompt:
        raise RuntimeError("Enter an image-generation prompt first.")
    model_id = snapshot["model_id"]
    image_config = {"aspect_ratio": snapshot.get("aspect_ratio") or "1:1"}
    if model_id in GEMINI_IMAGE_SIZE_MODELS and snapshot.get("image_size"):
        image_config["image_size"] = snapshot["image_size"]
    message_content = prompt
    if snapshot.get("guide_image_data_url"):
        message_content = [
            {"type": "text", "text": prompt},
            {"type": "image_url", "imageUrl": {"url": snapshot["guide_image_data_url"]}},
        ]
    payload = {
        "model": model_id,
        "messages": [{"role": "user", "content": message_content}],
        "modalities": ["image", "text"],
        "stream": False,
        "image_config": image_config,
    }
    headers = {"Authorization": f"Bearer {snapshot['api_key']}"}
    _, _, body = _http_call(
        "POST",
        f"{OPENROUTER_API_ROOT}/chat/completions",
        payload=payload,
        headers=headers,
        timeout=1800,
    )
    try:
        detail = json.loads(body.decode("utf-8"))
    except Exception as exc:
        raise RuntimeError("Gemini returned invalid JSON.") from exc
    text_parts = []
    image_urls = []
    finish_reasons = []
    native_finish_reasons = []
    for choice in detail.get("choices", []) or []:
        finish_reason = (choice.get("finish_reason") or "").strip()
        native_finish_reason = (choice.get("native_finish_reason") or "").strip()
        if finish_reason:
            finish_reasons.append(finish_reason)
        if native_finish_reason:
            native_finish_reasons.append(native_finish_reason)
        message = choice.get("message") or {}
        if message.get("content"):
            text_parts.append(str(message["content"]).strip())
        for image in message.get("images", []) or []:
            image_url = image.get("image_url") or image.get("imageUrl") or {}
            if isinstance(image_url, dict) and image_url.get("url"):
                image_urls.append(image_url["url"])
    if not image_urls:
        reason = (detail.get("error") or {}).get("message", "")
        message = "Gemini Flash did not return an image."
        if reason:
            message += f" {reason}"
        if native_finish_reasons:
            message += f" Provider finish reason: {', '.join(dict.fromkeys(native_finish_reasons))}."
        elif finish_reasons:
            message += f" Finish reason: {', '.join(dict.fromkeys(finish_reasons))}."
        if text_parts:
            message += f" Response: {' '.join(text_parts)[:500]}"
        raise RuntimeError(message)
    saved_outputs = []
    total_images = len(image_urls)
    for image_index, image_url in enumerate(image_urls, start=1):
        mime_type, image_bytes = _decode_image_data_url(image_url)
        item_label = output_label if total_images == 1 else f"{output_label}-{image_index}"
        output_path = _imagegen_output_path(item_label, _gemini_image_suffix(mime_type))
        with open(output_path, "wb") as handle:
            handle.write(image_bytes)
        metadata = {
            "provider": "gemini",
            "model": model_id,
            "prompt": prompt,
            "aspect_ratio": snapshot.get("aspect_ratio") or "1:1",
            "image_size": snapshot.get("image_size") or "",
            "guide_image_path": snapshot.get("guide_image_path") or "",
            "mime_type": mime_type,
            "image_index": image_index,
            "image_count": total_images,
            "text": [part for part in text_parts if part],
            "response": _gemini_safe_response_for_metadata(detail),
        }
        metadata_path = os.path.splitext(output_path)[0] + ".json"
        with open(metadata_path, "w", encoding="utf-8") as handle:
            json.dump(metadata, handle, indent=2)
        saved_outputs.append((output_path, metadata_path))
    return saved_outputs


def _extract_json_payload(text):
    raw = (text or "").strip()
    if raw.startswith("```"):
        raw = re.sub(r"^```(?:json)?\s*", "", raw, flags=re.IGNORECASE).strip()
        raw = re.sub(r"\s*```$", "", raw).strip()
    try:
        return json.loads(raw)
    except Exception:
        start = raw.find("{")
        end = raw.rfind("}")
        if start >= 0 and end > start:
            return json.loads(raw[start:end + 1])
        raise


def _slugify_part_id(value, fallback):
    slug = re.sub(r"[^a-z0-9]+", "_", (value or "").strip().lower()).strip("_")
    return slug or fallback


def _normalized_bbox(value):
    if not isinstance(value, (list, tuple)) or len(value) != 4:
        return []
    normalized = []
    for item in value:
        try:
            normalized.append(max(0.0, min(1.0, float(item))))
        except Exception:
            return []
    return normalized


def _part_mentions_eye(part):
    identifier = " ".join(
        str(part.get(key) or "").strip().lower()
        for key in ("id", "display_name", "category", "extraction_prompt")
    )
    return bool(re.search(r"\b(?:eye|eyes|eyeball|eyeballs|iris|pupil)\b", identifier))


def _part_is_face_detail(part):
    category = (part.get("category") or "").strip().lower()
    identifier = " ".join(
        str(part.get(key) or "").strip().lower()
        for key in ("id", "display_name", "extraction_prompt")
    )
    if any(word in identifier for word in ("beard", "moustache", "mustache", "facial hair", "hair")):
        return False
    if category == "face_feature":
        return True
    return any(
        word in identifier
        for word in (" face ", "facial", "nose", "mouth", "lip", "eyebrow", "brow", "ear", "cheek", "jaw")
    )


def _forced_anatomy_base_part_payload(*, priority=1):
    return {
        "id": "anatomy_base",
        "display_name": "Anatomy Base",
        "category": "anatomy_base",
        "priority": int(priority or 1),
        "symmetry": False,
        "normalized_bbox": [],
        "extraction_prompt": (
            "Extract the anatomy base body only as a clean reusable base mesh reference. "
            "Infer it from the source character's silhouette and costume volume. "
            "Keep the source body type and proportions. "
            "Remove all clothing, hair, beard, accessories, weapons, props, and costume remnants."
        ),
    }


def _single_eye_part_payload(*, priority=2, normalized_bbox=None, symmetry=False):
    return {
        "id": "eyeball",
        "display_name": "Eyeball",
        "category": "face_feature",
        "priority": int(priority or 2),
        "symmetry": bool(symmetry),
        "normalized_bbox": _normalized_bbox(normalized_bbox or []),
        "extraction_prompt": (
            "Create exactly one isolated spherical eyeball asset inferred from the source character. "
            "Show only the eyeball itself: sclera, iris, pupil, cornea highlight, and painted surface detail. "
            "Match the source iris design, pupil treatment, sclera treatment, highlights, color, and rendering style. "
            "Do not include eyelids, eyelashes, skin, brow, eye socket, tear duct, face crop, head, or surrounding flesh. "
            "Center the single eyeball on a plain light background as a clean reusable 3D asset reference."
        ),
    }


def _normalize_part_plan(raw_plan, *, max_parts=8):
    if not isinstance(raw_plan, dict):
        raise RuntimeError("Planner JSON must be an object with a parts list.")
    raw_parts = raw_plan.get("parts")
    if not isinstance(raw_parts, list):
        raise RuntimeError("Planner JSON did not contain a parts list.")
    parts = []
    seen = set()
    for index, raw_part in enumerate(raw_parts, start=1):
        if not isinstance(raw_part, dict):
            continue
        display_name = str(raw_part.get("display_name") or raw_part.get("name") or "").strip()
        category = str(raw_part.get("category") or "part").strip().lower()
        fallback_id = f"part_{index:02d}"
        part_id = _slugify_part_id(raw_part.get("id") or display_name, fallback_id)
        if part_id in seen:
            part_id = f"{part_id}_{index:02d}"
        seen.add(part_id)
        if not display_name:
            display_name = part_id.replace("_", " ").title()
        extraction_prompt = str(raw_part.get("extraction_prompt") or raw_part.get("prompt") or "").strip()
        if not extraction_prompt:
            extraction_prompt = (
                f"Extract only the {display_name}. Remove all unrelated body parts, heads, mannequins, "
                "labels, extra objects, and background elements."
            )
        try:
            priority = int(raw_part.get("priority") or index)
        except Exception:
            priority = index
        parts.append(
            {
                "id": part_id,
                "display_name": display_name,
                "category": category,
                "priority": priority,
                "symmetry": bool(raw_part.get("symmetry", False)),
                "normalized_bbox": _normalized_bbox(raw_part.get("normalized_bbox")),
                "extraction_prompt": extraction_prompt,
            }
        )
    if not parts:
        raise RuntimeError("Planner did not identify any extractable parts.")
    parts.sort(key=lambda item: (item.get("priority", 999), item.get("id", "")))
    return {"parts": parts[: max(1, int(max_parts or 8))]}


def _part_plan_from_json_text(plan_json):
    try:
        return _normalize_part_plan(json.loads(plan_json or "{}"), max_parts=999)
    except Exception:
        return {"parts": []}


def _ensure_required_part_plan_entries(plan, snapshot):
    parts = list((plan or {}).get("parts") or [])
    parts = [part for part in parts if not _part_is_face_detail(part)]
    anatomy_parts = [
        part for part in parts
        if (part.get("category") or "").strip().lower() == "anatomy_base"
        or "anatomy" in " ".join(str(part.get(key) or "").lower() for key in ("id", "display_name"))
        or "base body" in " ".join(str(part.get(key) or "").lower() for key in ("id", "display_name", "extraction_prompt"))
    ]
    if anatomy_parts:
        best_base = min(anatomy_parts, key=lambda item: int(item.get("priority") or 999))
        forced_base = _forced_anatomy_base_part_payload(priority=best_base.get("priority") or 1)
        parts = [part for part in parts if part not in anatomy_parts]
        parts.append(forced_base)
    else:
        parts.append(_forced_anatomy_base_part_payload(priority=1))
    if snapshot.get("part_include_eye_part"):
        eye_parts = [part for part in parts if _part_mentions_eye(part)]
        if eye_parts:
            best_eye = min(eye_parts, key=lambda item: int(item.get("priority") or 999))
            parts = [part for part in parts if not _part_mentions_eye(part)]
            parts.append(
                _single_eye_part_payload(
                    priority=best_eye.get("priority") or 2,
                    normalized_bbox=best_eye.get("normalized_bbox") or [],
                    symmetry=best_eye.get("symmetry", False),
                )
            )
        else:
            parts.append(_single_eye_part_payload(priority=2))
    return _normalize_part_plan({"parts": parts}, max_parts=snapshot.get("part_extraction_max_parts", 8))


def _strip_part_guidance_markers(text):
    return (text or "").strip()


def _part_extraction_planning_prompt(
    guidance,
    *,
    base_include_face=False,
    base_include_eyes=False,
    include_eye_part=False,
):
    guidance = (guidance or DEFAULT_PART_EXTRACTION_GUIDANCE).strip()
    base_face_rule = (
        "- For anatomy_base, keep facial features on the base body and match the source character's face structure.\n"
        if base_include_face
        else "- For anatomy_base, keep the head feature-neutral with no finished face details, eyes, nose, mouth, or brows.\n"
    )
    base_eyes_rule = ""
    if base_include_face and base_include_eyes:
        base_eyes_rule = "- For anatomy_base, include finished eyes on the base body and match their placement, shape, and stylization to the source.\n"
    elif base_include_face:
        base_eyes_rule = "- For anatomy_base, keep the face but do not include finished eyes, eyeballs, pupils, lashes, or painted eye detail.\n"
    eye_part_rule = (
        "- Include one separate reusable Eyeball part with category face_feature. It must be exactly one isolated spherical eyeball asset only.\n"
        if include_eye_part
        else ""
    )
    return (
        "Look at the provided master character reference image and plan separate asset extractions for a 3D game asset workflow.\n\n"
        "Return JSON only. Do not include markdown fences or commentary.\n\n"
        "Schema:\n"
        "{\n"
        "  \"parts\": [\n"
        "    {\n"
        "      \"id\": \"short_stable_slug\",\n"
        "      \"display_name\": \"Human readable part name\",\n"
        "      \"category\": \"anatomy_base | hair | clothing | armor | accessory | weapon | prop | face_feature\",\n"
        "      \"priority\": 1,\n"
        "      \"normalized_bbox\": [0.0, 0.0, 1.0, 1.0],\n"
        "      \"extraction_prompt\": \"Specific instruction for isolating only this part from the master reference image\"\n"
        "    }\n"
        "  ]\n"
        "}\n\n"
        "Planning rules:\n"
        "- Include one anatomy_base part first when a body/base mesh reference is visible or inferable.\n"
        "- Include hair and facial hair as their own separate part.\n"
        "- Include each major garment, armor piece, weapon, carried prop, pouch, belt, or accessory that would matter for 3D asset creation.\n"
        "- Keep the list practical and cost-aware: prefer the most important 4 to 8 parts.\n"
        "- Use normalized_bbox values in x_min, y_min, x_max, y_max order, from 0 to 1.\n"
        f"{base_face_rule}"
        f"{base_eyes_rule}"
        f"{eye_part_rule}"
        f"\nGlobal extraction guidance to incorporate: {guidance}\n\n"
        "Critical output constraints:\n"
        "- Output valid JSON only.\n"
        "- No duplicate parts.\n"
        "- No combined multi-item parts."
    )


def _part_extraction_prompt(
    part,
    guidance,
    style_text="",
    *,
    base_include_face=False,
    base_include_eyes=False,
):
    display_name = part.get("display_name") or part.get("id") or "character part"
    extraction_prompt = (part.get("extraction_prompt") or "").strip()
    category = (part.get("category") or "").strip().lower()
    guidance = (guidance or DEFAULT_PART_EXTRACTION_GUIDANCE).strip()
    style_text = (style_text or "").strip()
    style_block = ""
    if style_text:
        style_block = (
            "\n\nStyle lock:\n"
            "The extracted part must match the master image's exact visual style. "
            f"Apply this style strongly: {style_text.rstrip().rstrip('.')}. "
            "Do not change the medium, linework, paint handling, or rendering style while isolating the item."
        )
    bbox = part.get("normalized_bbox") or []
    bbox_hint = f"\nEstimated source location normalized bbox: {bbox}." if bbox else ""
    critical_exclusions = [
        "Do not create a parts sheet, grid, lineup, collage, catalog page, or multi-item layout.",
        "Do not include labels, text, scenery, shadows, or unrelated objects.",
        "Do not reinterpret the item as a product render, 3D render, realistic render, or glossy studio object.",
    ]
    identifier = f"{part.get('id', '')} {display_name} {category}".lower()
    if category == "anatomy_base" or "anatomy" in identifier or "base body" in identifier:
        face_rule = (
            "Keep the face on the base body and match the source character's facial structure."
            if base_include_face
            else "Keep the head feature-neutral with no eyes, nose, mouth, brows, beard detail, or finished facial features."
        )
        eyes_rule = ""
        if base_include_face and base_include_eyes:
            eyes_rule = " Include finished eyes on the base body and match their placement, shape, and stylization to the source."
        elif base_include_face:
            eyes_rule = (
                " Keep the full face structure, nose, mouth, cheeks, jaw, and brow shape, but do not include finished eyes. "
                "Leave the eye area blank or unrendered with no visible eyeballs, irises, pupils, sclera, lashes, or painted eye detail."
            )
        extraction_prompt = (
            f"{extraction_prompt} "
            "This is the body/base mesh target only. Remove every costume, garment, cloak, robe, hood, hat, boot, belt, prop, staff, hair, beard, vine, and accessory. "
            "Output only the inferred smooth non-explicit body silhouette for the same character proportions. "
            f"{face_rule}{eyes_rule}"
        ).strip()
    if _part_mentions_eye(part):
        extraction_prompt = (
            "Create exactly one isolated spherical eyeball asset from the source character. "
            "Show only the eyeball itself: sclera, iris, pupil, cornea highlight, and subtle painted surface detail. "
            "Match the exact iris design, pupil treatment, sclera treatment, highlights, color, and rendering style from the source. "
            "Center the single eyeball on a plain light background as a clean reusable 3D asset reference."
        )
        critical_exclusions.extend(
            [
                "Show one single spherical eyeball only.",
                "Do not include both eyes.",
                "Do not include eyelids, eyelashes, skin, brow, eye socket, tear duct, surrounding flesh, makeup, or any anatomical tissue outside the eyeball.",
            ]
        )
    if not _part_mentions_eye(part):
        critical_exclusions.extend(
            [
                "Do not add isolated eyes or eyeballs.",
                "Do not add floating facial parts.",
                "Do not include finished eyes unless this specific part explicitly requires them.",
            ]
        )
    if bool(part.get("symmetry", False)):
        critical_exclusions.append("The output must be perfectly left-right symmetrical and front-readable.")
    return (
        "Using the provided master character reference image, create one clean isolated asset reference image.\n\n"
        f"Target part: {display_name}\n\n"
        f"Extraction instruction: {extraction_prompt}\n\n"
        f"Global guidance: {guidance}{style_block}{bbox_hint}\n\n"
        "Output rules:\n"
        "- Show exactly one centered target item.\n"
        "- Preserve the original design language, media style, material details, color palette, and scale relationship from the reference.\n"
        "- Keep the same lighting and media feel as the source image; use a simple plain background only to isolate the item.\n"
        "\nCritical exclusions:\n- " + "\n- ".join(critical_exclusions)
    )


def _parts_metadata_path(label):
    return os.path.splitext(_imagegen_output_path(label, ".json"))[0] + ".json"


def _sync_part_extraction_items_from_plan(state):
    parts = _part_plan_from_json_text(getattr(state, "part_extraction_plan_json", "")).get("parts", [])
    state.part_extraction_parts.clear()
    for part in parts:
        item = state.part_extraction_parts.add()
        item.selected = True
        item.symmetry = bool(part.get("symmetry", False))
        item.part_id = str(part.get("id") or "").strip()
        item.display_name = str(part.get("display_name") or item.part_id or "Part").strip()
        item.category = str(part.get("category") or "").strip()
        item.extraction_prompt = str(part.get("extraction_prompt") or "").strip()
        bbox = part.get("normalized_bbox") or []
        item.normalized_bbox_json = json.dumps(bbox) if bbox else ""


def _clear_part_extraction_plan_state(state):
    state.part_extraction_plan_json = ""
    state.part_extraction_plan_path = ""
    state.part_extraction_results_path = ""
    state.part_extraction_parts.clear()


def _set_part_extraction_source_image(state, source_image_path, status_text):
    old_path = _resolve_file_path(getattr(state, "part_extraction_source_path", "") or "")
    new_path = _resolve_file_path(source_image_path or "")
    has_existing_plan = bool((getattr(state, "part_extraction_plan_json", "") or "").strip())
    source_changed = bool(new_path and (old_path != new_path or (has_existing_plan and not old_path)))
    state.part_extraction_source_path = new_path
    state.image_path = new_path
    if source_changed:
        _clear_part_extraction_plan_state(state)
        state.status_text = f"{status_text} Cleared old part plan."
    else:
        state.status_text = status_text


def _part_extraction_parts_from_state(state):
    collection = getattr(state, "part_extraction_parts", None)
    if collection is None:
        return []
    if len(collection) == 0 and (getattr(state, "part_extraction_plan_json", "") or "").strip():
        _sync_part_extraction_items_from_plan(state)
    return list(collection)


def _selected_part_plan_from_state(state):
    all_items = _part_extraction_parts_from_state(state)
    selected_parts = []
    for index, item in enumerate(all_items, start=1):
        if not bool(getattr(item, "selected", True)):
            continue
        bbox = []
        bbox_json = (getattr(item, "normalized_bbox_json", "") or "").strip()
        if bbox_json:
            try:
                bbox = _normalized_bbox(json.loads(bbox_json))
            except Exception:
                bbox = []
        display_name = (getattr(item, "display_name", "") or getattr(item, "part_id", "") or f"Part {index}").strip()
        selected_parts.append(
            {
                "id": (getattr(item, "part_id", "") or _slugify_part_id(display_name, f"part_{index:02d}")).strip(),
                "display_name": display_name,
                "category": (getattr(item, "category", "") or "part").strip(),
                "priority": len(selected_parts) + 1,
                "symmetry": bool(getattr(item, "symmetry", False)),
                "normalized_bbox": bbox,
                "extraction_prompt": (getattr(item, "extraction_prompt", "") or "").strip(),
            }
        )
    return {"parts": selected_parts, "planned_count": len(all_items)}


def _on_part_extraction_option_changed(self, context):
    state = self
    if (getattr(state, "part_extraction_plan_json", "") or "").strip():
        plan = _part_plan_from_json_text(state.part_extraction_plan_json)
        snapshot = {"part_extraction_max_parts": getattr(state, "part_extraction_max_parts", 8), "part_include_eye_part": getattr(state, "part_include_eye_part", False)}
        adjusted = _ensure_required_part_plan_entries(plan, snapshot)
        state.part_extraction_plan_json = json.dumps({"parts": adjusted["parts"]}, indent=2)
        _sync_part_extraction_items_from_plan(state)


def _gemini_imagegen_worker(scene_name, snapshot, prompts):
    try:
        prompts = list(prompts) if isinstance(prompts, (list, tuple)) else [prompts]
        total = len(prompts)
        generated_images = 0
        first_output_path = ""
        first_metadata_path = ""
        last_output_path = ""
        last_metadata_path = ""
        output_dir = ""
        label = snapshot.get("model_label") or "Gemini Flash"
        for index, prompt in enumerate(prompts, start=1):
            progress = f"{index}/{total}" if total > 1 else ""
            detail = f"Generating variant {index} of {total}..." if total > 1 else "Generating image..."
            _emit_status(
                scene_name,
                is_busy=True,
                status_text=detail,
                task_stage=label,
                task_detail=detail,
                task_progress=progress,
            )
            saved_outputs = _gemini_request_image(snapshot, prompt, f"gemini-{index}")
            for output_path, metadata_path in saved_outputs:
                generated_images += 1
                if not first_output_path:
                    first_output_path = output_path
                    first_metadata_path = metadata_path
                last_output_path = output_path
                last_metadata_path = metadata_path
                output_dir = os.path.dirname(output_path)
        assigned_output_path = first_output_path or last_output_path
        assigned_metadata_path = first_metadata_path or last_metadata_path
        final_status = "Gemini Flash image generated and assigned to Image."
        if generated_images > 1:
            final_status = f"Generated {generated_images} Gemini Flash images. First image assigned to Image."
        _emit_status(
            scene_name,
            is_busy=False,
            status_text=final_status,
            task_stage="",
            task_detail="",
            task_progress="",
            imagegen_output_path=assigned_output_path,
            imagegen_output_dir=output_dir,
            imagegen_metadata_path=assigned_metadata_path,
            image_path=assigned_output_path,
        )
    except Exception as exc:
        _emit_status(scene_name, is_busy=False, status_text=str(exc), task_stage="", task_detail="", task_progress="")


def _part_planning_worker(scene_name, snapshot):
    try:
        source_image_path = snapshot.get("guide_image_path") or ""
        guidance = snapshot.get("part_extraction_guidance") or DEFAULT_PART_EXTRACTION_GUIDANCE
        model_id = snapshot.get("part_planner_model") or GEMINI_PLANNER_MODEL_IDS["gemini_2_5_flash"]
        model_label = snapshot.get("part_planner_label") or _part_planner_model_label(model_id)
        prompt = _part_extraction_planning_prompt(
            guidance,
            base_include_face=bool(snapshot.get("part_base_include_face")),
            base_include_eyes=bool(snapshot.get("part_base_include_eyes")),
            include_eye_part=bool(snapshot.get("part_include_eye_part")),
        )
        _emit_status(scene_name, is_busy=True, status_text="Planning character parts...", task_stage="Planning Character Parts", task_detail=f"{model_label} is identifying extractable assets...", task_progress="")
        response_text, detail = _openrouter_text_from_image(snapshot["api_key"], model_id, snapshot["guide_image_data_url"], prompt)
        raw_plan = _extract_json_payload(response_text)
        plan = _normalize_part_plan(raw_plan, max_parts=snapshot.get("part_extraction_max_parts", 8))
        plan = _ensure_required_part_plan_entries(plan, snapshot)
        plan_payload = {
            "source_image_path": source_image_path,
            "planner_model": model_id,
            "guidance": guidance,
            "parts": plan["parts"],
            "response_text": response_text,
            "response": _gemini_safe_response_for_metadata(detail),
        }
        plan_path = _parts_metadata_path("parts-plan")
        with open(plan_path, "w", encoding="utf-8") as handle:
            json.dump(plan_payload, handle, indent=2)
            handle.write("\n")
        plan_json = json.dumps({"parts": plan["parts"]}, indent=2)
        _emit_status(
            scene_name,
            is_busy=False,
            status_text=f"Planned {len(plan['parts'])} character parts. Review, then extract.",
            task_stage="",
            task_detail="",
            task_progress="",
            imagegen_output_dir=os.path.dirname(plan_path),
            part_extraction_source_path=source_image_path,
            part_extraction_plan_json=plan_json,
            part_extraction_plan_path=plan_path,
            part_extraction_results_path="",
        )
    except Exception as exc:
        _emit_status(scene_name, is_busy=False, status_text=str(exc), task_stage="", task_detail="", task_progress="")


def _part_extraction_worker(scene_name, snapshot, plan_json):
    try:
        plan = _part_plan_from_json_text(plan_json)
        parts = plan.get("parts", [])
        if not parts:
            raise RuntimeError("Plan parts before extracting.")
        guidance = snapshot.get("part_extraction_guidance") or DEFAULT_PART_EXTRACTION_GUIDANCE
        style_text = snapshot.get("part_extraction_style") or ""
        outputs = []
        first_output_path = ""
        first_metadata_path = ""
        selected_output_path = ""
        selected_metadata_path = ""
        output_dir = ""
        total = len(parts)
        for index, part in enumerate(parts, start=1):
            display_name = part.get("display_name") or part.get("id") or f"Part {index}"
            part_id = _sanitize_name_fragment(part.get("id") or display_name, fallback=f"part-{index:02d}")
            _emit_status(
                scene_name,
                is_busy=True,
                status_text=f"Extracting {display_name}...",
                task_stage="Extracting Character Parts",
                task_detail=f"Extracting {index}/{total}: {display_name}",
                task_progress=f"{index}/{total}",
            )
            prompt = _part_extraction_prompt(
                part,
                guidance,
                style_text,
                base_include_face=bool(snapshot.get("part_base_include_face")),
                base_include_eyes=bool(snapshot.get("part_base_include_eyes")),
            )
            saved_outputs = _gemini_request_image(snapshot, prompt, f"part-{index:02d}-{part_id}")
            if not saved_outputs:
                raise RuntimeError(f"Gemini Flash did not return an image for {display_name}.")
            output_path, metadata_path = saved_outputs[0]
            output_dir = os.path.dirname(output_path)
            if not first_output_path:
                first_output_path = output_path
                first_metadata_path = metadata_path
            category = (part.get("category") or "").lower()
            identifier = f"{part.get('id', '')} {display_name}".lower()
            if not selected_output_path and (category == "anatomy_base" or "anatomy" in identifier or "base" in identifier or "body" in identifier):
                selected_output_path = output_path
                selected_metadata_path = metadata_path
            outputs.append(
                {
                    "part": part,
                    "output_path": output_path,
                    "metadata_path": metadata_path,
                    "extra_output_count": max(0, len(saved_outputs) - 1),
                }
            )
        assigned_output_path = selected_output_path or first_output_path
        assigned_metadata_path = selected_metadata_path or first_metadata_path
        results_payload = {
            "source_image_path": snapshot.get("guide_image_path") or "",
            "extractor_model": snapshot.get("model_id") or "",
            "guidance": guidance,
            "style": style_text,
            "outputs": outputs,
        }
        results_path = _parts_metadata_path("parts-results")
        with open(results_path, "w", encoding="utf-8") as handle:
            json.dump(results_payload, handle, indent=2)
            handle.write("\n")
        _emit_status(
            scene_name,
            is_busy=False,
            status_text=f"Extracted {len(outputs)} character parts. Base/body assigned to Image.",
            task_stage="",
            task_detail="",
            task_progress="",
            imagegen_output_path=assigned_output_path,
            imagegen_output_dir=output_dir,
            imagegen_metadata_path=assigned_metadata_path,
            image_path=assigned_output_path,
            part_extraction_results_path=results_path,
        )
    except Exception as exc:
        _emit_status(scene_name, is_busy=False, status_text=str(exc), task_stage="", task_detail="", task_progress="")


class GeminiFlashPartPlanItem(bpy.types.PropertyGroup):
    selected: BoolProperty(name="Selected", default=True)
    symmetry: BoolProperty(name="Symmetry", default=False)
    part_id: StringProperty(default="")
    display_name: StringProperty(default="")
    category: StringProperty(default="")
    extraction_prompt: StringProperty(default="")
    normalized_bbox_json: StringProperty(default="")


class GeminiFlashState(bpy.types.PropertyGroup):
    openrouter_api_key: StringProperty(
        name="API",
        description="OpenRouter API key for Gemini Flash. Leave blank to use OPENROUTER_API_KEY from the environment instead.",
        subtype="PASSWORD",
        default="",
        update=_on_openrouter_api_key_changed,
    )
    gemini_model: EnumProperty(
        name="Model",
        items=(
            ("gemini_2_5_flash_image", "Gemini 2.5 Flash Image", "Fast 1024px image generation through OpenRouter."),
            ("gemini_3_1_flash_image_preview", "Gemini 3.1 Flash Image", "Newer Flash image model with optional larger output sizes."),
            ("gemini_3_pro_image_preview", "Gemini 3 Pro Image", "Pro preview for more complex image instructions."),
        ),
        default="gemini_2_5_flash_image",
    )
    gemini_use_guide_image: BoolProperty(name="Guide Image", default=False)
    gemini_guide_image_path: StringProperty(name="Guide", subtype="FILE_PATH", default="")
    gemini_aspect_ratio: EnumProperty(
        name="Aspect",
        items=(
            ("1:1", "1:1", "Square"),
            ("2:3", "2:3", "Portrait"),
            ("3:2", "3:2", "Landscape"),
            ("3:4", "3:4", "Portrait"),
            ("4:3", "4:3", "Landscape"),
            ("4:5", "4:5", "Portrait"),
            ("5:4", "5:4", "Landscape"),
            ("9:16", "9:16", "Tall"),
            ("16:9", "16:9", "Wide"),
            ("21:9", "21:9", "Ultrawide"),
        ),
        default="1:1",
    )
    gemini_image_size: EnumProperty(
        name="Size",
        items=(
            ("1K", "1K", "Default image size"),
            ("2K", "2K", "Larger image size"),
            ("4K", "4K", "Largest image size"),
        ),
        default="1K",
    )
    image_prompt: StringProperty(name="Prompt", default="")
    image_style: StringProperty(name="Style", default="")
    image_variant_count: IntProperty(name="Variants", default=1, min=1, max=8)
    image_path: StringProperty(name="Image", subtype="FILE_PATH", default="")
    imagegen_output_path: StringProperty(name="Last Generated Image", default="")
    imagegen_output_dir: StringProperty(name="Generated Image Folder", default="")
    imagegen_metadata_path: StringProperty(name="Last Image Metadata", default="")
    show_part_extraction: BoolProperty(name="Show Part Extraction", default=False)
    part_planner_model: EnumProperty(
        name="Planner",
        items=(
            ("gemini_2_5_flash", "Gemini 2.5 Flash", "Lower-cost vision planning through OpenRouter"),
            ("gemini_3_1_pro_preview", "Gemini 3.1 Pro", "Higher-quality vision planning for harder character references"),
        ),
        default="gemini_2_5_flash",
    )
    part_extraction_max_parts: IntProperty(name="Max Parts", default=8, min=1, max=16)
    part_extraction_guidance: StringProperty(name="Guidance", default=DEFAULT_PART_EXTRACTION_GUIDANCE)
    part_extraction_style_lock: BoolProperty(name="Style Lock", default=True)
    part_base_include_face: BoolProperty(name="Face", default=False, update=_on_part_extraction_option_changed)
    part_base_include_eyes: BoolProperty(name="Eyes In Base", default=False, update=_on_part_extraction_option_changed)
    part_include_eye_part: BoolProperty(name="Add Eyeball Part", default=False, update=_on_part_extraction_option_changed)
    part_extraction_source_path: StringProperty(name="Source", default="")
    part_extraction_plan_json: StringProperty(name="Part Plan", default="")
    part_extraction_plan_path: StringProperty(name="Part Plan Metadata", default="")
    part_extraction_results_path: StringProperty(name="Part Extraction Metadata", default="")
    part_extraction_parts: CollectionProperty(type=GeminiFlashPartPlanItem)
    is_busy: BoolProperty(default=False)
    status_text: StringProperty(name="Status", default="Idle")
    task_stage: StringProperty(default="")
    task_detail: StringProperty(default="")
    task_progress: StringProperty(default="")


class GEMINIFLASH_OT_generate_image(bpy.types.Operator):
    bl_idname = "gemini_flash_tools.generate_image"
    bl_label = "Generate Image"
    bl_description = "Generate one or more images through Gemini Flash and assign the first result to Image"

    def execute(self, context):
        state = context.scene.gemini_flash_state
        if state.is_busy:
            self.report({"WARNING"}, "Another request is already running.")
            return {"CANCELLED"}
        try:
            _require_network_access(OPENROUTER_API_ROOT)
            prompt = _resolved_imagegen_prompt(state)
            if not prompt:
                raise RuntimeError("Enter an image-generation prompt first.")
            snapshot = _gemini_snapshot(state)
            variant_count = max(1, int(getattr(state, "image_variant_count", 1)))
            payload = [prompt for _index in range(variant_count)]
        except Exception as exc:
            state.status_text = str(exc)
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}
        state.is_busy = True
        state.status_text = f"Generating {len(payload)} Gemini Flash image(s)..."
        state.task_stage = snapshot.get("model_label", "Gemini Flash")
        state.task_detail = "Waiting for image backend progress..."
        state.task_progress = f"0/{len(payload)}" if len(payload) > 1 else ""
        state.imagegen_output_path = ""
        state.imagegen_metadata_path = ""
        _touch_ui()
        threading.Thread(target=_gemini_imagegen_worker, args=(context.scene.name, snapshot, payload), daemon=True).start()
        return {"FINISHED"}


class GEMINIFLASH_OT_pick_guide_image(bpy.types.Operator):
    bl_idname = "gemini_flash_tools.pick_guide_image"
    bl_label = "Pick Guide Image"
    bl_description = "Choose a guide image for Gemini Flash"

    filepath: StringProperty(subtype="FILE_PATH")
    filter_glob: StringProperty(default="*.png;*.jpg;*.jpeg;*.webp;*.gif", options={"HIDDEN"})

    def invoke(self, context, event):
        state = context.scene.gemini_flash_state
        current_path = _resolve_file_path(getattr(state, "gemini_guide_image_path", ""))
        self.filepath = current_path if current_path and os.path.isfile(current_path) else os.path.join(_current_imagegen_folder(state), "")
        context.window_manager.fileselect_add(self)
        return {"RUNNING_MODAL"}

    def execute(self, context):
        state = context.scene.gemini_flash_state
        selected_path = bpy.path.abspath((self.filepath or "").strip())
        if not selected_path:
            self.report({"ERROR"}, "Pick a guide image first.")
            return {"CANCELLED"}
        try:
            normalized_path, _data_url = _gemini_guide_image_data_url(selected_path)
        except Exception as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}
        state.gemini_guide_image_path = normalized_path
        state.gemini_use_guide_image = True
        _touch_ui()
        return {"FINISHED"}


class GEMINIFLASH_OT_clear_guide_image(bpy.types.Operator):
    bl_idname = "gemini_flash_tools.clear_guide_image"
    bl_label = "Clear Guide"

    def execute(self, context):
        state = context.scene.gemini_flash_state
        state.gemini_guide_image_path = ""
        state.gemini_use_guide_image = False
        _touch_ui()
        return {"FINISHED"}


class GEMINIFLASH_OT_pick_part_master_image(bpy.types.Operator):
    bl_idname = "gemini_flash_tools.pick_part_master_image"
    bl_label = "Pick Master"

    filepath: StringProperty(subtype="FILE_PATH")
    filter_glob: StringProperty(default="*.png;*.jpg;*.jpeg;*.webp;*.gif", options={"HIDDEN"})

    def invoke(self, context, event):
        state = context.scene.gemini_flash_state
        current_path = (getattr(state, "part_extraction_source_path", "") or getattr(state, "image_path", "") or "").strip()
        if current_path and os.path.isfile(_resolve_file_path(current_path)):
            self.filepath = _resolve_file_path(current_path)
        else:
            self.filepath = os.path.join(_current_imagegen_folder(state), "")
        context.window_manager.fileselect_add(self)
        return {"RUNNING_MODAL"}

    def execute(self, context):
        state = context.scene.gemini_flash_state
        selected_path = _resolve_file_path((self.filepath or "").strip())
        if not selected_path or not os.path.exists(selected_path):
            self.report({"ERROR"}, "Pick a master image first.")
            return {"CANCELLED"}
        _set_part_extraction_source_image(state, selected_path, "Master image selected for part extraction.")
        _touch_ui()
        return {"FINISHED"}


class GEMINIFLASH_OT_use_current_image_as_part_master(bpy.types.Operator):
    bl_idname = "gemini_flash_tools.use_current_image_as_part_master"
    bl_label = "Use Image"

    def execute(self, context):
        state = context.scene.gemini_flash_state
        source_image_path = _resolve_file_path(getattr(state, "image_path", ""))
        if not source_image_path or not os.path.exists(source_image_path):
            self.report({"ERROR"}, "Pick or generate an Image first.")
            return {"CANCELLED"}
        _set_part_extraction_source_image(state, source_image_path, "Current Image set as part extraction master.")
        _touch_ui()
        return {"FINISHED"}


class GEMINIFLASH_OT_use_last_generated_as_part_master(bpy.types.Operator):
    bl_idname = "gemini_flash_tools.use_last_generated_as_part_master"
    bl_label = "Use Last"

    def execute(self, context):
        state = context.scene.gemini_flash_state
        source_image_path = _resolve_file_path(getattr(state, "imagegen_output_path", ""))
        if not source_image_path or not os.path.exists(source_image_path):
            self.report({"ERROR"}, "No last generated image is available.")
            return {"CANCELLED"}
        _set_part_extraction_source_image(state, source_image_path, "Last generated image set as part extraction master.")
        _touch_ui()
        return {"FINISHED"}


class GEMINIFLASH_OT_plan_character_parts(bpy.types.Operator):
    bl_idname = "gemini_flash_tools.plan_character_parts"
    bl_label = "Plan Parts"

    def execute(self, context):
        state = context.scene.gemini_flash_state
        if state.is_busy:
            self.report({"WARNING"}, "Another request is already running.")
            return {"CANCELLED"}
        source_image_path = _resolve_file_path(getattr(state, "part_extraction_source_path", ""))
        if not source_image_path:
            self.report({"ERROR"}, "Choose a Source Image first.")
            return {"CANCELLED"}
        if not os.path.exists(source_image_path):
            self.report({"ERROR"}, f"Image does not exist: {source_image_path}")
            return {"CANCELLED"}
        try:
            _require_network_access(OPENROUTER_API_ROOT)
            snapshot = _part_extraction_snapshot(state, source_image_path)
        except Exception as exc:
            state.status_text = str(exc)
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}
        state.is_busy = True
        state.status_text = "Planning character parts..."
        state.task_stage = "Planning Character Parts"
        state.task_detail = f"{snapshot.get('part_planner_label', 'Planner')} will identify extractable assets."
        state.task_progress = ""
        state.part_extraction_source_path = source_image_path
        _clear_part_extraction_plan_state(state)
        _touch_ui()
        threading.Thread(target=_part_planning_worker, args=(context.scene.name, snapshot), daemon=True).start()
        return {"FINISHED"}


class GEMINIFLASH_OT_extract_character_parts(bpy.types.Operator):
    bl_idname = "gemini_flash_tools.extract_character_parts"
    bl_label = "Extract Parts"

    def execute(self, context):
        state = context.scene.gemini_flash_state
        if state.is_busy:
            self.report({"WARNING"}, "Another request is already running.")
            return {"CANCELLED"}
        selected_plan = _selected_part_plan_from_state(state)
        parts = selected_plan.get("parts", [])
        planned_count = int(selected_plan.get("planned_count", 0) or 0)
        if not planned_count:
            self.report({"ERROR"}, "Plan parts before extracting.")
            return {"CANCELLED"}
        if not parts:
            self.report({"ERROR"}, "Select at least one part to extract.")
            return {"CANCELLED"}
        source_image_path = _resolve_file_path(getattr(state, "part_extraction_source_path", "") or getattr(state, "image_path", ""))
        if not source_image_path or not os.path.exists(source_image_path):
            self.report({"ERROR"}, "The planned source image is missing. Pick the image and plan parts again.")
            return {"CANCELLED"}
        try:
            _require_network_access(OPENROUTER_API_ROOT)
            snapshot = _part_extraction_snapshot(state, source_image_path)
        except Exception as exc:
            state.status_text = str(exc)
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}
        state.is_busy = True
        state.status_text = f"Extracting {len(parts)} character parts..."
        state.task_stage = "Extracting Character Parts"
        state.task_detail = f"Using {_gemini_model_label(snapshot.get('model_id'))} with current Image as guide."
        state.task_progress = f"0/{len(parts)}"
        state.part_extraction_results_path = ""
        _touch_ui()
        threading.Thread(
            target=_part_extraction_worker,
            args=(context.scene.name, snapshot, json.dumps({"parts": parts}, indent=2)),
            daemon=True,
        ).start()
        return {"FINISHED"}


class GEMINIFLASH_OT_clear_character_part_plan(bpy.types.Operator):
    bl_idname = "gemini_flash_tools.clear_character_part_plan"
    bl_label = "Clear Plan"

    def execute(self, context):
        state = context.scene.gemini_flash_state
        _clear_part_extraction_plan_state(state)
        state.status_text = "Cleared character part plan."
        _touch_ui()
        return {"FINISHED"}


class GEMINIFLASH_OT_open_image_folder(bpy.types.Operator):
    bl_idname = "gemini_flash_tools.open_image_folder"
    bl_label = "Open Folder"

    def execute(self, context):
        state = context.scene.gemini_flash_state
        folder_path = _current_imagegen_folder(state)
        if not folder_path:
            self.report({"ERROR"}, "No generated image folder is available yet.")
            return {"CANCELLED"}
        try:
            bpy.ops.wm.path_open(filepath=folder_path)
        except Exception as exc:
            self.report({"ERROR"}, f"Could not open folder: {exc}")
            return {"CANCELLED"}
        return {"FINISHED"}


class GEMINIFLASH_OT_clear_image_folder(bpy.types.Operator):
    bl_idname = "gemini_flash_tools.clear_image_folder"
    bl_label = "Clear Folder"

    def invoke(self, context, event):
        return context.window_manager.invoke_confirm(self, event)

    def execute(self, context):
        state = context.scene.gemini_flash_state
        try:
            _clear_folder_contents(_current_imagegen_folder(state))
        except Exception as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}
        state.imagegen_output_path = ""
        state.imagegen_metadata_path = ""
        state.status_text = "Image output folder cleared."
        _touch_ui()
        return {"FINISHED"}


class GEMINIFLASH_PT_main(bpy.types.Panel):
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "Gemini Flash"
    bl_label = "Gemini Flash Tools"

    def draw(self, context):
        state = context.scene.gemini_flash_state
        _ensure_openrouter_api_key_loaded(state)
        layout = self.layout
        status = layout.box()
        _draw_wrapped_lines(status, state.status_text or "Ready", prefix="Status: ", width=48, max_lines=3)
        if state.task_stage:
            status.label(text=f"Job: {state.task_stage}"[:160])
        if state.task_detail:
            _draw_wrapped_lines(status, state.task_detail, prefix="Detail: ", width=48, max_lines=2)
        if state.task_progress:
            status.label(text=f"Progress: {state.task_progress}"[:160])
        if state.imagegen_output_path:
            status.label(text=f"Last Image: {_path_leaf(state.imagegen_output_path)}"[:160])

        request = layout.box()
        request.label(text="Image Generation")
        request.prop(state, "openrouter_api_key", text="API")
        model_row = request.row(align=True)
        model_row.prop(state, "gemini_model", text="Model")
        model_row.prop(state, "gemini_aspect_ratio", text="Aspect")
        if _gemini_model_id(state) in GEMINI_IMAGE_SIZE_MODELS:
            request.prop(state, "gemini_image_size")
        request.prop(state, "gemini_use_guide_image")
        if state.gemini_use_guide_image:
            request.prop(state, "gemini_guide_image_path", text="Guide")
            guide_actions = request.row(align=True)
            guide_actions.operator("gemini_flash_tools.pick_guide_image", text="Pick")
            guide_actions.operator("gemini_flash_tools.clear_guide_image", text="Clear")
        request.prop(state, "image_prompt", text="Prompt")
        request.prop(state, "image_style", text="Style")
        request.prop(state, "image_variant_count")
        action = request.row(align=True)
        action.enabled = not state.is_busy
        action.scale_y = 1.4
        action.operator("gemini_flash_tools.generate_image", text="Generate Image")
        folder_actions = request.row(align=True)
        folder_actions.operator("gemini_flash_tools.open_image_folder", text="Open Folder")
        folder_actions.operator("gemini_flash_tools.clear_image_folder", text="Clear Folder")

        parts_box = layout.box()
        parts_box.prop(
            state,
            "show_part_extraction",
            text="Character Part Extraction",
            icon="TRIA_DOWN" if state.show_part_extraction else "TRIA_RIGHT",
            emboss=False,
        )
        if not state.show_part_extraction:
            return

        source_name = _path_leaf(state.part_extraction_source_path) if state.part_extraction_source_path else "No source image selected"
        parts_box.label(text="Source Image")
        _draw_wrapped_lines(parts_box, source_name, width=48, max_lines=1)
        parts_box.prop(state, "image_path", text="Image")
        choose_row = parts_box.row(align=True)
        choose_row.operator("gemini_flash_tools.pick_part_master_image", text="Pick Master")
        choose_row.operator("gemini_flash_tools.use_current_image_as_part_master", text="Use Image")
        choose_row.operator("gemini_flash_tools.use_last_generated_as_part_master", text="Use Last")

        parts_box.label(text="Plan")
        plan_row = parts_box.row(align=True)
        plan_row.prop(state, "part_planner_model", text="")
        plan_row.prop(state, "part_extraction_max_parts", text="Max")
        option_row = parts_box.row(align=True)
        option_row.prop(state, "part_base_include_face", toggle=True)
        eyes_row = option_row.row(align=True)
        eyes_row.enabled = bool(state.part_base_include_face)
        eyes_row.prop(state, "part_base_include_eyes", toggle=True)
        parts_box.prop(state, "part_include_eye_part", toggle=True)
        parts_box.prop(state, "part_extraction_style_lock")
        parts_box.prop(state, "part_extraction_guidance", text="Guidance")
        plan_button = parts_box.row(align=True)
        plan_button.enabled = not state.is_busy
        plan_button.operator("gemini_flash_tools.plan_character_parts", text="Plan Parts")

        parts_box.label(text="Parts")
        planned_parts = _part_extraction_parts_from_state(state)
        selected_count = sum(1 for item in planned_parts if bool(getattr(item, "selected", True)))
        if planned_parts:
            parts_box.label(text=f"{selected_count}/{len(planned_parts)} selected")
            symmetry_header = parts_box.row(align=True)
            symmetry_header.alignment = "RIGHT"
            symmetry_header.label(text="Symmetry")
            for item in planned_parts:
                part_label = (item.display_name or item.part_id or "Part").strip()
                part_row = parts_box.split(factor=0.92, align=True)
                part_row.prop(item, "selected", text=part_label)
                part_row.prop(item, "symmetry", text="")
        elif state.part_extraction_plan_path:
            parts_box.label(text="No usable parts in current plan.")
        else:
            parts_box.label(text="No plan yet.")
        extract_row = parts_box.row(align=True)
        extract_row.enabled = not state.is_busy
        extract_button = extract_row.row(align=True)
        extract_button.enabled = bool(selected_count)
        extract_button.operator("gemini_flash_tools.extract_character_parts", text=f"Extract Selected ({selected_count})")
        extract_row.operator("gemini_flash_tools.clear_character_part_plan", text="Clear")


CLASSES = (
    GeminiFlashPartPlanItem,
    GeminiFlashState,
    GEMINIFLASH_OT_generate_image,
    GEMINIFLASH_OT_pick_guide_image,
    GEMINIFLASH_OT_clear_guide_image,
    GEMINIFLASH_OT_pick_part_master_image,
    GEMINIFLASH_OT_use_current_image_as_part_master,
    GEMINIFLASH_OT_use_last_generated_as_part_master,
    GEMINIFLASH_OT_plan_character_parts,
    GEMINIFLASH_OT_extract_character_parts,
    GEMINIFLASH_OT_clear_character_part_plan,
    GEMINIFLASH_OT_open_image_folder,
    GEMINIFLASH_OT_clear_image_folder,
    GEMINIFLASH_PT_main,
)


def register():
    for cls in CLASSES:
        bpy.utils.register_class(cls)
    bpy.types.Scene.gemini_flash_state = PointerProperty(type=GeminiFlashState)


def unregister():
    if hasattr(bpy.types.Scene, "gemini_flash_state"):
        del bpy.types.Scene.gemini_flash_state
    for cls in reversed(CLASSES):
        bpy.utils.unregister_class(cls)
