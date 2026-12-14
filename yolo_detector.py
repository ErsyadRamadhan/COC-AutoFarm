"""Hybrid YOLO Defense & Base Object Detector for COC Auto Farm v3.

Supports:
  1. Local Ultralytics YOLO weights (`models/coc_yolo.pt`) - fast (~100ms on CPU),
     offline, unlimited, zero API cost.
  2. Optional Roboflow Hosted Inference API (`detect.roboflow.com`) when a
     Roboflow model_id + API key are configured and no local model is used.

Applies Clash of Clans physical domain constraints (per-class max building counts,
HUD exclusion, confidence filtering) so noisy raw predictions become clean,
pixel-accurate tactical targets (`D1`, `D2`, ...) usable directly by `base_analyzer.py`,
`ai_strategist.py`, and `attack_logic.py`.
"""
import base64
import json
import os
import threading
import time
import urllib.request

import cv2
import numpy as np

CANON_W = 1280
CANON_H = 720

DEFAULT_LOCAL_MODEL_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "models", "coc_yolo.pt"
)

# Physical maximum counts in a real Clash of Clans Home Village (TH1-TH17)
COC_MAX_PER_CLASS = {
    "town_hall": 1,
    "clan_castle": 1,
    "eagle": 1,
    "monolith": 1,
    "scattershot": 2,
    "air_sweeper": 2,
    "spell_tower": 2,
    "bomb_tower": 2,
    "firespitter": 2,
    "ricochet_cannon": 3,
    "multi_archer_tower": 3,
    "multi_gear_tower": 1,
    "inferno": 3,
    "air_defense": 4,
    "xbow": 4,
    "mortar": 4,
    "wizard_tower": 5,
    "hidden_tesla": 5,
    "builder_hut": 5,
    "cannon": 7,
    "archer_tower": 8,
    "barbarian_king": 1,
    "archer_queen": 1,
    "grand_warden": 1,
    "royal_champion": 1,
    "minion_prince": 1,
}

# High-priority tactical classes that receive explicit D1..Dn target markers
TACTICAL_PRIORITY = {
    "town_hall": 100,
    "monolith": 95,
    "eagle": 90,
    "scattershot": 85,
    "inferno": 82,
    "air_defense": 80,
    "spell_tower": 76,
    "firespitter": 74,
    "air_sweeper": 72,
    "xbow": 65,
    "clan_castle": 62,
    "multi_archer_tower": 58,
    "ricochet_cannon": 56,
}

# Short display codes for compact preview overlays
SHORT_CLASS_LABELS = {
    "town_hall": "TH",
    "monolith": "MONO",
    "eagle": "EAG",
    "scattershot": "SCAT",
    "inferno": "INF",
    "air_defense": "AD",
    "air_sweeper": "SWP",
    "spell_tower": "SPL",
    "xbow": "XBOW",
    "clan_castle": "CC",
    "wizard_tower": "WT",
    "bomb_tower": "BT",
    "mortar": "MRT",
    "cannon": "CAN",
    "archer_tower": "AT",
    "firespitter": "FIRE",
    "ricochet_cannon": "RICO",
    "multi_archer_tower": "MAT",
    "barbarian_king": "BK",
    "archer_queen": "AQ",
    "grand_warden": "GW",
    "royal_champion": "RC",
    "minion_prince": "MP",
}

_MODEL_LOCK = threading.Lock()
_CACHED_MODEL = None
_CACHED_MODEL_PATH = None
_WARMUP_STARTED = False


def is_local_yolo_ready(model_path: str = DEFAULT_LOCAL_MODEL_PATH) -> bool:
    """Return True if local YOLO weights are already loaded in memory (zero cold-start wait)."""
    return _CACHED_MODEL is not None and _CACHED_MODEL_PATH == model_path


def warmup_local_yolo_async(model_path: str = DEFAULT_LOCAL_MODEL_PATH) -> None:
    """Pre-load PyTorch + Ultralytics + `models/coc_yolo.pt` in a background daemon thread
    so the first enemy base during live scouting NEVER freezes for 15+ seconds."""
    global _WARMUP_STARTED
    if is_local_yolo_ready(model_path) or not model_path or not os.path.isfile(model_path):
        return
    if _WARMUP_STARTED:
        return
    _WARMUP_STARTED = True

    def _bg():
        try:
            model = _get_local_yolo_model(model_path)
            if model is not None:
                dummy = np.zeros((160, 160, 3), dtype=np.uint8)
                model.predict(dummy, imgsz=160, conf=0.5, verbose=False)
        except Exception:
            pass

    threading.Thread(target=_bg, daemon=True, name="yolo-warmup").start()


def _get_local_yolo_model(model_path: str = DEFAULT_LOCAL_MODEL_PATH):
    """Lazy-load and cache the local Ultralytics YOLO model in a thread-safe way."""
    global _CACHED_MODEL, _CACHED_MODEL_PATH
    if not model_path or not os.path.isfile(model_path):
        return None
    with _MODEL_LOCK:
        if _CACHED_MODEL is not None and _CACHED_MODEL_PATH == model_path:
            return _CACHED_MODEL
        try:
            from ultralytics import YOLO

            _CACHED_MODEL = YOLO(model_path)
            _CACHED_MODEL_PATH = model_path
            return _CACHED_MODEL
        except Exception:
            return None


def is_local_yolo_available(model_path: str = DEFAULT_LOCAL_MODEL_PATH) -> bool:
    """Return True if local `.pt` weights exist and Ultralytics is importable."""
    if not model_path or not os.path.isfile(model_path):
        return False
    try:
        import ultralytics  # noqa: F401
        return True
    except ImportError:
        return False


def _is_in_hud(nx: float, ny: float, w: int, h: int) -> bool:
    """Reject detections sitting on CoC HUD regions (bottom troop bar, loot, buttons)."""
    if ny > h * 0.785 or ny < h * 0.055:
        return True
    if nx < w * 0.05 or nx > w * 0.95:
        return True
    # Top-left Available Loot HUD
    if nx < w * 0.23 and ny < h * 0.33:
        return True
    # Top-right Resource Storage HUD
    if nx > w * 0.77 and ny < h * 0.23:
        return True
    # Bottom-left End Battle / Surrender button
    if nx < w * 0.26 and ny > h * 0.67:
        return True
    # Bottom-right Next / Damage box
    if nx > w * 0.78 and ny > h * 0.60:
        return True
    return False


def _nearest_zone_id(cx: int, cy: int, canon_points: dict) -> str:
    """Find the closest inner zone ID (`Z1..Z9`) to canonical `(cx, cy)`."""
    best_z = "Z5"
    best_d2 = float("inf")
    for pid, pt in (canon_points or {}).items():
        if not str(pid).startswith("Z"):
            continue
        dx = float(pt[0]) - float(cx)
        dy = float(pt[1]) - float(cy)
        d2 = dx * dx + dy * dy
        if d2 < best_d2:
            best_d2 = d2
            best_z = str(pid)
    return best_z


def filter_coc_detections(
    raw_dets: list,
    img_w: int,
    img_h: int,
    canon_points: dict = None,
    min_conf: float = 0.35,
    max_tactical_markers: int = 12,
) -> list:
    """Filter raw YOLO detections with CoC HUD exclusion, physical max-counts, and D1..Dn IDs.

    Each item in `raw_dets` should be a dict with:
      `{"class": str, "conf": float, "bbox": [x1, y1, x2, y2]}` (native pixel coords).
    Returns sorted list of clean detection dicts with `marker` (`"D1"`, ... or `""`),
    `native_center`, `canon_center`, `zone`, `priority`.
    """
    if not raw_dets or img_w <= 0 or img_h <= 0:
        return []

    # Sort descending by confidence so physical max-count caps keep the strongest boxes
    ordered = sorted(raw_dets, key=lambda d: float(d.get("conf", 0.0)), reverse=True)
    kept_counts = {}
    kept = []

    for det in ordered:
        cls_name = str(det.get("class", "")).strip().lower()
        conf = float(det.get("conf", 0.0))
        bbox = det.get("bbox")
        if not cls_name or not bbox or len(bbox) != 4:
            continue

        # Slightly stricter threshold for unique high-impact structures to curb false positives
        cls_min_conf = max(min_conf, 0.42) if COC_MAX_PER_CLASS.get(cls_name, 99) == 1 else min_conf
        if conf < cls_min_conf:
            continue

        x1, y1, x2, y2 = [float(v) for v in bbox]
        nx = (x1 + x2) * 0.5
        ny = (y1 + y2) * 0.5
        if _is_in_hud(nx, ny, img_w, img_h):
            continue

        max_allowed = COC_MAX_PER_CLASS.get(cls_name, 10)
        if kept_counts.get(cls_name, 0) >= max_allowed:
            continue
        kept_counts[cls_name] = kept_counts.get(cls_name, 0) + 1

        cx = int(round(max(0.0, min(float(CANON_W), nx * CANON_W / float(img_w)))))
        cy = int(round(max(0.0, min(565.0, ny * CANON_H / float(img_h)))))
        zone = _nearest_zone_id(cx, cy, canon_points) if canon_points else "Z5"

        kept.append(
            {
                "class": cls_name,
                "label": SHORT_CLASS_LABELS.get(cls_name, cls_name[:4].upper()),
                "conf": round(conf, 3),
                "bbox": [int(round(x1)), int(round(y1)), int(round(x2)), int(round(y2))],
                "native_center": (int(round(nx)), int(round(ny))),
                "canon_center": (cx, cy),
                "zone": zone,
                "priority": TACTICAL_PRIORITY.get(cls_name, 10),
                "marker": "",
            }
        )

    # Assign compact tactical markers D1..Dn to the highest-priority detected defenses
    tactical = [d for d in kept if d["priority"] >= 55]
    tactical.sort(key=lambda d: (-d["priority"], -d["conf"]))
    for idx, det in enumerate(tactical[:max_tactical_markers], start=1):
        det["marker"] = f"D{idx}"

    kept.sort(key=lambda d: (-d["priority"], -d["conf"]))
    return kept


def _predict_local_yolo(img_bgr, model_path: str, conf: float = 0.25, imgsz: int = 640) -> list:
    model = _get_local_yolo_model(model_path)
    if model is None:
        return []
    res = model.predict(img_bgr, imgsz=imgsz, conf=conf, verbose=False)[0]
    raw = []
    names = getattr(model, "names", {}) or {}
    for box in res.boxes:
        cls_id = int(box.cls[0])
        cls_name = str(names.get(cls_id, cls_id))
        score = float(box.conf[0])
        x1, y1, x2, y2 = [float(v) for v in box.xyxy[0].tolist()]
        raw.append({"class": cls_name, "conf": score, "bbox": [x1, y1, x2, y2]})
    return raw


def _predict_roboflow_api(
    img_bgr,
    model_id: str,
    api_key: str,
    conf: float = 0.30,
    timeout: float = 8.0,
) -> list:
    if not model_id or not api_key:
        return []
    h, w = img_bgr.shape[:2]
    scale = 1.0
    send_img = img_bgr
    if w > 960:
        scale = 960.0 / float(w)
        send_img = cv2.resize(img_bgr, (960, int(round(h * scale))), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", send_img, [int(cv2.IMWRITE_JPEG_QUALITY), 82])
    if not ok or buf is None:
        return []
    b64 = base64.b64encode(buf.tobytes()).decode("ascii").encode("utf-8")
    conf_pct = max(1, min(99, int(round(conf * 100))))
    url = f"https://detect.roboflow.com/{model_id.strip('/')}?api_key={api_key.strip()}&confidence={conf_pct}"
    req = urllib.request.Request(
        url,
        data=b64,
        headers={"Content-Type": "application/x-www-form-urlencoded"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=float(timeout)) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    raw = []
    inv = 1.0 / scale
    for p in data.get("predictions", []) or []:
        cx = float(p.get("x", 0.0)) * inv
        cy = float(p.get("y", 0.0)) * inv
        bw = float(p.get("width", 0.0)) * inv
        bh = float(p.get("height", 0.0)) * inv
        raw.append(
            {
                "class": str(p.get("class", "")),
                "conf": float(p.get("confidence", 0.0)),
                "bbox": [cx - bw * 0.5, cy - bh * 0.5, cx + bw * 0.5, cy + bh * 0.5],
            }
        )
    return raw


def detect_defenses(
    img_bgr,
    canon_points: dict = None,
    model_path: str = DEFAULT_LOCAL_MODEL_PATH,
    roboflow_model_id: str = "",
    roboflow_api_key: str = "",
    min_conf: float = 0.35,
    non_blocking: bool = False,
) -> dict:
    """Run local YOLO (preferred) or optional Roboflow API and return structured detections.

    When `non_blocking=True` and local YOLO is not yet warm in memory, triggers
    background pre-loading and returns immediately (`0ms`) so live CoC scouting
    never freezes waiting for PyTorch cold-start.
    """
    if img_bgr is None or getattr(img_bgr, "size", 0) == 0:
        return {"source": "none", "detections": [], "latency_ms": 0.0, "error": ""}

    h, w = img_bgr.shape[:2]
    t0 = time.perf_counter()

    # 1. Prefer local `models/coc_yolo.pt` (fast, free, offline)
    if is_local_yolo_available(model_path):
        if non_blocking and not is_local_yolo_ready(model_path):
            warmup_local_yolo_async(model_path)
            return {
                "source": "warming_up",
                "detections": [],
                "latency_ms": 0.0,
                "error": "",
            }
        try:
            raw = _predict_local_yolo(img_bgr, model_path=model_path, conf=max(0.20, min_conf - 0.05))
            dets = filter_coc_detections(raw, w, h, canon_points=canon_points, min_conf=min_conf)
            return {
                "source": "local_yolo",
                "detections": dets,
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 1),
                "error": "",
            }
        except Exception as exc:
            return {
                "source": "none",
                "detections": [],
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 1),
                "error": str(exc),
            }

    # 2. Optional Roboflow Hosted API fallback if explicitly configured
    if roboflow_model_id and roboflow_api_key:
        try:
            raw = _predict_roboflow_api(
                img_bgr, model_id=roboflow_model_id, api_key=roboflow_api_key, conf=min_conf
            )
            dets = filter_coc_detections(raw, w, h, canon_points=canon_points, min_conf=min_conf)
            return {
                "source": "roboflow",
                "detections": dets,
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 1),
                "error": "",
            }
        except Exception as exc:
            safe_err = str(exc).replace(roboflow_api_key, "***")
            return {
                "source": "none",
                "detections": [],
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 1),
                "error": safe_err,
            }

    return {"source": "none", "detections": [], "latency_ms": 0.0, "error": ""}


def format_yolo_prompt_context(detections: list) -> str:
    """Build a compact prompt block listing exact YOLO-detected defenses (`D1..Dn`)."""
    if not detections:
        return ""
    marked = [d for d in detections if d.get("marker")]
    if not marked:
        return ""
    items = [
        f"{d['marker']}={d['class']}@{d['zone']}({int(round(d['conf'] * 100))}%)"
        for d in marked
    ]
    return (
        "YOLO PIXEL-EXACT DEFENSES (Spells can target D1..Dn directly for pinpoint accuracy!):\n"
        f"- {', '.join(items)}\n"
        "- Use D1..Dn for Zap/Freeze/Overgrowth/Rage/Blimp when targeting these exact defenses; "
        "NEVER deploy Troops/Heroes/Siege on D1..Dn (always use outer P1..P16)."
    )


def format_yolo_gui_summary(detections: list) -> str:
    """Build a concise 1-line summary for the GUI AI preview box (zero em-dashes)."""
    if not detections:
        return ""
    counts = {}
    for d in detections:
        lbl = d.get("label") or d.get("class", "?")
        counts[lbl] = counts.get(lbl, 0) + 1
    parts = [f"{n}x {k}" if n > 1 else k for k, n in list(counts.items())[:8]]
    marked_n = sum(1 for d in detections if d.get("marker"))
    return f"YOLO Defenses ({len(detections)} objs, {marked_n} pinned D-targets): {', '.join(parts)}"


def draw_yolo_detections(vis_bgr, detections: list, scale: float = 1.0) -> None:
    """Draw clean, unobtrusive YOLO defense boxes & D1..Dn tags onto `vis_bgr` in-place."""
    if not detections or vis_bgr is None:
        return
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.36 if vis_bgr.shape[1] >= 800 else 0.30
    for d in detections:
        bbox = d.get("bbox")
        if not bbox or len(bbox) != 4:
            continue
        x1 = int(round(bbox[0] * scale))
        y1 = int(round(bbox[1] * scale))
        x2 = int(round(bbox[2] * scale))
        y2 = int(round(bbox[3] * scale))
        marker = d.get("marker", "")
        lbl = d.get("label", d.get("class", ""))
        if marker:
            # High-priority pinned defense: bright cyan-teal box
            box_color = (235, 200, 50)   # BGR cyan-gold
            tag = f"{marker}:{lbl}"
            thick = 2
        else:
            # Secondary defense/hero: subtle muted teal box
            box_color = (145, 165, 120)
            tag = lbl
            thick = 1

        cv2.rectangle(vis_bgr, (x1, y1), (x2, y2), box_color, thick, lineType=cv2.LINE_AA)
        if marker:
            (tw, th), _ = cv2.getTextSize(tag, font, font_scale, 1)
            tx = max(2, min(vis_bgr.shape[1] - tw - 4, x1))
            ty = max(th + 4, y1 - 3)
            cv2.rectangle(vis_bgr, (tx - 1, ty - th - 2), (tx + tw + 2, ty + 2), (16, 20, 26), -1)
            cv2.putText(vis_bgr, tag, (tx, ty), font, font_scale, (255, 240, 150), 1, lineType=cv2.LINE_AA)
