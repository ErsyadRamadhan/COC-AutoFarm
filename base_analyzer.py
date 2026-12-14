"""Base Analyzer & Set-of-Mark (SoM) Spawn Point Generator for COC Auto Farm v3.

Analyzes a Clash of Clans scouting screenshot (any aspect ratio: 16:9, 21:9, 4:3)
to produce:
  - 16 ideal outer spawn points (P1..P16, rendered in GREEN) distributed across
    the 4 diamond edges of the village (NW, NE, SE, SW), safely clamped away from
    HUD buttons and the bottom troop bar.
  - 9 inner spell/core zone points (Z1..Z9, rendered in AMBER/GOLD) aligned to
    the village diamond for Rage/Freeze/Invis/Lightning/Overgrowth/Blimp targeting.
  - A visual renderer that highlights LLM-chosen points in BLUE with step order.
  - An offline Local Auto-Funnel planner for instant zero-API fallback.
"""
import math

import cv2
import numpy as np

CANON_W = 1280
CANON_H = 720

SIDE_POINTS = {
    "NW": ["P1", "P2", "P3", "P4"],
    "NE": ["P5", "P6", "P7", "P8"],
    "SE": ["P9", "P10", "P11", "P12"],
    "SW": ["P13", "P14", "P15", "P16"],
}

OUTER_POINT_IDS = tuple(pid for side in ("NW", "NE", "SE", "SW") for pid in SIDE_POINTS[side])
INNER_ZONE_IDS = ("Z1", "Z2", "Z3", "Z4", "Z5", "Z6", "Z7", "Z8", "Z9")
ALL_POINT_IDS = OUTER_POINT_IDS + INNER_ZONE_IDS

# Inner 3x3 diamond-aligned grid offsets (u, v) in [-1, 1] along diamond axes:
#   u: NW -> SE axis, v: SW -> NE axis
#   center = (0, 0) -> Z5 (Core / Town Hall zone)
_INNER_UV = {
    "Z1": (0.0, -0.52),    # North
    "Z2": (0.44, -0.26),   # North-East
    "Z3": (0.56, 0.08),    # East
    "Z4": (-0.44, -0.26),  # North-West
    "Z5": (0.0, 0.0),      # Core / Center
    "Z6": (0.38, 0.36),    # South-East
    "Z7": (-0.56, 0.08),   # West
    "Z8": (-0.38, 0.36),   # South-West
    "Z9": (0.0, 0.48),     # South
}

TROOP_TYPES = ("Troops", "Naga", "Balloon")
SIEGE_TYPES = ("Siege", "CC")
HERO_TYPES = ("Hero",)
SPELL_TYPES = ("Spells", "Spell")


def _detect_village_bounds(img_bgr):
    """Estimate village center (cx, cy) and horizontal/vertical half-axes (rx, ry) in native pixels.

    Uses HSV green/grass playfield segmentation when clearly visible, blended/clamped
    against reliable zoomed-out Clash of Clans diamond proportions so dark, snow,
    volcano, or desert sceneries remain 100% accurate.
    """
    h, w = img_bgr.shape[:2]

    # Reliable zoomed-out Clash of Clans diamond defaults (proportional to screen height
    # so 16:9 and 21:9 ultrawide both track the actual isometric diamond accurately).
    def_cx = w * 0.50
    def_cy = h * 0.455
    def_rx = min(w * 0.43, h * 0.75)
    def_ry = h * 0.42

    try:
        # Exclude HUD margins (top timer, bottom troop bar, extreme screen edges)
        y0, y1 = int(h * 0.05), int(h * 0.80)
        x0, x1 = int(w * 0.06), int(w * 0.94)
        roi = img_bgr[y0:y1, x0:x1]
        if roi.size > 0:
            # Downscale for ultra-fast (<5ms) segmentation
            small = cv2.resize(roi, (240, 140), interpolation=cv2.INTER_AREA)
            hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
            # Standard green/olive grass playfield (hue 25..78, sat >= 35, val >= 45)
            grass = (
                (hsv[:, :, 0] >= 25)
                & (hsv[:, :, 0] <= 78)
                & (hsv[:, :, 1] >= 35)
                & (hsv[:, :, 2] >= 45)
            ).astype(np.uint8) * 255
            k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
            grass = cv2.morphologyEx(grass, cv2.MORPH_CLOSE, k)
            grass = cv2.morphologyEx(grass, cv2.MORPH_OPEN, k)
            ys, xs = np.nonzero(grass)
            coverage = float(ys.size) / float(grass.size)
            # Only refine bounds if a coherent playfield was detected (18%..88% of ROI)
            if 0.18 <= coverage <= 0.88:
                sx = float(x1 - x0) / 240.0
                sy = float(y1 - y0) / 140.0
                gx_min = x0 + float(np.percentile(xs, 3)) * sx
                gx_max = x0 + float(np.percentile(xs, 97)) * sx
                gy_min = y0 + float(np.percentile(ys, 3)) * sy
                gy_max = y0 + float(np.percentile(ys, 97)) * sy
                est_cx = (gx_min + gx_max) * 0.5
                est_cy = (gy_min + gy_max) * 0.5
                est_rx = (gx_max - gx_min) * 0.49
                est_ry = (gy_max - gy_min) * 0.52
                # Blend conservatively and clamp inside safe screen envelope
                cx = max(w * 0.44, min(w * 0.56, def_cx * 0.55 + est_cx * 0.45))
                cy = max(h * 0.40, min(h * 0.50, def_cy * 0.55 + est_cy * 0.45))
                rx = max(def_rx * 0.88, min(def_rx * 1.06, def_rx * 0.55 + est_rx * 0.45))
                ry = max(def_ry * 0.88, min(def_ry * 1.05, def_ry * 0.55 + est_ry * 0.45))
                return cx, cy, rx, ry
    except Exception:
        pass

    return def_cx, def_cy, def_rx, def_ry


def _clamp_safe_native(px, py, w, h):
    """Ensure a spawn/target point never collides with CoC HUD or bottom troop bar."""
    # Safe outer screen frame (bottom ceiling 0.742 keeps spawns cleanly above Hero Equipment icons)
    nx = max(w * 0.06, min(w * 0.94, float(px)))
    ny = max(h * 0.06, min(h * 0.742, float(py)))

    # Avoid top-left Available Loot HUD (x < 24%, y < 34%)
    if nx < w * 0.24 and ny < h * 0.34:
        nx = max(nx, w * 0.24)

    # Avoid top-right Resource Storage HUD (x > 76%, y < 24%)
    if nx > w * 0.76 and ny < h * 0.24:
        ny = max(ny, h * 0.24)

    # Avoid bottom-left End Battle / Surrender / Boost Army buttons (x < 30%, y > 67%)
    if nx < w * 0.30 and ny > h * 0.67:
        ny = min(ny, h * 0.67)

    # Avoid bottom-right Next button (x > 76%, y > 60%)
    if nx > w * 0.76 and ny > h * 0.60:
        ny = min(ny, h * 0.60)

    ix, iy = int(round(nx)), int(round(ny))
    # Strictly guarantee canonical cy <= 534 (cleanly above Hero Equipment icons & bottom troop bar)
    max_iy = int(math.floor(534.0 * float(h) / float(CANON_H)))
    if iy > max_iy:
        iy = max_iy
    while iy > 0 and int(round(iy * CANON_H / float(h))) > 534:
        iy -= 1
    return ix, iy


def detect_red_area_mask(img_bgr, diamond_corners):
    """Detect Clash of Clans non-deployable Red Area (buildings + 1-tile halo + explicit red lines).

    Scenery-agnostic: works on classic grass, dark/night, snow, volcano, and desert sceneries
    by estimating open-border ground appearance directly from the 4 diamond perimeter strips.

    Returns:
      (red_mask, info_dict)
      - red_mask: binary uint8 (0/255) mask at native (h, w) resolution (255 = non-deployable).
      - info_dict: {
            "side_density": {"NW": float, "NE": float, "SE": float, "SW": float},
            "red_coverage_pct": float,
            "explicit_red_pct": float,
            "red_mask_contour": [[[x, y], ...], ...],  # simplified native contours
        }
    """
    h, w = img_bgr.shape[:2]
    empty_info = {
        "side_density": {"NW": 0.0, "NE": 0.0, "SE": 0.0, "SW": 0.0},
        "red_coverage_pct": 0.0,
        "explicit_red_pct": 0.0,
        "red_mask_contour": [],
    }
    if h == 0 or w == 0:
        return np.zeros((h, w), dtype=np.uint8), empty_info

    # Downscale to ~320px wide so total analyze_base() stays well under 60ms on 1920x1080
    w_s = min(w, 320)
    scale = float(w_s) / float(w)
    h_s = max(64, int(round(h * scale)))
    small = cv2.resize(img_bgr, (w_s, h_s), interpolation=cv2.INTER_AREA)

    # Village diamond polygon on downscaled canvas
    poly_s = np.array(
        [
            [int(round(diamond_corners[k][0] * scale)), int(round(diamond_corners[k][1] * scale))]
            for k in ("N", "E", "S", "W")
        ],
        dtype=np.int32,
    )
    diamond_mask_s = np.zeros((h_s, w_s), dtype=np.uint8)
    cv2.fillPoly(diamond_mask_s, [poly_s], 255)

    # Exclude HUD regions (End Battle / Loot / Storage / Next / bottom troop bar)
    hud_keep_s = np.full((h_s, w_s), 255, dtype=np.uint8)
    hud_keep_s[int(h_s * 0.79) :, :] = 0                                   # Bottom troop bar
    hud_keep_s[: int(h_s * 0.34), : int(w_s * 0.24)] = 0                   # Top-left Loot HUD
    hud_keep_s[: int(h_s * 0.24), int(w_s * 0.76) :] = 0                   # Top-right Storage HUD
    hud_keep_s[int(h_s * 0.67) :, : int(w_s * 0.30)] = 0                   # Bottom-left End Battle / Surrender
    hud_keep_s[int(h_s * 0.60) :, int(w_s * 0.76) :] = 0                   # Bottom-right Next button

    valid_mask_s = cv2.bitwise_and(diamond_mask_s, hud_keep_s)
    valid_bool = valid_mask_s > 0
    diamond_px = int(np.count_nonzero(diamond_mask_s))
    if diamond_px == 0 or not np.any(valid_bool):
        return np.zeros((h, w), dtype=np.uint8), empty_info

    # --- 1. Explicit CoC Red-Line detector (MyBot RedLine pattern) ---
    hsv_s = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    hue = hsv_s[:, :, 0]
    sat = hsv_s[:, :, 1]
    val = hsv_s[:, :, 2]
    explicit_bool = ((hue <= 10) | (hue >= 168)) & (sat >= 115) & (val >= 105) & valid_bool
    explicit_mask_s = (explicit_bool.astype(np.uint8)) * 255
    explicit_px = int(np.count_nonzero(explicit_mask_s))
    if explicit_px > 0:
        # Slightly thicken 1px downscaled red lines so perimeter stays continuous
        k_red = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        explicit_mask_s = cv2.dilate(explicit_mask_s, k_red, iterations=1)

    # --- 2. Scenery-Agnostic Implicit Building + 1-Tile Halo detector ---
    gray_s = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    gray_blur = cv2.GaussianBlur(gray_s, (3, 3), 0)
    gx = cv2.Sobel(gray_blur, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray_blur, cv2.CV_32F, 0, 1, ksize=3)
    grad_mag = cv2.magnitude(gx, gy)

    lab_s = cv2.cvtColor(small, cv2.COLOR_BGR2LAB).astype(np.float32)

    # Estimate open-border ground appearance from thin outer strips along the 4 diamond edges
    strip_px = max(6, int(round(min(w_s, h_s) * 0.08)))
    k_strip = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (strip_px * 2 + 1, strip_px * 2 + 1))
    inner_diamond_s = cv2.erode(diamond_mask_s, k_strip, iterations=1)
    border_strip = (diamond_mask_s > 0) & (inner_diamond_s == 0) & (hud_keep_s > 0)

    if np.count_nonzero(border_strip) < 25:
        border_strip = valid_bool

    border_grads = grad_mag[border_strip]
    low_grad_cut = float(np.percentile(border_grads, 30))
    ground_sample = border_strip & (grad_mag <= max(low_grad_cut, 15.0))
    if np.count_nonzero(ground_sample) < 15:
        ground_sample = border_strip

    ground_lab = np.median(lab_s[ground_sample], axis=0)
    lab_dist = np.linalg.norm(lab_s - ground_lab, axis=2)

    # Normalize Sobel gradient, Lab color distance, and local Canny edge density
    # relative to the detected open-border ground so classic grass, dark/night,
    # snow, underwater, and volcano sceneries all separate cleanly.
    g_lo = float(np.percentile(grad_mag[ground_sample], 80))
    g_hi = max(g_lo + 80.0, float(np.percentile(grad_mag[valid_bool], 85)))
    g_norm = np.clip((grad_mag - g_lo) / max(1.0, g_hi - g_lo), 0.0, 1.0)

    l_lo = float(np.percentile(lab_dist[ground_sample], 75))
    l_hi = max(l_lo + 24.0, float(np.percentile(lab_dist[valid_bool], 82)))
    l_norm = np.clip((lab_dist - l_lo) / max(1.0, l_hi - l_lo), 0.0, 1.0)

    canny_s = cv2.Canny(gray_blur, 90, 200)
    edge_density = cv2.boxFilter((canny_s > 0).astype(np.float32), -1, (5, 5))
    e_norm = np.clip(edge_density / 0.35, 0.0, 1.0)

    structure_score = 0.38 * e_norm + 0.32 * g_norm + 0.30 * l_norm
    implicit_s = ((structure_score >= 0.62) & valid_bool).astype(np.uint8) * 255

    # Morphologically close to fill building interiors, open small grass speckles
    k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    implicit_s = cv2.morphologyEx(implicit_s, cv2.MORPH_CLOSE, k_close)
    implicit_s = cv2.morphologyEx(implicit_s, cv2.MORPH_OPEN, k_open)

    # Dilate by ~1 CoC tile for CoC's 1-tile red spawn buffer
    halo_sz = max(5, int(round(min(w_s, h_s) * 0.02)))
    if halo_sz % 2 == 0:
        halo_sz += 1
    k_halo = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (halo_sz, halo_sz))
    implicit_halo_s = cv2.dilate(implicit_s, k_halo, iterations=1)

    # --- 3. Union explicit + implicit masks, mask strictly inside diamond ---
    combined_s = cv2.bitwise_or(explicit_mask_s, implicit_halo_s)
    combined_s = cv2.bitwise_and(combined_s, diamond_mask_s)

    # Per-side structural building density in each diamond quadrant
    cx_s = int(round((diamond_corners["W"][0] + diamond_corners["E"][0]) * 0.5 * scale))
    cy_s = int(round((diamond_corners["N"][1] + diamond_corners["S"][1]) * 0.5 * scale))
    cx_s = max(1, min(w_s - 1, cx_s))
    cy_s = max(1, min(h_s - 1, cy_s))

    quad_slices = {
        "NW": (slice(0, cy_s), slice(0, cx_s)),
        "NE": (slice(0, cy_s), slice(cx_s, w_s)),
        "SE": (slice(cy_s, h_s), slice(cx_s, w_s)),
        "SW": (slice(cy_s, h_s), slice(0, cx_s)),
    }
    side_density = {}
    for side, (ys, xs) in quad_slices.items():
        q_diamond = int(np.count_nonzero(diamond_mask_s[ys, xs]))
        q_red = int(np.count_nonzero(combined_s[ys, xs]))
        side_density[side] = round(float(q_red) / float(max(1, q_diamond)), 3)

    red_coverage_pct = round(100.0 * float(np.count_nonzero(combined_s)) / float(diamond_px), 2)
    explicit_red_pct = round(100.0 * float(explicit_px) / float(diamond_px), 2)

    # Extract simplified contours on downscaled mask and scale back to native coords
    contours_s, _ = cv2.findContours(combined_s, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    inv_sx = float(w) / float(w_s)
    inv_sy = float(h) / float(h_s)
    red_mask_contour = []
    min_area_s = max(12.0, (w_s * h_s) * 0.0004)
    for cnt in contours_s:
        if cv2.contourArea(cnt) < min_area_s:
            continue
        eps = max(1.0, 0.008 * cv2.arcLength(cnt, True))
        approx = cv2.approxPolyDP(cnt, eps, True)
        if len(approx) < 3:
            continue
        pts_native = [
            [
                max(0, min(w - 1, int(round(pt[0][0] * inv_sx)))),
                max(0, min(h - 1, int(round(pt[0][1] * inv_sy)))),
            ]
            for pt in approx
        ]
        red_mask_contour.append(pts_native)

    # Resize combined mask back to native (w, h) and mask strictly inside native diamond
    red_mask = cv2.resize(combined_s, (w, h), interpolation=cv2.INTER_NEAREST)
    poly_native = np.array(
        [
            [int(round(diamond_corners[k][0])), int(round(diamond_corners[k][1]))]
            for k in ("N", "E", "S", "W")
        ],
        dtype=np.int32,
    )
    diamond_mask_native = np.zeros((h, w), dtype=np.uint8)
    cv2.fillPoly(diamond_mask_native, [poly_native], 255)
    red_mask = cv2.bitwise_and(red_mask, diamond_mask_native)

    return red_mask, {
        "side_density": side_density,
        "red_coverage_pct": red_coverage_pct,
        "explicit_red_pct": explicit_red_pct,
        "red_mask_contour": red_mask_contour,
    }


def _push_point_outside_red_area(px, py, cx, cy, red_mask, w, h):
    """Push an outer spawn point outward along the center->point ray if it sits in the Red Area.

    Samples a small patch on red_mask around (px, py). If occupancy > 0.22, ray-marches
    outward away from (cx, cy) in 8 steps (up to ~14% of diamond radius) while clamping
    via _clamp_safe_native() (which also enforces canonical cy <= 534). Stops at the first
    point with occupancy <= 0.12 (or picks the lowest-occupancy point along the ray).

    Returns:
      (nx, ny, status, was_adjusted)
      where status is "safe" (<=0.12), "tight" (<=0.35), or "blocked" (>0.35).
    """
    ix, iy = _clamp_safe_native(px, py, w, h)
    if red_mask is None or red_mask.size == 0:
        return ix, iy, "safe", False

    mh, mw = red_mask.shape[:2]
    patch_r = max(6, int(round(min(mw, mh) * 0.012)))

    def _occupancy(x, y):
        x0 = max(0, x - patch_r)
        x1 = min(mw, x + patch_r + 1)
        y0 = max(0, y - patch_r)
        y1 = min(mh, y + patch_r + 1)
        patch = red_mask[y0:y1, x0:x1]
        if patch.size == 0:
            return 0.0
        return float(np.count_nonzero(patch)) / float(patch.size)

    def _status_for(occ):
        if occ <= 0.12:
            return "safe"
        if occ <= 0.35:
            return "tight"
        return "blocked"

    occ0 = _occupancy(ix, iy)
    if occ0 <= 0.22:
        return ix, iy, _status_for(occ0), False

    dx = float(ix) - float(cx)
    dy = float(iy) - float(cy)
    dist = math.hypot(dx, dy)
    if dist < 1e-6:
        ux, uy = 0.0, -1.0
        max_push = min(w, h) * 0.35 * 0.14
    else:
        ux, uy = dx / dist, dy / dist
        max_push = dist * 0.14

    best_x, best_y, best_occ = ix, iy, occ0
    for step in range(1, 9):
        frac = float(step) / 8.0
        cand_x = ix + ux * max_push * frac
        cand_y = iy + uy * max_push * frac
        nx, ny = _clamp_safe_native(cand_x, cand_y, w, h)
        occ = _occupancy(nx, ny)
        if occ < best_occ:
            best_x, best_y, best_occ = nx, ny, occ
        if occ <= 0.12:
            break

    was_adjusted = (best_x != ix) or (best_y != iy)
    return best_x, best_y, _status_for(best_occ), was_adjusted


def analyze_base(img_bgr, use_yolo=False, yolo_non_blocking=True):
    """Analyze a CoC scouting/battle BGR image and return a structured BaseMap dict.

    Returns dict with:
      - img_size: (w, h)
      - diamond_corners: {"N": (x,y), "E": (x,y), "S": (x,y), "W": (x,y)} (native px)
      - native_points: {"P1": (nx, ny), ..., "Z9": (nx, ny)}
      - points: {"P1": (cx, cy), ..., "Z9": (cx, cy)} in canonical 1280x720 coords
      - sides: SIDE_POINTS mapping
      - red_area_stats: {
            "safe_outer_count": int,
            "adjusted_points": [pids],
            "point_safety": {pid: "safe"|"tight"|"blocked"},
            "side_density": {"NW": float, "NE": float, "SE": float, "SW": float},
            "red_coverage_pct": float,
        }
      - red_mask_contour: list of simplified contours in native coords
    """
    if img_bgr is None or getattr(img_bgr, "size", 0) == 0:
        raise ValueError("Invalid empty image for base analysis")

    h, w = img_bgr.shape[:2]
    cx, cy, rx, ry = _detect_village_bounds(img_bgr)

    # 4 isometric diamond vertices in native coordinates
    north = (cx, max(h * 0.055, cy - ry))
    east = (min(w * 0.935, cx + rx), cy)
    south = (cx, min(h * 0.835, cy + ry))
    west = (max(w * 0.065, cx - rx), cy)

    diamond_corners = {
        "N": (int(round(north[0])), int(round(north[1]))),
        "E": (int(round(east[0])), int(round(east[1]))),
        "S": (int(round(south[0])), int(round(south[1]))),
        "W": (int(round(west[0])), int(round(west[1]))),
    }

    red_mask, red_info = detect_red_area_mask(img_bgr, diamond_corners)

    # Sample 4 evenly spaced spawn points along each edge (t = 0.16, 0.39, 0.61, 0.84)
    edge_defs = (
        ("NW", west, north),
        ("NE", north, east),
        ("SE", east, south),
        ("SW", south, west),
    )
    t_steps = (0.16, 0.39, 0.61, 0.84)

    native_points = {}
    canon_points = {}
    point_safety = {}
    adjusted_points = []

    for side, p_start, p_end in edge_defs:
        pids = SIDE_POINTS[side]
        for pid, t in zip(pids, t_steps):
            raw_x = p_start[0] + (p_end[0] - p_start[0]) * t
            raw_y = p_start[1] + (p_end[1] - p_start[1]) * t
            nx, ny, status, was_adjusted = _push_point_outside_red_area(
                raw_x, raw_y, cx, cy, red_mask, w, h
            )
            native_points[pid] = (nx, ny)
            canon_points[pid] = (
                int(round(nx * CANON_W / float(w))),
                int(round(ny * CANON_H / float(h))),
            )
            point_safety[pid] = status
            if was_adjusted:
                adjusted_points.append(pid)

    # Inner 9 spell / core zone points (Z1..Z9) kept tightly over base core/buildings
    # (Spells ignore CoC red areas, so no outward push is applied here.)
    for zid, (u, v) in _INNER_UV.items():
        raw_x = cx + u * rx * 0.74
        raw_y = cy + v * ry * 0.74
        nx, ny = _clamp_safe_native(raw_x, raw_y, w, h)
        native_points[zid] = (nx, ny)
        canon_points[zid] = (
            int(round(nx * CANON_W / float(w))),
            int(round(ny * CANON_H / float(h))),
        )

    safe_outer_count = sum(1 for pid in OUTER_POINT_IDS if point_safety.get(pid) == "safe")

    yolo_dets = []
    yolo_source = "none"
    yolo_ms = 0.0
    if use_yolo:
        try:
            from yolo_detector import detect_defenses

            yres = detect_defenses(
                img_bgr, canon_points=canon_points, non_blocking=bool(yolo_non_blocking)
            )
            yolo_dets = yres.get("detections") or []
            yolo_source = yres.get("source", "none")
            yolo_ms = float(yres.get("latency_ms", 0.0) or 0.0)
            for det in yolo_dets:
                marker = det.get("marker")
                if marker:
                    native_points[marker] = tuple(det["native_center"])
                    canon_points[marker] = tuple(det["canon_center"])
        except Exception:
            yolo_dets = []

    return {
        "img_size": (w, h),
        "diamond_corners": diamond_corners,
        "native_points": native_points,
        "points": canon_points,
        "sides": {k: list(v) for k, v in SIDE_POINTS.items()},
        "red_area_stats": {
            "safe_outer_count": safe_outer_count,
            "adjusted_points": adjusted_points,
            "point_safety": point_safety,
            "side_density": red_info["side_density"],
            "red_coverage_pct": red_info["red_coverage_pct"],
        },
        "red_mask_contour": red_info["red_mask_contour"],
        "yolo_detections": yolo_dets,
        "yolo_source": yolo_source,
        "yolo_latency_ms": yolo_ms,
    }


def render_annotated_image(
    img_bgr,
    base_map,
    selected_points=None,
    timeline=None,
    max_width=960,
):
    """Draw Set-of-Mark spawn points on a copy of img_bgr.

    - Unselected outer points P1..P16: bright GREEN dots + crisp dark pill label.
    - Unselected inner spell zones Z1..Z9: AMBER/GOLD diamonds + pill label.
    - Selected AI points (when provided): highlighted in vivid BLUE with larger ring
      so both LLM input (green/amber) and preview output (green -> blue) are crystal clear.
    """
    vis = img_bgr.copy()
    orig_h, orig_w = vis.shape[:2]
    scale = 1.0
    if max_width and orig_w > max_width:
        scale = float(max_width) / float(orig_w)
        vis = cv2.resize(
            vis,
            (int(round(orig_w * scale)), int(round(orig_h * scale))),
            interpolation=cv2.INTER_AREA,
        )

    selected_set = set(selected_points or [])
    # Optionally map point -> first step number for preview clarity
    point_step = {}
    if timeline:
        for step_idx, step in enumerate(timeline, start=1):
            for pid in step.get("points", []):
                if pid not in point_step:
                    point_step[pid] = step_idx

    # Draw subtle dashed/thin diamond guide connecting N-E-S-W
    corners = base_map.get("diamond_corners", {})
    if all(k in corners for k in ("N", "E", "S", "W")):
        pts = np.array(
            [
                [int(round(corners[k][0] * scale)), int(round(corners[k][1] * scale))]
                for k in ("N", "E", "S", "W")
            ],
            dtype=np.int32,
        )
        cv2.polylines(vis, [pts], isClosed=True, color=(80, 210, 120), thickness=1, lineType=cv2.LINE_AA)

    # Draw subtle crimson Red-Area perimeter BEFORE markers so blue/green/amber markers stay crisp
    red_contours = base_map.get("red_mask_contour") or []
    if red_contours:
        scaled_contours = []
        for cnt in red_contours:
            if len(cnt) < 3:
                continue
            arr = np.array(
                [[int(round(pt[0] * scale)), int(round(pt[1] * scale))] for pt in cnt],
                dtype=np.int32,
            )
            scaled_contours.append(arr)
        if scaled_contours:
            cv2.polylines(
                vis,
                scaled_contours,
                isClosed=True,
                color=(60, 60, 235),
                thickness=1,
                lineType=cv2.LINE_AA,
            )

    # Draw optional YOLO defense bounding boxes BEFORE markers so selected markers stay crisp
    yolo_dets = base_map.get("yolo_detections") or []
    if yolo_dets:
        try:
            from yolo_detector import draw_yolo_detections

            draw_yolo_detections(vis, yolo_dets, scale=scale)
        except Exception:
            pass

    native_pts = base_map.get("native_points", {})
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.44 if vis.shape[1] >= 800 else 0.36

    for pid, (nx, ny) in native_pts.items():
        px = int(round(nx * scale))
        py = int(round(ny * scale))
        is_inner = pid.startswith("Z")
        is_yolo_pt = pid.startswith("D")
        is_sel = pid in selected_set
        # Unselected D1..Dn markers are already drawn as clean cyan boxes by draw_yolo_detections
        if is_yolo_pt and not is_sel:
            continue

        if is_sel:
            # Vivid Blue (BGR) for AI-selected points
            fill_bgr = (246, 130, 59)      # #3B82F6
            ring_bgr = (255, 220, 140)
            text_bgr = (255, 235, 180)
            radius = 9
        elif is_inner:
            # Warm Amber/Gold for inner spell zones Z1..Z9
            fill_bgr = (65, 164, 217)      # #D9A441
            ring_bgr = (20, 24, 30)
            text_bgr = (120, 210, 250)
            radius = 7
        else:
            # Crisp Emerald Green for outer spawn points P1..P16
            fill_bgr = (92, 200, 62)       # vivid green
            ring_bgr = (20, 24, 30)
            text_bgr = (140, 250, 160)
            radius = 7

        cv2.circle(vis, (px, py), radius + 2, ring_bgr, -1, lineType=cv2.LINE_AA)
        cv2.circle(vis, (px, py), radius, fill_bgr, -1, lineType=cv2.LINE_AA)
        if is_sel:
            cv2.circle(vis, (px, py), radius + 4, (250, 175, 96), 2, lineType=cv2.LINE_AA)

        label = f"{pid}#{point_step[pid]}" if (is_sel and pid in point_step) else pid
        (tw, th), _ = cv2.getTextSize(label, font, font_scale, 1)
        lx = max(2, min(vis.shape[1] - tw - 8, px - tw // 2 - 3))
        ly = max(th + 6, py - radius - 6)
        cv2.rectangle(
            vis,
            (lx - 2, ly - th - 3),
            (lx + tw + 4, ly + 3),
            (18, 20, 26),
            -1,
        )
        cv2.rectangle(
            vis,
            (lx - 2, ly - th - 3),
            (lx + tw + 4, ly + 3),
            fill_bgr,
            1,
        )
        cv2.putText(
            vis, label, (lx + 1, ly), font, font_scale, text_bgr, 1, lineType=cv2.LINE_AA
        )

    return vis


def render_plan_overlay_image(img_bgr, base_map, plan=None, max_width=960):
    """Render a TrophyCoach-inspired visual tactical overlay on top of the base screenshot.

    Combines YOLO defense markers + Set-of-Mark selected points with:
      1. Bold gold directional attack arrow from `attack_side` core entry toward Town Hall (or Z5).
      2. Forward spell corridor connector linking chronological spell target zones/markers.
      3. Numbered gold circular step badges (`1`, `2`, `3`...) for key deploy phases.
      4. Compact top-left tactical call banner (source, side, archetype/layout).
    """
    plan_dict = plan if isinstance(plan, dict) else {}
    timeline = plan_dict.get("timeline") or []
    selected_points = plan_dict.get("selected_points") or []
    vis = render_annotated_image(
        img_bgr,
        base_map,
        selected_points=selected_points,
        timeline=timeline,
        max_width=max_width,
    )
    if vis is None or not isinstance(base_map, dict):
        return vis

    h_orig, w_orig = img_bgr.shape[:2]
    scale = float(vis.shape[1]) / float(max(1, w_orig))
    native_pts = base_map.get("native_points") or {}
    if not native_pts:
        return vis

    def _pt_px(pid):
        xy = native_pts.get(str(pid or "").strip().upper())
        if not xy or len(xy) < 2:
            return None
        return (int(round(float(xy[0]) * scale)), int(round(float(xy[1]) * scale)))

    side = str(plan_dict.get("attack_side") or "").strip().upper()
    if side not in SIDE_POINTS:
        side = "NW"
    core_ids = SIDE_POINTS[side][1:3]
    c_a = _pt_px(core_ids[0])
    c_b = _pt_px(core_ids[1])
    if c_a and c_b:
        start_xy = ((c_a[0] + c_b[0]) // 2, (c_a[1] + c_b[1]) // 2)
    else:
        start_xy = c_a or c_b

    # Target: YOLO Town Hall if present, else Z5 center
    target_xy = None
    for det in base_map.get("yolo_detections") or []:
        if not isinstance(det, dict):
            continue
        if str(det.get("class", "")).strip().lower() == "town_hall":
            nc = det.get("native_center")
            if isinstance(nc, (list, tuple)) and len(nc) >= 2:
                target_xy = (int(round(float(nc[0]) * scale)), int(round(float(nc[1]) * scale)))
                break
    if target_xy is None:
        target_xy = _pt_px("Z5")

    # 1. Draw subtle translucent spell corridor path (chronological inner/D targets)
    spell_px_chain = []
    for st in timeline:
        if not isinstance(st, dict) or str(st.get("action", "deploy")).strip().lower() != "deploy":
            continue
        for pid in st.get("points") or []:
            up = str(pid).strip().upper()
            if up.startswith("Z") or up.startswith("D"):
                px_pt = _pt_px(up)
                if px_pt and (not spell_px_chain or spell_px_chain[-1] != px_pt):
                    spell_px_chain.append(px_pt)
    if len(spell_px_chain) >= 2:
        overlay = vis.copy()
        for p1, p2 in zip(spell_px_chain, spell_px_chain[1:]):
            cv2.line(overlay, p1, p2, (255, 195, 70), 3, lineType=cv2.LINE_AA)
        for p_sp in spell_px_chain:
            cv2.circle(overlay, p_sp, 18, (235, 150, 255), 2, lineType=cv2.LINE_AA)
        cv2.addWeighted(overlay, 0.48, vis, 0.52, 0.0, vis)

    # 2. Bold gold directional attack arrow ("Where the attack goes in")
    if start_xy and target_xy and start_xy != target_xy:
        cv2.arrowedLine(
            vis, start_xy, target_xy, (18, 22, 30), 7, tipLength=0.13, line_type=cv2.LINE_AA
        )
        cv2.arrowedLine(
            vis, start_xy, target_xy, (42, 200, 250), 3, tipLength=0.13, line_type=cv2.LINE_AA
        )

    # 3. Numbered gold step badges (1, 2, 3...) at first deploy occurrence of each point
    font = cv2.FONT_HERSHEY_SIMPLEX
    badged_pts = set()
    badge_num = 1
    for st in timeline:
        if not isinstance(st, dict) or str(st.get("action", "deploy")).strip().lower() != "deploy":
            continue
        pts = st.get("points") or []
        if not pts:
            continue
        anchor_id = str(pts[0]).strip().upper()
        if anchor_id in badged_pts:
            continue
        anchor_px = _pt_px(anchor_id)
        if not anchor_px:
            continue
        badged_pts.add(anchor_id)
        bx = min(vis.shape[1] - 16, anchor_px[0] + 15)
        by = min(vis.shape[0] - 16, anchor_px[1] + 12)
        cv2.circle(vis, (bx, by), 11, (18, 22, 30), -1, lineType=cv2.LINE_AA)
        cv2.circle(vis, (bx, by), 9, (42, 200, 250), -1, lineType=cv2.LINE_AA)
        lbl = str(badge_num)
        (tw, th), _ = cv2.getTextSize(lbl, font, 0.44, 1)
        cv2.putText(
            vis,
            lbl,
            (bx - tw // 2, by + th // 2),
            font,
            0.44,
            (18, 22, 30),
            2,
            lineType=cv2.LINE_AA,
        )
        badge_num += 1
        if badge_num > 9:
            break

    # 4. Compact top-left Tactical Call banner
    call_text = str(plan_dict.get("tactical_call") or "").replace("\u2014", "-").strip()
    if not call_text:
        arch = str(plan_dict.get("archetype") or "").replace("\u2014", "-").strip()
        call_text = f"{side} Attack Plan" + (f" | {arch}" if arch else "")
    banner_txt = f"CALL: {call_text[:74]}"
    (btw, bth), _ = cv2.getTextSize(banner_txt, font, 0.48, 1)
    bx0, by0 = 10, 10
    bx1 = min(vis.shape[1] - 10, bx0 + btw + 18)
    by1 = by0 + bth + 14
    overlay_b = vis.copy()
    cv2.rectangle(overlay_b, (bx0, by0), (bx1, by1), (16, 20, 28), -1)
    cv2.addWeighted(overlay_b, 0.80, vis, 0.20, 0.0, vis)
    cv2.rectangle(vis, (bx0, by0), (bx1, by1), (42, 200, 250), 1)
    cv2.putText(
        vis,
        banner_txt,
        (bx0 + 9, by1 - 6),
        font,
        0.48,
        (95, 225, 255),
        1,
        lineType=cv2.LINE_AA,
    )

    return vis


def _pick_best_offline_side(img_bgr, base_map):
    """Heuristic offline side scorer across all 4 diamond sides (NW, NE, SE, SW).

    Prefers precomputed red-area structural `side_density` (blended with outer spawn safety)
    so progress/art bases with clustered buildings on one side are approached where buildings
    actually sit, while giving NW/NE a small tie-break bonus away from the bottom troop bar.
    Falls back to Canny edge density if `side_density` is unavailable.
    """
    side_bonus = {"NW": 1.06, "NE": 1.06, "SE": 1.0, "SW": 1.0}

    # Primary: use red_area_stats["side_density"] when available
    red_stats = (base_map or {}).get("red_area_stats") or {}
    side_density = red_stats.get("side_density") or {}
    if side_density and any(float(side_density.get(s, 0.0)) > 0.0 for s in ("NW", "NE", "SE", "SW")):
        point_safety = red_stats.get("point_safety") or {}
        best_side = "NW"
        best_score = -1.0
        for side in ("NW", "NE", "SE", "SW"):
            dens = float(side_density.get(side, 0.0))
            safe_cnt = sum(1 for pid in SIDE_POINTS[side] if point_safety.get(pid, "safe") == "safe")
            safe_factor = 0.75 + 0.25 * (safe_cnt / 4.0)
            score = dens * side_bonus[side] * safe_factor
            if score > best_score:
                best_score = score
                best_side = side
        return best_side

    if img_bgr is None or getattr(img_bgr, "size", 0) == 0:
        return "NW"
    try:
        gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(gray, 70, 160)
        h, w = edges.shape[:2]
        r = max(18, int(min(w, h) * 0.09))
        side_zone = {"NW": "Z4", "NE": "Z2", "SE": "Z6", "SW": "Z8"}
        best_side = "NW"
        best_score = -1.0
        for side, zid in side_zone.items():
            zx, zy = base_map["native_points"][zid]
            patch = edges[max(0, zy - r) : min(h, zy + r), max(0, zx - r) : min(w, zx + r)]
            score = (float(patch.mean()) if patch.size else 0.0) * side_bonus[side]
            if score > best_score:
                best_score = score
                best_side = side
        return best_side
    except Exception:
        return "NW"


def _spell_path_for_side(side):
    """Return ordered inner zones strictly along the forward troop push corridor (entry -> core -> exit)."""
    paths = {
        "NW": ["Z4", "Z1", "Z5", "Z6", "Z7", "Z9"],
        "NE": ["Z2", "Z1", "Z5", "Z8", "Z3", "Z9"],
        "SE": ["Z6", "Z3", "Z5", "Z4", "Z9", "Z2"],
        "SW": ["Z8", "Z7", "Z5", "Z2", "Z9", "Z4"],
    }
    return paths.get(side, paths["NW"])


def build_local_funnel_plan(
    base_map,
    slots,
    img_bgr=None,
    preferred_side=None,
    slot_limit=None,
    include_abilities=False,
):
    """Build a reliable, human-like offline Auto-Funnel Battle Timeline using base_map.

    Strategy:
      1. Lightning/Earthquake zap spells at t=0.0s.
      2. Funnel endpoints (outer 2 points of chosen side) at t=0.0s.
      3. Core troops across middle 2 points at t=2.2s.
      4. Siege / CC at center of attack line at t=3.2s.
      5. Heroes behind core at t=3.8s (+ smart role-appropriate abilities for ALL deployed Heroes when include_abilities=True).
      6. Spells: stagger Freeze/Invis/Overgrowth/Poison and Totem/Ice Block/Skeleton TB spells on inner core/heavy defenses
         (qty=1 spaced 4.5s apart) and spread Haste/Rage/Heal across progressive zones along the push trajectory.
    """
    side = preferred_side if preferred_side in SIDE_POINTS else _pick_best_offline_side(img_bgr, base_map)
    side_pts = SIDE_POINTS[side]
    funnel_pts = [side_pts[0], side_pts[3]]
    core_pts = [side_pts[1], side_pts[2]]
    entry_zone = {"NW": "Z4", "NE": "Z2", "SE": "Z6", "SW": "Z8"}[side]

    limit = len(slots) if slot_limit is None else min(len(slots), int(slot_limit))
    timeline = []
    selected = []

    def _add_sel(pts):
        for p in pts:
            if p not in selected:
                selected.append(p)

    # 1. Troops: first troop slot does funnel (2-4 units) then core push; extra troop slots join core
    troop_entries = [
        (i + 1, s) for i, s in enumerate(slots[:limit]) if s.get("type") in TROOP_TYPES
    ]
    t_cur = 0.0
    main_troop_t = 0.0
    for idx_in_phase, (slot_num, s) in enumerate(troop_entries):
        try:
            qty = max(1, int(s.get("qty", 1)))
        except (ValueError, TypeError):
            qty = 1
        unit_lbl = s.get("ai_unit") or s.get("type", "Troops")
        if idx_in_phase == 0 and qty >= 4:
            funnel_qty = min(4, max(2, qty // 4))
            core_qty = qty - funnel_qty
            timeline.append({
                "t": round(t_cur, 2),
                "slot": slot_num,
                "action": "deploy",
                "style": "corners",
                "points": list(funnel_pts),
                "qty": funnel_qty,
                "note": f"Funnel {unit_lbl} ({side} corners)",
            })
            _add_sel(funnel_pts)
            t_cur += 2.2
            main_troop_t = round(t_cur, 2)
            timeline.append({
                "t": round(t_cur, 2),
                "slot": slot_num,
                "action": "deploy",
                "style": "line",
                "points": list(core_pts),
                "qty": core_qty,
                "note": f"Core push {unit_lbl} ({side} center)",
            })
            _add_sel(core_pts)
            t_cur += 1.0
        else:
            if idx_in_phase == 0:
                main_troop_t = round(t_cur, 2)
            timeline.append({
                "t": round(t_cur, 2),
                "slot": slot_num,
                "action": "deploy",
                "style": "line" if qty >= 3 else "point",
                "points": list(core_pts),
                "qty": qty,
                "note": f"Support push {unit_lbl}",
            })
            _add_sel(core_pts)
            t_cur += 0.6

    # 2. Siege / CC
    siege_entries = [
        (i + 1, s) for i, s in enumerate(slots[:limit]) if s.get("type") in SIEGE_TYPES
    ]
    for slot_num, s in siege_entries:
        try:
            qty = max(1, int(s.get("qty", 1)))
        except (ValueError, TypeError):
            qty = 1
        unit_lbl = s.get("ai_unit") or s.get("type", "Siege")
        timeline.append({
            "t": round(t_cur, 2),
            "slot": slot_num,
            "action": "deploy",
            "style": "point",
            "points": [core_pts[0]],
            "qty": qty,
            "note": f"Deploy {unit_lbl} toward core",
        })
        _add_sel([core_pts[0]])
        t_cur += 0.6

    # 3. Heroes (role-aware placement + smart abilities for ALL Heroes when include_abilities=True)
    hero_entries = [
        (i + 1, s) for i, s in enumerate(slots[:limit]) if s.get("type") in HERO_TYPES
    ]
    deployed_heroes_meta = []
    for h_idx, (slot_num, s) in enumerate(hero_entries):
        unit_lbl = str(s.get("ai_unit") or "Hero").strip()
        u_low = unit_lbl.lower()
        raw_eq = s.get("equipment") or ()
        if isinstance(raw_eq, str):
            eq_blob = raw_eq.lower()
        elif isinstance(raw_eq, (list, tuple)):
            eq_blob = " ".join(str(e or "").lower() for e in raw_eq)
        else:
            eq_blob = ""
        is_rc = ("royal champion" in u_low or "champion" in u_low or u_low == "rc")
        is_flank = ("king" in u_low or u_low == "bk" or "queen" in u_low or u_low == "aq")
        if is_rc and "rocket spear" not in eq_blob:
            pt = funnel_pts[-1]
            t_hero = round(max(t_cur, 7.0), 2)
            note = f"Deploy {unit_lbl} backend flank"
        elif is_flank or is_rc:
            pt = funnel_pts[h_idx % len(funnel_pts)]
            t_hero = round(t_cur, 2)
            note = f"Deploy {unit_lbl} on flank"
        else:
            pt = core_pts[h_idx % len(core_pts)]
            t_hero = round(t_cur, 2)
            note = f"Deploy {unit_lbl} behind core"
        timeline.append({
            "t": t_hero,
            "slot": slot_num,
            "action": "deploy",
            "style": "point",
            "points": [pt],
            "qty": 1,
            "note": note,
        })
        _add_sel([pt])
        deployed_heroes_meta.append((slot_num, unit_lbl, u_low, t_hero, eq_blob))
        if not (is_rc and "rocket spear" not in eq_blob):
            t_cur += 0.45

    if include_abilities and deployed_heroes_meta:
        for slot_num, unit_lbl, u_low, deploy_t, eq_blob in deployed_heroes_meta:
            if ("warden" in u_low and "apprentice" not in u_low) or u_low == "gw":
                if "fireball" in eq_blob and "eternal tome" not in eq_blob:
                    ab_t = round(min(90.0, deploy_t + 2.5), 2)
                    ab_note = f"Activate {unit_lbl} Fireball"
                else:
                    ab_t = round(min(90.0, max(deploy_t + 7.0, main_troop_t + 8.5, 11.5)), 2)
                    ab_note = f"Activate {unit_lbl} Eternal Tome"
            elif "queen" in u_low or u_low == "aq":
                if "giant arrow" in eq_blob:
                    ab_t = round(min(90.0, deploy_t + 0.8), 2)
                    ab_note = f"Activate {unit_lbl} Giant Arrow"
                else:
                    ab_t = round(min(90.0, max(deploy_t + 9.0, main_troop_t + 9.5)), 2)
                    ab_note = f"Activate {unit_lbl} ability"
            elif "king" in u_low or u_low == "bk":
                if "earthquake boots" in eq_blob or "eq boots" in eq_blob or "eqboots" in eq_blob:
                    ab_t = round(min(90.0, deploy_t + 2.5), 2)
                    ab_note = f"Activate {unit_lbl} Earthquake Boots"
                else:
                    ab_t = round(min(90.0, max(deploy_t + 8.5, main_troop_t + 9.0)), 2)
                    ab_note = f"Activate {unit_lbl} ability"
            elif "royal champion" in u_low or "champion" in u_low or u_low == "rc":
                if "rocket spear" in eq_blob:
                    ab_t = round(min(90.0, deploy_t + 1.0), 2)
                    ab_note = f"Activate {unit_lbl} Rocket Spear"
                else:
                    ab_t = round(min(90.0, max(deploy_t + 8.0, main_troop_t + 10.0)), 2)
                    ab_note = f"Activate {unit_lbl} ability"
            else:
                hero_name = unit_lbl if u_low not in ("", "auto") else "Hero"
                ab_t = round(min(90.0, max(deploy_t + 8.5, main_troop_t + 9.0)), 2)
                ab_note = f"Activate {hero_name} ability"
            timeline.append({
                "t": ab_t,
                "slot": slot_num,
                "action": "ability",
                "points": [],
                "qty": 1,
                "note": ab_note,
            })

    # 4. Spells:
    #    - Lightning/Earthquake at t=0.0s
    #    - Totem/Ice Block/Skeleton TB spells routed STRICTLY onto inner heavy defenses (D1..Dn) or core Z5/forward path
    #    - Freeze/Invisibility/Overgrowth/Poison/Revive staggered qty=1 spaced 4.5s apart
    #    - Haste/Rage/Heal locked strictly to the 4-zone forward troop push corridor
    spell_entries = [
        (i + 1, s) for i, s in enumerate(slots[:limit]) if s.get("type") in SPELL_TYPES
    ]
    if spell_entries:
        path_zones = _spell_path_for_side(side)
        buff_corridor = path_zones[:4]
        core_first_tb_zones = ["Z5"] + [z for z in buff_corridor if z != "Z5"]
        tb_d_targets = []
        if isinstance(base_map, dict) and isinstance(base_map.get("yolo_detections"), list):
            tb_prio = {
                "monolith": 100,
                "air_defense": 98,
                "inferno": 96,
                "scattershot": 94,
                "town_hall": 92,
                "eagle": 90,
                "firespitter": 86,
            }
            ranked_d = []
            bm_pts = base_map.get("points") or {}
            for det in base_map["yolo_detections"]:
                if not isinstance(det, dict):
                    continue
                mk = str(det.get("marker", "") or "").strip().upper()
                if not (mk.startswith("D") and mk[1:].isdigit() and mk in bm_pts):
                    continue
                cls_low = str(det.get("class", "") or "").strip().lower()
                ranked_d.append((-tb_prio.get(cls_low, int(det.get("priority", 10) or 10)), int(mk[1:]), mk))
            ranked_d.sort()
            tb_d_targets = [mk for _, _, mk in ranked_d]
        tb_zone_pool = tb_d_targets + [z for z in core_first_tb_zones if z not in tb_d_targets]

        t_spell_base = max(t_cur + 1.2, 5.2)
        for sp_idx, (slot_num, s) in enumerate(spell_entries):
            try:
                qty = max(1, int(s.get("qty", 1)))
            except (ValueError, TypeError):
                qty = 1
            unit_lbl = str(s.get("ai_unit") or "Spells").strip()
            low_u = unit_lbl.lower()
            is_lightning = "lightning" in low_u or "earthquake" in low_u
            is_tb = any(
                k in low_u
                for k in (
                    "totem",
                    "wall spell",
                    "wall_spell",
                    "spell tembok",
                    "tembok",
                    "ice block",
                    "ice_block",
                    "iceblock",
                    "skeleton",
                    "skelly",
                )
            )
            is_control = any(k in low_u for k in ("freeze", "invis", "overgrowth", "poison", "revive"))
            is_buff = any(k in low_u for k in ("haste", "rage", "heal"))
            zone_pool = buff_corridor if is_buff else path_zones

            if is_lightning:
                z_pt = zone_pool[sp_idx % len(zone_pool)]
                timeline.append({
                    "t": 0.0,
                    "slot": slot_num,
                    "action": "deploy",
                    "style": "point",
                    "points": [z_pt],
                    "qty": qty,
                    "note": f"Drop {unit_lbl} on {z_pt}",
                })
                _add_sel([z_pt])
            elif is_tb:
                tb_base = max(t_spell_base + sp_idx * 1.4, main_troop_t + 2.5)
                for wave in range(qty):
                    z_pt = tb_zone_pool[wave % len(tb_zone_pool)]
                    t_wave = round(min(90.0, tb_base + wave * 4.5), 2)
                    timeline.append({
                        "t": t_wave,
                        "slot": slot_num,
                        "action": "deploy",
                        "style": "point",
                        "points": [z_pt],
                        "qty": 1,
                        "note": f"Drop {unit_lbl} TB #{wave + 1} on {z_pt}",
                    })
                    _add_sel([z_pt])
            elif is_control:
                ctrl_base = t_spell_base + sp_idx * 1.4
                if "poison" in low_u:
                    ctrl_base = max(ctrl_base, 8.0)
                elif "revive" in low_u:
                    ctrl_base = max(ctrl_base, 16.0)
                for wave in range(qty):
                    z_pt = zone_pool[(sp_idx + wave) % len(zone_pool)]
                    t_wave = round(ctrl_base + wave * 4.5, 2)
                    timeline.append({
                        "t": t_wave,
                        "slot": slot_num,
                        "action": "deploy",
                        "style": "point",
                        "points": [z_pt],
                        "qty": 1,
                        "note": f"Stagger {unit_lbl} #{wave + 1} on {z_pt}",
                    })
                    _add_sel([z_pt])
            elif qty == 1:
                z_pt = zone_pool[sp_idx % len(zone_pool)]
                timeline.append({
                    "t": round(t_spell_base + sp_idx * 1.6, 2),
                    "slot": slot_num,
                    "action": "deploy",
                    "style": "point",
                    "points": [z_pt],
                    "qty": 1,
                    "note": f"Drop {unit_lbl} on {z_pt}",
                })
                _add_sel([z_pt])
            else:
                remaining = qty
                wave = 0
                per_wave = 2 if ("haste" in low_u or qty >= 6) else 1
                while remaining > 0:
                    w_qty = min(per_wave, remaining)
                    if is_buff:
                        if w_qty >= 2:
                            z_a = zone_pool[(wave * 2) % len(zone_pool)]
                            z_b = zone_pool[(wave * 2 + 1) % len(zone_pool)]
                            pts = [z_a, z_b] if z_a != z_b else [z_a]
                        else:
                            pts = [zone_pool[wave % len(zone_pool)]]
                    else:
                        if w_qty >= 2:
                            z_a = zone_pool[(sp_idx + wave * 2) % len(zone_pool)]
                            z_b = zone_pool[(sp_idx + wave * 2 + 1) % len(zone_pool)]
                            pts = [z_a, z_b] if z_a != z_b else [z_a]
                        else:
                            pts = [zone_pool[(sp_idx + wave) % len(zone_pool)]]
                    t_wave = round(t_spell_base + sp_idx * 1.4 + wave * 2.8, 2)
                    timeline.append({
                        "t": t_wave,
                        "slot": slot_num,
                        "action": "deploy",
                        "style": "point",
                        "points": pts,
                        "qty": w_qty,
                        "note": f"Spread {unit_lbl} wave {wave + 1} ({'/'.join(pts)})",
                    })
                    _add_sel(pts)
                    remaining -= w_qty
                    wave += 1

    timeline.sort(key=lambda item: item["t"])

    return {
        "source": "local_funnel",
        "analysis": f"Local Auto-Funnel dari sisi {side}: funnel {funnel_pts[0]}/{funnel_pts[1]} -> core {core_pts[0]}/{core_pts[1]} -> spell {entry_zone}/Z5.",
        "attack_side": side,
        "selected_points": selected,
        "timeline": timeline,
        "base_map": base_map,
        "latency_ms": 0.0,
        "error": "",
    }
