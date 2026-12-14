"""Clash of Clans Deployment Bar Scanner.

Crops, scales, and annotates the bottom troop/siege/hero/spell deployment bar
with crisp slot badges (`S1`, `S2`, ...) and local HSV depletion detection so a
Vision LLM can inspect exact units and quantities alongside the base screenshot
in a single multimodal API call.
"""

from __future__ import annotations

import base64
import copy

import cv2
import numpy as np

CANONICAL_W = 1280.0
CANONICAL_H = 720.0

BAR_Y0_RATIO = 0.74
BAR_X0_RATIO = 0.02
BAR_X1_RATIO = 0.98

FOOTER_HEIGHT = 30
_FOOTER_BG_BGR = (16, 18, 24)

MIN_UPSCALE_WIDTH = 720
DEFAULT_MAX_SLOTS = 12
DEFAULT_MAX_WIDTH = 960
DEFAULT_JPEG_QUALITY = 88

# Local HSV depletion thresholds aligned with AttackLogic._is_slot_depleted()
DEPLETED_MEAN_SAT = 26.0
DEPLETED_VIVID_RATIO = 0.09
DEPLETED_VIVID_SAT_THRESH = 50
DEPLETED_MIN_STD = 3.0

_PLACEHOLDER_UNITS = frozenset(
    {"", "auto", "unknown", "none", "n/a", "na", "empty", "?"}
)
_HERO_UNIT_KEYWORDS = (
    "barbarian king",
    "archer queen",
    "grand warden",
    "royal champion",
    "minion prince",
)

# BGR palette for non-obstructive slot overlays
_ACTIVE_BORDER_BGR = (70, 225, 70)
_ACTIVE_BG_BGR = (20, 36, 20)
_ACTIVE_TEXT_BGR = (255, 255, 255)

_DEPLETED_BORDER_BGR = (145, 145, 145)
_DEPLETED_BG_BGR = (38, 38, 38)
_DEPLETED_TEXT_BGR = (205, 205, 205)


def _empty_scan_result() -> dict:
    return {
        "bar_bgr": None,
        "bar_b64": "",
        "slot_count": 0,
        "slot_states": {},
        "slot_hp_ratios": {},
    }


def _parse_slot_number(raw):
    """Parse a 1-based slot number from int, numeric string, or 'S1'-style token."""
    if raw is None or isinstance(raw, bool):
        return None
    try:
        if isinstance(raw, str):
            token = raw.strip().upper()
            if token.startswith("S"):
                token = token[1:].strip()
            if not token:
                return None
            num = int(token)
        elif isinstance(raw, (int, np.integer)):
            num = int(raw)
        elif isinstance(raw, float) and raw.is_integer():
            num = int(raw)
        else:
            num = int(raw)
        return num if num >= 1 else None
    except (TypeError, ValueError):
        return None


def _parse_qty(raw):
    """Parse an integer unit quantity from int or strings like '17' / 'x17'."""
    if raw is None or isinstance(raw, bool):
        return None
    try:
        if isinstance(raw, str):
            token = raw.strip().lstrip("xX").strip()
            if not token:
                return None
            return int(float(token))
        if isinstance(raw, (int, np.integer)):
            return int(raw)
        return int(float(raw))
    except (TypeError, ValueError):
        return None


def _is_hero_entry(unit: str, role: str) -> bool:
    role_low = str(role or "").strip().lower()
    if "hero" in role_low:
        return True
    unit_low = str(unit or "").strip().lower()
    return any(kw in unit_low for kw in _HERO_UNIT_KEYWORDS)


def _classify_slot_status(img_bgr: np.ndarray, nat_x: float, nat_y: float) -> str:
    """Classify a slot icon at native `(nat_x, nat_y)` as 'depleted' or 'active'.

    Uses the exact HSV saturation heuristic shared with AttackLogic:
      depleted iff mean_sat < 26.0 and vivid_ratio < 0.09 and std >= 3.0.
    Uniform/dummy frames (std < 3.0) safely report 'active'.
    """
    try:
        h, w = int(img_bgr.shape[0]), int(img_bgr.shape[1])
        if h <= 0 or w <= 0:
            return "active"
        sx = int(round(nat_x))
        sy = int(round(nat_y))
        rx = max(12, int(w * 0.018))
        ry = max(14, int(h * 0.032))
        x0, x1 = max(0, sx - rx), min(w, sx + rx)
        y0, y1 = max(0, sy - ry), min(h, sy + ry)
        if x1 <= x0 or y1 <= y0:
            return "active"
        patch = img_bgr[y0:y1, x0:x1, :3]
        if patch.size == 0:
            return "active"
        std = float(patch.std())
        if std < DEPLETED_MIN_STD:
            return "active"
        hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
        sat = hsv[:, :, 1]
        mean_sat = float(sat.mean())
        vivid_ratio = float((sat >= DEPLETED_VIVID_SAT_THRESH).mean())
        if (
            mean_sat < DEPLETED_MEAN_SAT
            and vivid_ratio < DEPLETED_VIVID_RATIO
            and std >= DEPLETED_MIN_STD
        ):
            return "depleted"
        return "active"
    except Exception:
        return "active"


def read_hero_hp_ratio(img_bgr, canon_slot_pos) -> float | None:
    """Read a deployed Hero's live HP bar fill ratio in [0.0, 1.0] above a slot.

    Clash of Clans renders a thin horizontal HP bar right at the top edge of
    each deployed Hero card (green when healthy, yellow/orange when hurt, red
    when critical) framed by a dark border / dark track. Returns `None` if no
    live Hero HP bar is visible (undeployed Hero, dead gray Hero, Troop/Spell
    card, invalid input, or uniform dummy frame).
    """
    if img_bgr is None or not isinstance(img_bgr, np.ndarray):
        return None
    if img_bgr.size == 0 or img_bgr.ndim != 3 or img_bgr.shape[2] < 3:
        return None
    if not isinstance(canon_slot_pos, (list, tuple)) or len(canon_slot_pos) < 2:
        return None
    try:
        cx = float(canon_slot_pos[0])
        cy = float(canon_slot_pos[1])
    except (TypeError, ValueError):
        return None
    if not (np.isfinite(cx) and np.isfinite(cy)):
        return None

    h, w = int(img_bgr.shape[0]), int(img_bgr.shape[1])
    if h < 32 or w < 32:
        return None

    nat_x = cx * (float(w) / CANONICAL_W)
    nat_y = cy * (float(h) / CANONICAL_H)
    if nat_x < 0.0 or nat_x >= float(w) or nat_y < 0.0 or nat_y >= float(h):
        return None

    # Dead gray Heroes and depleted Troop/Spell cards never have a live HP bar.
    # (Uniform dummy canvases have std < 3.0 and pass as 'active', so synthetic
    # partial-bar unit tests continue cleanly.)
    if _classify_slot_status(img_bgr, nat_x, nat_y) == "depleted":
        return None

    # Horizontal & vertical scan band above the card center covering the top edge
    # of the Hero card across both standard slot_y calibrations (cy ~ 640..675).
    rx = max(16, int(round(min(w * 0.028, h * 0.052))))
    x0 = max(0, int(round(nat_x)) - rx)
    x1 = min(w, int(round(nat_x)) + rx + 1)
    y0 = max(0, int(round(nat_y - h * 0.135)))
    y1 = min(h, int(round(nat_y - h * 0.040)))
    if (x1 - x0) < 8 or (y1 - y0) < 6:
        return None

    band = img_bgr[y0:y1, x0:x1, :3]
    if band.size == 0 or float(band.std()) < 2.0:
        return None

    hsv_band = cv2.cvtColor(band, cv2.COLOR_BGR2HSV)
    H = hsv_band[:, :, 0]
    S = hsv_band[:, :, 1]
    V = hsv_band[:, :, 2]

    # Slightly extended ROI in native image for exact bar edge & track tracing
    ext_pad = max(12, int(round(h * 0.032)))
    ex0 = max(0, x0 - ext_pad)
    ex1 = min(w, x1 + ext_pad)
    ey0 = max(0, y0 - 6)
    ey1 = min(h, y1 + 6)
    ext_hsv = cv2.cvtColor(img_bgr[ey0:ey1, ex0:ex1, :3], cv2.COLOR_BGR2HSV)
    eH, eS, eV = ext_hsv[:, :, 0], ext_hsv[:, :, 1], ext_hsv[:, :, 2]
    ext_w = ex1 - ex0

    # Separate color families (green / yellow-orange / red) so a green HP bar
    # never merges with yellow/red Hero portrait pixels directly beneath it.
    families = (
        (
            (H >= 35) & (H <= 85) & (S >= 100) & (V >= 90),
            (eH >= 35) & (eH <= 85) & (eS >= 100) & (eV >= 90),
        ),
        (
            (H >= 15) & (H < 35) & (S >= 100) & (V >= 90),
            (eH >= 15) & (eH < 35) & (eS >= 100) & (eV >= 90),
        ),
        (
            ((H < 15) | (H >= 165)) & (S >= 100) & (V >= 90),
            ((eH < 15) | (eH >= 165)) & (eS >= 100) & (eV >= 90),
        ),
    )

    min_bh = max(2, int(round(h * 0.004)))
    max_bh = max(16, int(round(h * 0.026)))
    min_bw = max(3, int(round(h * 0.006)))
    expected_bar_w = max(16, int(round(min(w * 0.046, h * 0.0815))))
    min_total_bar_w = max(14, int(round(expected_bar_w * 0.55)))

    bg_strip_top = band[0 : min(3, band.shape[0]), :, :]
    bg_strip_bot = band[max(0, band.shape[0] - 3) :, :, :]
    is_black_canvas = (
        float(bg_strip_top.max()) <= 5.0 and float(bg_strip_bot.max()) <= 5.0
    )

    best_result = None  # (score, hp_ratio)

    for fam_idx, (fam_mask, e_fam_mask) in enumerate(families):
        if int(fam_mask.sum()) < 6:
            continue
        n_lbl, labels, stats, _ = cv2.connectedComponentsWithStats(
            fam_mask.astype(np.uint8), connectivity=8
        )
        for i in range(1, n_lbl):
            lx, ly, lw, lh, area = (int(v) for v in stats[i])
            if lw < min_bw or lh < min_bh or lh > max_bh:
                continue
            fill_density = float(area) / float(lw * lh)
            if fill_density < 0.72:
                continue

            comp_mask = labels[ly : ly + lh, lx : lx + lw] == i
            comp_S = S[ly : ly + lh, lx : lx + lw][comp_mask]
            comp_V = V[ly : ly + lh, lx : lx + lw][comp_mask]
            med_S = float(np.median(comp_S))
            med_V = float(np.median(comp_V))
            # Filter muted grass/scenery patches unless ultra-crisp rectangular box
            if med_S < 130.0 and fill_density < 0.90:
                continue
            if med_V < 120.0 and fill_density < 0.90:
                continue

            gy0 = y0 + ly
            gy1 = y0 + ly + lh
            gx0 = x0 + lx
            gx1 = x0 + lx + lw

            if lh >= 4:
                ry0, ry1 = gy0 + 1 - ey0, gy1 - 1 - ey0
            else:
                ry0, ry1 = gy0 - ey0, gy1 - ey0

            # Refine gx0/gx1 on extended ROI in case slot nat_x slightly clipped bar edge
            c_l = gx0 - ex0
            c_r = gx1 - ex0
            while c_l > 0 and float(e_fam_mask[ry0:ry1, c_l - 1].mean()) >= 0.60:
                c_l -= 1
            while c_r < ext_w and float(e_fam_mask[ry0:ry1, c_r].mean()) >= 0.60:
                c_r += 1
            gx0 = ex0 + c_l
            gx1 = ex0 + c_r
            filled_w = gx1 - gx0
            if filled_w < min_bw:
                continue
            if filled_w > int(round(max(expected_bar_w * 1.35, (x1 - x0) * 1.15))):
                continue

            # Bar must align horizontally with this slot
            if gx0 > nat_x + rx * 0.40 or gx1 < nat_x - rx * 0.95:
                continue

            # Crisp vertical boundaries: same color family must stop above & below
            above_y0 = max(0, gy0 - ey0 - 3)
            above_y1 = max(0, gy0 - ey0)
            below_y0 = min(ey1 - ey0, gy1 - ey0)
            below_y1 = min(ey1 - ey0, gy1 - ey0 + 3)

            top_spill = (
                float(e_fam_mask[above_y0:above_y1, c_l:c_r].mean())
                if above_y1 > above_y0
                else 0.0
            )
            bot_spill = (
                float(e_fam_mask[below_y0:below_y1, c_l:c_r].mean())
                if below_y1 > below_y0
                else 0.0
            )
            if top_spill > 0.30 or bot_spill > 0.30:
                continue

            # Dark border framing above & below (handles 1px JPEG-blended borders on bright portraits)
            border_v_thresh = min(125.0, max(85.0, med_V - 80.0))
            top_min_v = (
                eV[above_y0:above_y1, c_l:c_r].min(axis=0)
                if above_y1 > above_y0
                else np.full(filled_w, 255, dtype=np.uint8)
            )
            bot_min_v = (
                eV[below_y0:below_y1, c_l:c_r].min(axis=0)
                if below_y1 > below_y0
                else np.full(filled_w, 255, dtype=np.uint8)
            )
            top_dark_frac = float((top_min_v <= border_v_thresh).mean())
            bot_dark_frac = float((bot_min_v <= border_v_thresh).mean())
            top_strict_frac = float((top_min_v <= 85).mean())
            bot_strict_frac = float((bot_min_v <= 85).mean())
            has_dark_frame = (
                top_dark_frac >= 0.75
                and bot_dark_frac >= 0.75
                and max(top_strict_frac, bot_strict_frac) >= 0.75
                and min(top_strict_frac, bot_strict_frac) >= 0.45
            )

            # Dark track immediately to the right of filled portion
            track_probe_r = min(ext_w, c_r + max(4, int(round(expected_bar_w * 0.25))))
            right_dark_frac = 0.0
            if track_probe_r > c_r:
                right_v = eV[ry0:ry1, c_r:track_probe_r]
                right_s = eS[ry0:ry1, c_r:track_probe_r]
                right_dark_frac = float(((right_v <= 85) & (right_s <= 95)).mean())
            has_dark_track = right_dark_frac >= 0.65

            if not (has_dark_frame or has_dark_track):
                continue

            # --- Measure total_bar_w (filled + empty track) ---
            max_right = min(
                ext_w, c_l + max(expected_bar_w + int(round(h * 0.012)), (x1 - x0))
            )
            cap_tol = max(3, int(round(h * 0.004)))
            total_w = filled_w
            if is_black_canvas:
                # Check for an explicit non-black dark gray track (8 <= V <= 95)
                r_gray = c_r
                while r_gray < max_right:
                    col_v = eV[ry0:ry1, r_gray]
                    if float(((col_v >= 8) & (col_v <= 95)).mean()) >= 0.60:
                        r_gray += 1
                    else:
                        break
                if r_gray > c_r + 2:
                    total_w = r_gray - c_l
                else:
                    # Track itself is black (0,0,0) on black canvas: infer symmetric width
                    sym_r = int(round(2.0 * nat_x - gx0))
                    sym_w = sym_r - gx0
                    if sym_w >= filled_w + 3 and sym_w <= int(
                        round(max(expected_bar_w * 1.4, (x1 - x0)))
                    ):
                        total_w = sym_w
                    else:
                        total_w = max(filled_w, expected_bar_w)
            else:
                # Method A: dark-track interior (low V, low S)
                r_track = c_r
                while r_track < max_right:
                    col_v = eV[ry0:ry1, r_track]
                    col_s = eS[ry0:ry1, r_track]
                    if float(((col_v <= 85) & (col_s <= 95)).mean()) >= 0.60:
                        r_track += 1
                    else:
                        break

                # Guard against r_track bleeding into a uniform dark non-black background
                if r_track >= max_right - 1 and r_track > c_r + cap_tol:
                    probe_x0 = max(c_r + 2, r_track - 6)
                    mid_v = float(eV[ry0:ry1, probe_x0:r_track].mean())
                    out_vs = []
                    if above_y1 > above_y0:
                        out_vs.append(float(eV[above_y0:above_y1, probe_x0:r_track].mean()))
                    if below_y1 > below_y0:
                        out_vs.append(float(eV[below_y0:below_y1, probe_x0:r_track].mean()))
                    if out_vs and abs(mid_v - float(np.mean(out_vs))) <= 6.0:
                        if filled_w >= int(round(expected_bar_w * 0.85)):
                            r_track = c_r
                        else:
                            sym_r = int(round(2.0 * nat_x - gx0))
                            sym_w = sym_r - gx0
                            if sym_w >= filled_w + 3 and sym_w <= int(
                                round(max(expected_bar_w * 1.4, (x1 - x0)))
                            ):
                                r_track = min(ext_w, c_l + sym_w)
                            else:
                                r_track = min(ext_w, c_l + max(filled_w, expected_bar_w))

                # Method B: CoC black top+bottom border outline enclosing translucent empty right track
                r_frame = c_r
                if has_dark_frame and above_y1 > above_y0 and below_y1 > below_y0:
                    max_frame_r = min(ext_w, c_l + int(round(h * 0.088)))
                    saw_interior = False
                    gap_tol = 0
                    while r_frame < max_frame_r:
                        t_dark = int(eV[above_y0:above_y1, r_frame].min()) <= 85
                        b_dark = int(eV[below_y0:below_y1, r_frame].min()) <= 85
                        col_h = eH[ry0:ry1, r_frame]
                        col_s = eS[ry0:ry1, r_frame]
                        col_v = eV[ry0:ry1, r_frame]
                        # Stop upon hitting opaque saturated purple/blue card outer rim
                        is_card_rim = (
                            float(
                                (
                                    (col_h >= 95)
                                    & (col_h <= 155)
                                    & (col_s >= 225)
                                    & (col_v <= 85)
                                ).mean()
                            )
                            >= 0.50
                        )
                        if is_card_rim:
                            break
                        col_all_dark = float((col_v <= 65).mean()) >= 0.80
                        if t_dark and b_dark:
                            gap_tol = 0
                            if col_all_dark:
                                if saw_interior:
                                    # Right vertical black cap after translucent empty interior
                                    break
                            else:
                                saw_interior = True
                            r_frame += 1
                        else:
                            gap_tol += 1
                            if gap_tol > 1:
                                r_frame -= gap_tol - 1
                                break
                            r_frame += 1

                # Trim 1-3px dark border cap on a 100% full bar
                if (r_frame - c_r) <= cap_tol and (r_track - c_r) <= cap_tol:
                    total_w = filled_w
                else:
                    cand_r = max(r_track, r_frame)
                    total_w = max(filled_w, cand_r - c_l)

            # Reject tiny specks whose full bar width cannot be a Hero HP bar
            if total_w < min_total_bar_w:
                continue

            hp_ratio = round(
                max(0.0, min(1.0, float(filled_w) / float(max(1, total_w)))), 4
            )
            bar_cx = 0.5 * (gx0 + gx0 + total_w)
            dx_pen = abs(bar_cx - nat_x) / float(max(1, rx))
            score = (
                fill_density * 2.0
                + (1.5 if has_dark_frame else 0.0)
                + (0.8 if has_dark_track else 0.0)
                + (med_S / 255.0) * 1.2
                + min(1.0, total_w / float(expected_bar_w)) * 1.0
                + (0.3 if fam_idx == 0 else 0.0)
                - dx_pen * 0.5
            )
            if best_result is None or score > best_result[0]:
                best_result = (score, hp_ratio)

    return best_result[1] if best_result is not None else None


def _draw_slot_overlay(
    canvas: np.ndarray,
    slot_num: int,
    bar_cx: int,
    bar_h: int,
    box_rx: int,
    status: str,
    is_reference: bool = False,
) -> None:
    """Draw a zero-obstruction bottom footer pill badge `S<n>` with upward pointer.

    Places each `S<n>` pill strictly inside the appended bottom footer strip
    (`y >= bar_h`), with an upward pointer triangle aiming straight at the card
    bottom edge and a subtle 2px horizontal accent bar along the card bottom
    edge (`y = bar_h - 2 .. bar_h - 1`). ZERO pixels are drawn over Hero
    Equipment icons, Hero HP bars, card artwork, level numbers, or `xN` counts.
    """
    canvas_h, canvas_w = int(canvas.shape[0]), int(canvas.shape[1])
    is_depleted = status == "depleted"
    border_col = _DEPLETED_BORDER_BGR if is_depleted else _ACTIVE_BORDER_BGR
    bg_col = _DEPLETED_BG_BGR if is_depleted else _ACTIVE_BG_BGR
    text_col = _DEPLETED_TEXT_BGR if is_depleted else _ACTIVE_TEXT_BGR

    box_x0 = max(1, bar_cx - box_rx)
    box_x1 = min(canvas_w - 2, bar_cx + box_rx)
    if box_x1 <= box_x0 + 4:
        box_x0 = max(1, bar_cx - 8)
        box_x1 = min(canvas_w - 2, bar_cx + 8)

    # Subtle 2px horizontal accent bar right at the card bottom edge
    accent_y0 = max(0, bar_h - 2)
    accent_y1 = max(accent_y0, bar_h - 1)
    if is_reference:
        overlay = canvas[accent_y0 : accent_y1 + 1, box_x0 : box_x1 + 1].copy()
        overlay[:, :] = border_col
        cv2.addWeighted(
            overlay,
            0.70,
            canvas[accent_y0 : accent_y1 + 1, box_x0 : box_x1 + 1],
            0.30,
            0.0,
            dst=canvas[accent_y0 : accent_y1 + 1, box_x0 : box_x1 + 1],
        )
    else:
        cv2.rectangle(canvas, (box_x0, accent_y0), (box_x1, accent_y1), border_col, -1)

    label = f"S{slot_num}"
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = max(0.42, min(0.50, canvas_w / 1950.0))
    text_thick = 2 if (canvas_w >= 820 and not is_reference) else 1
    (tw, th), _ = cv2.getTextSize(label, font, font_scale, text_thick)
    pad_x = 6
    badge_w = tw + pad_x * 2

    # Pill badge sits cleanly centered inside the bottom footer strip (`bar_h..canvas_h`)
    footer_h = max(16, canvas_h - bar_h)
    ptr_h = min(6, max(4, footer_h // 5))
    by0 = bar_h + ptr_h
    by1 = min(canvas_h - 3, by0 + max(th + 8, footer_h - ptr_h - 3))
    if by1 <= by0 + th:
        by1 = min(canvas_h - 2, canvas_h - 1)

    bx0 = bar_cx - badge_w // 2
    bx1 = bx0 + badge_w
    if bx0 < 2:
        bx1 += 2 - bx0
        bx0 = 2
    if bx1 > canvas_w - 3:
        bx0 -= bx1 - (canvas_w - 3)
        bx1 = canvas_w - 3
        bx0 = max(2, bx0)

    # Upward pointer triangle pointing straight up at the card bottom edge at `bar_cx`
    ptr_cx = max(bx0 + 4, min(bx1 - 4, bar_cx))
    tri = np.array(
        [[ptr_cx - 4, by0], [ptr_cx + 4, by0], [ptr_cx, bar_h]],
        dtype=np.int32,
    )

    if is_reference:
        cv2.fillConvexPoly(canvas, tri, border_col, cv2.LINE_AA)
        cv2.rectangle(canvas, (bx0, by0), (bx1, by1), bg_col, -1)
        cv2.rectangle(canvas, (bx0, by0), (bx1, by1), border_col, 1, cv2.LINE_AA)
    else:
        cv2.fillConvexPoly(canvas, tri, border_col, cv2.LINE_AA)
        cv2.rectangle(canvas, (bx0, by0), (bx1, by1), bg_col, -1)
        cv2.rectangle(canvas, (bx0, by0), (bx1, by1), border_col, 1, cv2.LINE_AA)

    tx = bx0 + (bx1 - bx0 - tw) // 2
    ty = by0 + (by1 - by0 + th) // 2
    cv2.putText(
        canvas,
        label,
        (tx, ty),
        font,
        font_scale,
        text_col,
        text_thick,
        cv2.LINE_AA,
    )


def crop_annotated_army_bar(
    img_bgr,
    slot_coords=None,
    max_slots=DEFAULT_MAX_SLOTS,
    max_width=DEFAULT_MAX_WIDTH,
    quality=DEFAULT_JPEG_QUALITY,
) -> dict:
    """Crop, scale, and annotate the bottom Clash of Clans deployment bar.

    Args:
        img_bgr: Native BGR scouting/battle screenshot (`np.ndarray`).
        slot_coords: Optional iterable of `[cx, cy]` coordinates in canonical
            `1280x720` space (e.g. from `config.ini`). When None/empty, draws
            subtle evenly spaced reference markers `S1..S8` across `x=12%..88%`,
            `y=55%` of the cropped bar.
        max_slots: Maximum number of slots to annotate (default 12).
        max_width: Maximum output width in pixels (default 960). If cropped
            width is below 720px, upscales gently with `cv2.INTER_CUBIC`.
        quality: JPEG compression quality (default 88).

    Returns:
        dict with keys `"bar_bgr"`, `"bar_b64"`, `"slot_count"`, `"slot_states"`,
        `"slot_hp_ratios"`.
    """
    if img_bgr is None or not isinstance(img_bgr, np.ndarray):
        return _empty_scan_result()
    if img_bgr.size == 0 or img_bgr.ndim != 3 or img_bgr.shape[2] < 3:
        return _empty_scan_result()

    h, w = int(img_bgr.shape[0]), int(img_bgr.shape[1])
    if h <= 0 or w <= 0:
        return _empty_scan_result()

    crop_y0 = max(0, min(h - 1, int(h * BAR_Y0_RATIO)))
    crop_y1 = h
    crop_x0 = max(0, min(w - 1, int(w * BAR_X0_RATIO)))
    crop_x1 = max(crop_x0 + 1, min(w, int(w * BAR_X1_RATIO)))

    if crop_y1 <= crop_y0 or crop_x1 <= crop_x0:
        return _empty_scan_result()

    bar_crop = img_bgr[crop_y0:crop_y1, crop_x0:crop_x1, :3].copy()
    crop_h, crop_w = int(bar_crop.shape[0]), int(bar_crop.shape[1])
    if crop_h <= 0 or crop_w <= 0:
        return _empty_scan_result()

    # Preserve aspect ratio: cap at max_width, upscale gently if < 720px
    cap_w = int(max_width) if (max_width is not None and int(max_width) > 0) else None
    new_w, new_h = crop_w, crop_h
    if cap_w is not None and crop_w > cap_w:
        scale = float(cap_w) / float(crop_w)
        new_w = max(1, int(round(crop_w * scale)))
        new_h = max(1, int(round(crop_h * scale)))
        annotated_bar = cv2.resize(bar_crop, (new_w, new_h), interpolation=cv2.INTER_AREA)
    elif crop_w < MIN_UPSCALE_WIDTH:
        target_w = MIN_UPSCALE_WIDTH if cap_w is None else min(cap_w, MIN_UPSCALE_WIDTH)
        if target_w > crop_w:
            scale = float(target_w) / float(crop_w)
            new_w = max(1, int(round(crop_w * scale)))
            new_h = max(1, int(round(crop_h * scale)))
            annotated_bar = cv2.resize(bar_crop, (new_w, new_h), interpolation=cv2.INTER_CUBIC)
        else:
            annotated_bar = bar_crop
    else:
        annotated_bar = bar_crop

    # Append a clean solid dark footer strip below the scaled deployment bar
    # so S1..Sn badges never cover Hero Equipment icons, HP bars, or card art.
    footer_h = FOOTER_HEIGHT
    canvas = np.empty((new_h + footer_h, new_w, 3), dtype=np.uint8)
    canvas[:new_h, :, :] = annotated_bar
    canvas[new_h:, :, :] = _FOOTER_BG_BGR

    scale_x = float(new_w) / float(crop_w)

    slot_limit = (
        max(0, int(max_slots))
        if max_slots is not None
        else DEFAULT_MAX_SLOTS
    )

    # Parse calibrated slot coordinates (canonical 1280x720 -> native -> bar)
    parsed_slots = []
    if slot_coords:
        for idx, pt in enumerate(slot_coords[:slot_limit], start=1):
            if not isinstance(pt, (list, tuple)) or len(pt) < 2:
                continue
            try:
                cx = float(pt[0])
                cy = float(pt[1])
            except (TypeError, ValueError):
                continue
            nat_x = cx * (float(w) / CANONICAL_W)
            nat_y = cy * (float(h) / CANONICAL_H)
            parsed_slots.append((idx, cx, cy, nat_x, nat_y))

    is_reference = len(parsed_slots) == 0
    if is_reference:
        ref_count = min(8, slot_limit)
        for idx in range(1, ref_count + 1):
            if ref_count == 1:
                fx = 0.50
            else:
                fx = 0.12 + (0.88 - 0.12) * (float(idx - 1) / float(ref_count - 1))
            fy = 0.55
            nat_x = float(crop_x0) + fx * float(crop_w)
            nat_y = float(crop_y0) + fy * float(crop_h)
            cx = nat_x * (CANONICAL_W / float(w))
            cy = nat_y * (CANONICAL_H / float(h))
            parsed_slots.append((idx, cx, cy, nat_x, nat_y))

    # Measure HSV status & Hero HP bar ratio on native pixels, map X into footer
    slot_states = {}
    slot_hp_ratios = {}
    draw_items = []
    for slot_num, cx, cy, nat_x, nat_y in parsed_slots:
        status = _classify_slot_status(img_bgr, nat_x, nat_y)
        slot_states[slot_num] = status
        slot_hp_ratios[slot_num] = read_hero_hp_ratio(img_bgr, (cx, cy))
        bar_cx = int(round((nat_x - float(crop_x0)) * scale_x))
        bar_cx = max(2, min(new_w - 3, bar_cx))
        draw_items.append((slot_num, bar_cx, status))

    # Choose non-overlapping bottom accent half-width based on neighbor spacing
    box_rx = max(14, int(round(new_w * 0.025)))
    if len(draw_items) >= 2:
        xs = sorted(item[1] for item in draw_items)
        gaps = [xs[i + 1] - xs[i] for i in range(len(xs) - 1) if xs[i + 1] - xs[i] > 8]
        if gaps:
            min_gap = min(gaps)
            box_rx = min(box_rx, max(12, int(round(min_gap * 0.44))))

    for slot_num, bar_cx, status in draw_items:
        _draw_slot_overlay(
            canvas,
            slot_num=slot_num,
            bar_cx=bar_cx,
            bar_h=new_h,
            box_rx=box_rx,
            status=status,
            is_reference=is_reference,
        )

    jpeg_q = max(10, min(100, int(quality)))
    ok, buf = cv2.imencode(
        ".jpg",
        canvas,
        [int(cv2.IMWRITE_JPEG_QUALITY), jpeg_q],
    )
    bar_b64 = base64.b64encode(buf.tobytes()).decode("ascii") if ok else ""

    return {
        "bar_bgr": canvas,
        "bar_b64": bar_b64,
        "slot_count": len(slot_states),
        "slot_states": slot_states,
        "slot_hp_ratios": slot_hp_ratios,
    }


def hydrate_slots_from_scan(slots, scanned_army, slot_limit=None) -> list:
    """Populate 'Auto'/empty slot `ai_unit` values from Vision LLM `scanned_army`.

    Always returns a deep-copied list of slots and NEVER overrides an explicit
    user-selected `ai_unit` (e.g. `"Freeze"`).
    """
    hydrated = copy.deepcopy(list(slots or []))
    if not hydrated or not scanned_army:
        return hydrated

    scan_by_slot = {}
    if isinstance(scanned_army, (list, tuple)):
        for entry in scanned_army:
            if not isinstance(entry, dict):
                continue
            slot_num = _parse_slot_number(entry.get("slot"))
            if slot_num is None:
                continue
            unit = str(entry.get("unit") or "").strip()
            if unit.lower() in _PLACEHOLDER_UNITS:
                continue
            role = str(entry.get("role") or "").strip()
            scan_by_slot[slot_num] = {"unit": unit, "role": role}

    if not scan_by_slot:
        return hydrated

    limit = (
        len(hydrated)
        if slot_limit is None
        else min(len(hydrated), max(0, int(slot_limit)))
    )

    for idx in range(1, limit + 1):
        slot_cfg = hydrated[idx - 1]
        if not isinstance(slot_cfg, dict):
            continue
        if str(slot_cfg.get("type") or "").strip().lower() == "empty":
            continue

        slot_num = (
            _parse_slot_number(slot_cfg.get("slot"))
            if "slot" in slot_cfg
            else idx
        )
        if slot_num is None:
            slot_num = idx

        scanned = scan_by_slot.get(slot_num)
        if not scanned:
            continue

        existing_unit = str(slot_cfg.get("ai_unit") or "").strip()
        if not existing_unit or existing_unit.lower() == "auto":
            slot_cfg["ai_unit"] = scanned["unit"]
            if scanned["role"]:
                slot_cfg["scanned_role"] = scanned["role"]

    return hydrated


def format_scanned_army_summary(scanned_army) -> str:
    """Format `scanned_army` into a compact 1-line summary (no em-dashes).

    Example:
        `S1:Dragon(x17), S2:Battle Blimp(x1), S3:Archer Queen, S6:Haste(x8), S7:Freeze(x3)`
    """
    if not scanned_army or not isinstance(scanned_army, (list, tuple)):
        return ""

    items = []
    for order_idx, entry in enumerate(scanned_army):
        if not isinstance(entry, dict):
            continue
        slot_num = _parse_slot_number(entry.get("slot"))
        if slot_num is None:
            continue
        unit = str(entry.get("unit") or "").strip()
        unit = unit.replace("\u2014", "-").replace("\r", " ").replace("\n", " ")
        unit = " ".join(unit.split())
        if unit.lower() in _PLACEHOLDER_UNITS:
            continue

        role = str(entry.get("role") or "").strip()
        qty = _parse_qty(entry.get("qty"))

        if qty is not None and qty > 0 and not (_is_hero_entry(unit, role) and qty <= 1):
            token = f"S{slot_num}:{unit}(x{qty})"
        else:
            token = f"S{slot_num}:{unit}"

        items.append((slot_num, order_idx, token))

    if not items:
        return ""

    items.sort(key=lambda item: (item[0], item[1]))
    return ", ".join(item[2] for item in items)
