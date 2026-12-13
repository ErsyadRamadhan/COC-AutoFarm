from concurrent.futures import ThreadPoolExecutor
import os
import shutil
import threading

import cv2
import numpy as np
import pytesseract


def _locate_tesseract():
    """Cari tesseract di PATH dulu, lalu lokasi instalasi umum Windows."""
    found = shutil.which("tesseract")
    if found:
        return found
    candidates = [
        r"C:\Program Files\Tesseract-OCR\tesseract.exe",
        r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe",
        os.path.expandvars(r"%LOCALAPPDATA%\Programs\Tesseract-OCR\tesseract.exe"),
    ]
    for p in candidates:
        if os.path.exists(p):
            return p
    return r"C:\Program Files\Tesseract-OCR\tesseract.exe"


pytesseract.pytesseract.tesseract_cmd = _locate_tesseract()

_BASE_DIR = os.path.dirname(os.path.abspath(__file__))
_TEMPLATE_DIR = os.path.join(_BASE_DIR, "templates")

# Normalized (x1, y1, x2, y2) default ROIs per template filename.
# Keeps matching fast (~10x fewer pixels) and eliminates false positives outside UI zones.
DEFAULT_ROIS = {
    "battle_button.png": (0.0, 0.65, 0.25, 1.0),
    "attack_button.png": (0.0, 0.65, 0.25, 1.0),
    "find_match.png": (0.0, 0.45, 0.48, 0.90),
    "confirm_attack.png": (0.55, 0.65, 1.0, 1.0),
    "next_button.png": (0.70, 0.55, 1.0, 0.95),
    "surrender_button.png": (0.0, 0.58, 0.25, 0.92),
    "end_battle_button.png": (0.0, 0.58, 0.25, 0.92),
    "surrender_okay.png": (0.45, 0.42, 0.78, 0.80),
    "reload_button.png": (0.14, 0.52, 0.54, 0.84),
    "try_again_button.png": (0.14, 0.52, 0.56, 0.84),
    "star_bonus_claim.png": (0.36, 0.66, 0.66, 0.90),
    "event_continue.png": (0.34, 0.76, 0.66, 0.96),
    "event_chest.png": (0.0, 0.48, 0.34, 0.82),
    "pick_reward.png": (0.22, 0.04, 0.78, 0.36),
    "return_home.png": (0.25, 0.64, 0.75, 1.0),
    "gold_icon.png": (0.0, 0.04, 0.22, 0.40),
    "elixir_icon.png": (0.0, 0.04, 0.22, 0.40),
    "dark_icon.png": (0.0, 0.04, 0.22, 0.40),
}

# Reference screen heights at which each template was captured.
# Clash of Clans scales HUD elements proportionally to screen height across 16:9 and 21:9.
TEMPLATE_REF_HEIGHTS = {
    "battle_button.png": 473.0,
    "surrender_button.png": 473.0,
    "surrender_okay.png": 473.0,
    "star_bonus_claim.png": 557.0,
    "event_chest.png": 579.0,
    "pick_reward.png": 579.0,
    "event_continue.png": 580.0,
    "attack_button.png": 720.0,
    "confirm_attack.png": 730.0,
    "return_home.png": 756.0,
    "find_match.png": 860.0,
    "next_button.png": 860.0,
    "reload_button.png": 900.0,
    "try_again_button.png": 900.0,
    "end_battle_button.png": 1080.0,
    "gold_icon.png": 1080.0,
    "elixir_icon.png": 1080.0,
    "dark_icon.png": 1080.0,
}

# Tight local multipliers around expected resolution scale (handles 16:9 <-> 21:9 <-> 4:3 HUD ratio).
_LOCAL_SCALE_MULTS = (1.0, 0.91, 1.09, 0.82, 1.18, 1.27, 0.74)

# Sensible fallback scales for unknown/custom templates (no extreme tiny scales <= 0.35).
FALLBACK_SCALES = (1.0, 0.9, 1.1, 0.8, 1.25, 0.7, 1.4, 0.6, 1.5, 0.5, 0.45)

_MIN_TEMPLATE_DIM = 10
_MAX_WORK_HEIGHT = 400.0
_MAX_CHROMA_L1 = 0.16
_OCR_CONFIG = "--psm 7 -c tessedit_char_whitelist=0123456789"


class Vision:
    def __init__(self, threshold=0.7):
        self.threshold = float(threshold)
        self._lock = threading.RLock()
        self._raw_tpl_cache = {}   # resolved_path -> ndarray
        self._scale_cache = {}     # (resolved_path, (img_w, img_h)) -> scale
        self._tpl_cache = {}       # (resolved_path, round(scale, 3)) -> ndarray

    @staticmethod
    def _load(img):
        """Terima path file ATAU ndarray langsung (hasil capture cepat)."""
        if img is None:
            return None
        if isinstance(img, np.ndarray):
            return img
        return cv2.imread(str(img))

    @staticmethod
    def _resolve_tpl_path(tpl_path):
        if os.path.exists(tpl_path):
            return os.path.abspath(tpl_path)
        candidate = os.path.join(_BASE_DIR, tpl_path)
        if os.path.exists(candidate):
            return os.path.abspath(candidate)
        return os.path.abspath(tpl_path)

    def _load_template(self, tpl_path):
        resolved = self._resolve_tpl_path(tpl_path)
        with self._lock:
            tpl = self._raw_tpl_cache.get(resolved)
        if tpl is not None:
            return resolved, tpl
        tpl = cv2.imread(resolved)
        if tpl is not None:
            with self._lock:
                self._raw_tpl_cache[resolved] = tpl
        return resolved, tpl

    def _scaled_template(self, resolved_path, tpl, scale):
        key = (resolved_path, round(float(scale), 3))
        with self._lock:
            t = self._tpl_cache.get(key)
        if t is not None:
            return t
        interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
        t = cv2.resize(tpl, None, fx=scale, fy=scale, interpolation=interp)
        with self._lock:
            self._tpl_cache[key] = t
        return t

    def _candidate_scales(self, resolved_path, img_w, img_h, work_h):
        cache_key = (resolved_path, (img_w, img_h))
        with self._lock:
            cached = self._scale_cache.get(cache_key)

        basename = os.path.basename(resolved_path)
        ref_h = TEMPLATE_REF_HEIGHTS.get(basename)

        raw_scales = []
        if cached is not None:
            raw_scales.append(cached)

        if ref_h is not None:
            expected = work_h / ref_h
            for m in _LOCAL_SCALE_MULTS:
                s = expected * m
                if 0.32 <= s <= 2.5:
                    raw_scales.append(s)
        else:
            raw_scales.extend(FALLBACK_SCALES)

        seen = set()
        ordered = []
        for s in raw_scales:
            r = round(float(s), 3)
            if r not in seen:
                seen.add(r)
                ordered.append(r)
        return cache_key, ordered

    @staticmethod
    def _crop_roi(main, tpl_path, roi):
        h, w = main.shape[:2]
        if roi is None:
            roi = DEFAULT_ROIS.get(os.path.basename(tpl_path))
        if roi is None:
            return main, 0, 0
        rx1, ry1, rx2, ry2 = roi
        x1 = max(0, min(w - 1, int(rx1 * w)))
        y1 = max(0, min(h - 1, int(ry1 * h)))
        x2 = max(x1 + 1, min(w, int(rx2 * w)))
        y2 = max(y1 + 1, min(h, int(ry2 * h)))
        return main[y1:y2, x1:x2], x1, y1

    @staticmethod
    def _chroma_consistent(tpl, patch):
        """Verify brightness-invariant RGB chromaticity matches to block cross-color false positives
        (e.g. brown wood gradient correlating with green buttons under TM_CCOEFF_NORMED).
        """
        if patch.size == 0 or tpl.size == 0:
            return False
        if tpl.ndim < 3 or patch.ndim < 3:
            return True
        t_mean = tpl.mean(axis=(0, 1))
        p_mean = patch.mean(axis=(0, 1))
        t_sum = float(t_mean.sum())
        p_sum = float(p_mean.sum())
        if t_sum < 1.0 or p_sum < 1.0:
            return abs(t_sum - p_sum) < 15.0
        chr_l1 = float(np.abs((t_mean / t_sum) - (p_mean / p_sum)).sum())
        return chr_l1 <= _MAX_CHROMA_L1

    def _match_in_roi(self, main, template_img_path, threshold, roi=None):
        """Cari template di dalam ROI pada skala resolusi-adaptif (<=400p working scale).
        Return (score, (full_x, full_y), (full_w, full_h)) dalam koordinat piksel gambar penuh.
        """
        resolved, tpl0 = self._load_template(template_img_path)
        if main is None or tpl0 is None or main.size == 0:
            return 0.0, (0, 0), (0, 0)

        img_h, img_w = main.shape[:2]
        sub, ox, oy = self._crop_roi(main, resolved, roi)
        if sub.shape[0] < _MIN_TEMPLATE_DIM or sub.shape[1] < _MIN_TEMPLATE_DIM:
            return 0.0, (0, 0), (0, 0)

        # Downscale high-res ROIs (720p/1080p/1440p) to <=400p equivalent for fast matching
        # without sacrificing accuracy; coordinates are mapped back to native full-image pixels.
        work_scale = min(1.0, _MAX_WORK_HEIGHT / float(img_h))
        if work_scale < 0.999:
            work_sub = cv2.resize(sub, None, fx=work_scale, fy=work_scale, interpolation=cv2.INTER_AREA)
            work_h = img_h * work_scale
        else:
            work_sub = sub
            work_h = float(img_h)

        sh, sw = work_sub.shape[:2]
        if sh < _MIN_TEMPLATE_DIM or sw < _MIN_TEMPLATE_DIM:
            return 0.0, (0, 0), (0, 0)

        cache_key, scales = self._candidate_scales(resolved, img_w, img_h, work_h)
        inv_scale = 1.0 / work_scale
        best = (0.0, (0, 0), (0, 0))

        for s in scales:
            t = self._scaled_template(resolved, tpl0, s)
            th, tw = t.shape[:2]
            if th < _MIN_TEMPLATE_DIM or tw < _MIN_TEMPLATE_DIM:
                continue
            if th > sh or tw > sw:
                continue
            res = cv2.matchTemplate(work_sub, t, cv2.TM_CCOEFF_NORMED)
            _, max_val, _, max_loc = cv2.minMaxLoc(res)
            if max_val >= threshold:
                patch = work_sub[max_loc[1] : max_loc[1] + th, max_loc[0] : max_loc[0] + tw]
                if not self._chroma_consistent(t, patch):
                    continue
                full_loc = (ox + int(round(max_loc[0] * inv_scale)), oy + int(round(max_loc[1] * inv_scale)))
                full_wh = (int(round(tw * inv_scale)), int(round(th * inv_scale)))
                with self._lock:
                    self._scale_cache[cache_key] = s
                return float(max_val), full_loc, full_wh
            if max_val > best[0]:
                full_loc = (ox + int(round(max_loc[0] * inv_scale)), oy + int(round(max_loc[1] * inv_scale)))
                full_wh = (int(round(tw * inv_scale)), int(round(th * inv_scale)))
                best = (float(max_val), full_loc, full_wh)

        return best

    def find_template(self, main_img, template_img_path, custom_threshold=None, roi=None):
        """Cari satu template pada gambar. Return (found, (cx, cy)) koordinat penuh."""
        main = self._load(main_img)
        if main is None:
            return False, (0, 0)

        target_thresh = self.threshold if custom_threshold is None else float(custom_threshold)
        score, (lx, ly), (tw, th) = self._match_in_roi(main, template_img_path, target_thresh, roi=roi)
        if score >= target_thresh:
            return True, (lx + tw // 2, ly + th // 2)
        return False, (0, 0)

    def find_any(self, main_img, template_paths, custom_threshold=None, roi=None):
        """Coba daftar template secara berurutan. Return (found, (cx, cy), matched_path)."""
        main = self._load(main_img)
        if main is None:
            return False, (0, 0), None

        for path in template_paths:
            found, pos = self.find_template(main, path, custom_threshold=custom_threshold, roi=roi)
            if found:
                return True, pos, path
        return False, (0, 0), None

    def detect_screen(self, main_img):
        """Klasifikasikan layar Clash of Clans aktif secara cepat & bebas false-positive.
        Return (state, (cx, cy)).
        """
        main = self._load(main_img)
        if main is None:
            return "UNKNOWN", (0, 0)

        t_dir = _TEMPLATE_DIR
        t = lambda name: os.path.join(t_dir, name)

        # Strict priority order prevents modal/background ambiguity:
        # 1. SURRENDER_MODAL before IN_BATTLE (dimmed Surrender stays behind modal)
        # 2. STAR_BONUS before HOME (dimmed Battle button peeks behind Star Bonus modal)
        # 3. EVENT_CONTINUE (opened event reward with green Continue button)
        # 4. EVENT_CHEST (closed event box; returns chest center for direct tapping)
        # 5. PICK_REWARD before IN_BATTLE & SCOUTING (End Battle stays visible behind overlay)
        # 6. BATTLE_END (Return Home button)
        # 7. CONFIRM_ATTACK before HOME (dimmed Battle stays behind My Army modal)
        # 8. MENU_ATTACK before HOME
        # 9. SCOUTING before IN_BATTLE (End Battle is also visible during Scouting)
        # 10. IN_BATTLE (new Surrender or classic End Battle)
        # 11. HOME (new Battle or classic Attack!)
        img_h, img_w = main.shape[:2]
        # Fast O(0.1ms) dark-dialog pre-check for CONNECTION_LOST (#1B1B1B centered Android dialog)
        center_patch = main[
            int(img_h * 0.42) : int(img_h * 0.58),
            int(img_w * 0.35) : int(img_w * 0.65),
        ]
        if center_patch.size > 0 and float(center_patch.mean()) <= 85.0:
            found_rl, pos_rl, _ = self.find_any(
                main,
                (t("reload_button.png"), t("try_again_button.png")),
                custom_threshold=max(self.threshold, 0.72),
            )
            if found_rl:
                return "CONNECTION_LOST", pos_rl

        checks = (
            ("SURRENDER_MODAL", (t("surrender_okay.png"),), max(self.threshold, 0.72)),
            ("STAR_BONUS", (t("star_bonus_claim.png"),), max(self.threshold, 0.72)),
            ("EVENT_CONTINUE", (t("event_continue.png"),), max(self.threshold, 0.72)),
            ("EVENT_CHEST", (t("event_chest.png"),), max(self.threshold, 0.72)),
            ("PICK_REWARD", (t("pick_reward.png"),), max(self.threshold - 0.02, 0.68)),
            ("BATTLE_END", (t("return_home.png"),), max(self.threshold - 0.04, 0.66)),
            ("CONFIRM_ATTACK", (t("confirm_attack.png"),), max(self.threshold, 0.72)),
            ("MENU_ATTACK", (t("find_match.png"),), max(self.threshold, 0.70)),
            ("SCOUTING", (t("next_button.png"),), max(self.threshold, 0.70)),
            ("IN_BATTLE", (t("surrender_button.png"), t("end_battle_button.png")), max(self.threshold, 0.70)),
            ("HOME", (t("battle_button.png"), t("attack_button.png")), max(self.threshold, 0.68)),
        )

        for state, paths, thresh in checks:
            found, pos, _ = self.find_any(main, paths, custom_threshold=thresh)
            if found:
                if state == "EVENT_CHEST":
                    return state, (int(img_w * 0.50), int(img_h * 0.46))
                return state, pos

        return "UNKNOWN", (0, 0)

    @staticmethod
    def _build_digit_mask(hsv, max_sat, min_val, apply_close=False):
        """Bangun mask biner digit putih ber-outline gelap khas Clash of Clans."""
        uh, uw = hsv.shape[:2]
        mask = ((hsv[:, :, 1] <= max_sat) & (hsv[:, :, 2] >= min_val)).astype(np.uint8) * 255
        if apply_close:
            k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k_close, iterations=1)

        # Dark-pixel map untuk verifikasi outline hitam di sekeliling tiap digit
        dark_px = (hsv[:, :, 2] <= 105).astype(np.uint8)
        ring_r = max(3, int(round(uh * 0.09)))
        k_ring = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * ring_r + 1, 2 * ring_r + 1))

        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        kept = []
        for i in range(1, num_labels):
            cx, cy, cw, ch, area = stats[i]
            if ch < uh * 0.24 or ch > uh * 0.92:
                continue
            if cw > uh * 1.15:
                continue
            if area < (uh * 0.07) ** 2:
                continue
            v_center = cy + ch * 0.5
            if v_center < uh * 0.16 or v_center > uh * 0.84:
                continue

            # Verifikasi outline gelap di sekeliling komponen (buang awan/salju/pantulan latar)
            y0 = max(0, cy - ring_r)
            y1 = min(uh, cy + ch + ring_r)
            x0 = max(0, cx - ring_r)
            x1 = min(uw, cx + cw + ring_r)
            comp_roi = (labels[y0:y1, x0:x1] == i).astype(np.uint8)
            ring = cv2.dilate(comp_roi, k_ring) - comp_roi
            ring_cnt = int(ring.sum())
            if ring_cnt > 0:
                dark_ratio = float((dark_px[y0:y1, x0:x1] & ring).sum()) / float(ring_cnt)
                if dark_ratio < 0.28:
                    continue

            kept.append((cx, cy, cw, ch, i))

        if not kept:
            return None

        kept.sort(key=lambda r: r[0])

        # Buang noise latar di sebelah kanan yang terpisah jauh dari barisan angka loot
        clean = np.zeros_like(mask)
        prev_right = None
        for cx, cy, cw, ch, idx in kept:
            if prev_right is not None and (cx - prev_right) > uh * 0.95:
                break
            clean[labels == idx] = 255
            right = cx + cw
            if prev_right is None or right > prev_right:
                prev_right = right

        return clean

    @staticmethod
    def _ocr_single_mask(clean, target_digit_h=40):
        ys, xs = np.nonzero(clean)
        if ys.size == 0 or xs.size == 0:
            return 0
        tight = clean[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1]
        th, tw = tight.shape[:2]
        if th < 4 or tw < 2:
            return 0
        # Normalisasi tinggi digit tepat ke ~40px (zona optimal Tesseract 5 LSTM di semua resolusi)
        scale = float(target_digit_h) / float(th)
        interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_CUBIC
        norm = cv2.resize(
            tight,
            (max(2, int(round(tw * scale))), target_digit_h),
            interpolation=interp,
        )
        _, norm = cv2.threshold(norm, 127, 255, cv2.THRESH_BINARY)
        inv = cv2.bitwise_not(norm)
        padded = cv2.copyMakeBorder(inv, 24, 24, 24, 24, cv2.BORDER_CONSTANT, value=255)
        text = pytesseract.image_to_string(padded, config=_OCR_CONFIG)
        digits = "".join(ch for ch in text if ch.isdigit())
        if not digits:
            text = pytesseract.image_to_string(
                padded, config="--psm 8 -c tessedit_char_whitelist=0123456789"
            )
            digits = "".join(ch for ch in text if ch.isdigit())
        return int(digits) if digits else 0

    @classmethod
    def _ocr_digits_from_crop(cls, crop, max_plausible=10_000_000):
        """Ekstrak angka putih ber-outline hitam khas Clash of Clans dengan konsensus multi-pass."""
        if crop is None or crop.size == 0:
            return 0

        h, w = crop.shape[:2]
        if h < 6 or w < 8:
            return 0

        # Upscale dulu dengan bicubic agar bentuk digit tajam sebelum thresholding
        scale = max(3.0, 96.0 / float(h))
        up = cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
        hsv = cv2.cvtColor(up, cv2.COLOR_BGR2HSV)

        # Pass 1 (standar bersih) & Pass 2 (lebih inklusif agar loop angka 9/6/8/0 tidak patah)
        # Jika Pass 1 == Pass 2 dan valid, langsung return (konsensus cepat).
        # Jika berbeda, jalankan Pass 3 (morphological close) sebagai tie-breaker.
        passes = (
            (75, 175, False),
            (88, 150, False),
            (80, 165, True),
        )
        results = []
        for idx, (max_sat, min_val, do_close) in enumerate(passes):
            clean = cls._build_digit_mask(hsv, max_sat, min_val, apply_close=do_close)
            val = cls._ocr_single_mask(clean) if clean is not None else 0
            results.append(val)
            if idx == 1 and results[0] > 0 and results[0] == results[1] and results[0] < max_plausible:
                return results[0]

        plausible = [v for v in results if 0 < v < max_plausible]
        if not plausible:
            nonzero = [v for v in results if v > 0]
            return nonzero[0] if nonzero else 0

        # Majority vote; jika semua berbeda, prioritaskan Pass 2 (paling stabil untuk 9/6/8/0)
        for v in plausible:
            if plausible.count(v) >= 2:
                return v
        if 0 < results[1] < max_plausible:
            return results[1]
        return plausible[0]

    def read_loot(self, main_img, icon_path, match_threshold=0.58):
        """Baca nilai loot di sebelah kanan ikon pada area Available Loot kiri-atas."""
        main = self._load(main_img)
        if main is None:
            return 0

        loot_roi = DEFAULT_ROIS["gold_icon.png"]
        score, (x, y), (w, h) = self._match_in_roi(main, icon_path, float(match_threshold), roi=loot_roi)
        if score < match_threshold or w <= 0 or h <= 0:
            return 0

        img_h, img_w = main.shape[:2]
        pad_y = max(2, int(h * 0.14))
        y1 = max(0, y - pad_y)
        y2 = min(img_h, y + h + pad_y)
        x1 = min(img_w - 1, x + w + max(1, int(w * 0.05)))
        x2 = min(img_w, max(x + w + int(w * 6.5), int(img_w * 0.24)))
        if x2 <= x1 or y2 <= y1:
            return 0

        crop = main[y1:y2, x1:x2]
        is_dark = "dark" in os.path.basename(str(icon_path)).lower()
        max_plausible = 100_000 if is_dark else 10_000_000
        return self._ocr_digits_from_crop(crop, max_plausible=max_plausible)

    def read_all_loot(self, main_img, match_threshold=0.58):
        """Baca Gold, Elixir, dan Dark Elixir secara paralel untuk kecepatan maksimal."""
        main = self._load(main_img)
        if main is None:
            return {"gold": 0, "elixir": 0, "dark": 0}

        icons = {
            "gold": os.path.join(_TEMPLATE_DIR, "gold_icon.png"),
            "elixir": os.path.join(_TEMPLATE_DIR, "elixir_icon.png"),
            "dark": os.path.join(_TEMPLATE_DIR, "dark_icon.png"),
        }

        with ThreadPoolExecutor(max_workers=3) as pool:
            futures = {
                key: pool.submit(self.read_loot, main, path, match_threshold)
                for key, path in icons.items()
            }
            return {key: fut.result() for key, fut in futures.items()}
