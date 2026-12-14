import json
import math
import os
import random
import time

try:
    import cv2
    import numpy as np
except ImportError:
    cv2 = None
    np = None

# Default koordinat (resolusi kanonik 1280x720). Bisa dioverride di config.ini [Coordinates]
DEFAULT_COORDS = {
    "slot_y": 650,
    "slot_base_x": 150,
    "slot_spacing_x": 100,
    "surrender_x": 85,
    "surrender_y": 538,
    "confirm_x": 776,
    "confirm_y": 467,
    "fallback_ok_x": 640,
    "fallback_ok_y": 630,
    "reward_x": 390,
    "reward_y": 378,
}

MAX_CALIB_SLOTS = 30
MAX_REWARD_POINTS = 3
REWARD_CARD_CENTERS = [(390, 378), (648, 378), (906, 378)]

TROOP_TYPES = ("Troops", "Naga", "Balloon")
SIEGE_TYPES = ("Siege", "CC")
HERO_TYPES = ("Hero",)
SPELL_TYPES = ("Spells", "Spell")
TROOP_FALLBACK_TYPES = ("Troops", "Naga", "Balloon", "Siege", "CC")


def _parse_seconds(value, default=None):
    """Parse string seperti '20s', '60s', '15', 'Off' menjadi float detik atau None."""
    if value is None:
        return default
    text = str(value).strip().lower()
    if not text or text == "off":
        return None
    if text.endswith("s"):
        text = text[:-1].strip()
    try:
        sec = float(text)
        return sec if sec >= 0 else default
    except ValueError:
        return default


def _build_smooth_deploy_points(mapped_points, qty, is_outer_spawn=False, style="point"):
    """Bangun daftar koordinat deploy (canonical 1280x720):
    - Untuk outer spawn multi-titik (qty >= 3, len(mapped_points) >= 2, style != 'corners'),
      lakukan interpolasi polyline merata sepanjang garis titik (smooth line sweep)
      dengan jitter organik +/-3px agar pasukan menyebar alami seperti pemain pro.
    - Untuk funnel ('corners'), titik tunggal, qty < 3, atau inner spell, gunakan
      distribusi titik target eksak (+/-4px outer, +/-8px inner spells)."""
    if not mapped_points:
        return []
    try:
        count = int(qty)
    except (ValueError, TypeError):
        count = 0
    if count <= 0:
        return []

    pts = []
    for pt in mapped_points:
        if isinstance(pt, (list, tuple)) and len(pt) >= 2:
            try:
                pts.append((float(pt[0]), float(pt[1])))
            except (ValueError, TypeError):
                continue
    if not pts:
        return []

    norm_style = str(style or "point").strip().lower()
    if is_outer_spawn and count >= 3 and len(pts) >= 2 and norm_style != "corners":
        seg_lengths = []
        total_len = 0.0
        for i in range(len(pts) - 1):
            seg_len = math.hypot(pts[i + 1][0] - pts[i][0], pts[i + 1][1] - pts[i][1])
            seg_lengths.append(seg_len)
            total_len += seg_len

        result = []
        if total_len <= 1e-6:
            bx, by = pts[0]
            for _ in range(count):
                result.append(
                    (
                        int(round(bx)) + random.randint(-3, 3),
                        int(round(by)) + random.randint(-3, 3),
                    )
                )
            return result

        for n in range(count):
            target_dist = (n / float(count - 1)) * total_len
            acc = 0.0
            ix, iy = pts[-1]
            for i, seg_len in enumerate(seg_lengths):
                if seg_len <= 1e-6:
                    continue
                if target_dist <= acc + seg_len or i == len(seg_lengths) - 1:
                    local_t = max(0.0, min(1.0, (target_dist - acc) / seg_len))
                    ix = pts[i][0] + (pts[i + 1][0] - pts[i][0]) * local_t
                    iy = pts[i][1] + (pts[i + 1][1] - pts[i][1]) * local_t
                    break
                acc += seg_len
            result.append(
                (
                    int(round(ix)) + random.randint(-3, 3),
                    int(round(iy)) + random.randint(-3, 3),
                )
            )
        return result

    jitter_px = 4 if is_outer_spawn else 8
    result = []
    for n in range(count):
        cx, cy = pts[n % len(pts)]
        result.append(
            (
                int(round(cx)) + random.randint(-jitter_px, jitter_px),
                int(round(cy)) + random.randint(-jitter_px, jitter_px),
            )
        )
    return result


class AttackLogic:
    HERO_HP_RESCUE_THRESHOLD = 0.48
    WARDEN_HP_RESCUE_THRESHOLD = 0.24
    WARDEN_TEAM_PRESSURE_HP_THRESHOLD = 0.78
    WARDEN_TEAM_PRESSURE_MIN_ELAPSED = 7.0
    _build_smooth_deploy_points = staticmethod(_build_smooth_deploy_points)
    def __init__(self, adb, coords=None):
        self.adb = adb
        self.coords = dict(DEFAULT_COORDS)
        self.slot_coords = []
        self.reward_coords = []
        self._last_reward_idx = None
        if coords:
            self.update_coords(coords)

    @staticmethod
    def _parse_point_list(raw, max_items):
        """Parse coordinate list from JSON string or sequence into up to `max_items` (x, y) tuples."""
        if raw is None:
            return []
        data = raw
        if isinstance(raw, str):
            text = raw.strip()
            if not text:
                return []
            try:
                data = json.loads(text)
            except json.JSONDecodeError:
                return []
        if not isinstance(data, (list, tuple)):
            return []
        parsed = []
        for item in data:
            if len(parsed) >= max_items:
                break
            try:
                if isinstance(item, dict) and "x" in item and "y" in item:
                    x, y = int(round(float(item["x"]))), int(round(float(item["y"])))
                    parsed.append((x, y))
                elif isinstance(item, (list, tuple)) and len(item) >= 2:
                    x, y = int(round(float(item[0]))), int(round(float(item[1])))
                    parsed.append((x, y))
            except (ValueError, TypeError):
                continue
        return parsed

    @classmethod
    def _parse_slot_coords(cls, raw):
        """Parse slot_coords from JSON string or sequence into up to MAX_CALIB_SLOTS (x, y) tuples."""
        return cls._parse_point_list(raw, MAX_CALIB_SLOTS)

    @classmethod
    def _parse_reward_coords(cls, raw):
        """Parse reward_coords from JSON string or sequence into up to MAX_REWARD_POINTS (x, y) tuples."""
        return cls._parse_point_list(raw, MAX_REWARD_POINTS)

    def update_coords(self, coords):
        """Update koordinat secara langsung (live calibration dari GUI tanpa restart)."""
        if not coords:
            return
        for k, v in coords.items():
            if k in ("slot_coords", "reward_coords"):
                continue
            try:
                self.coords[k] = int(round(float(v)))
            except (ValueError, TypeError):
                pass
        if "slot_coords" in coords:
            self.slot_coords = self._parse_slot_coords(coords["slot_coords"])
            if len(self.slot_coords) >= 1:
                self.coords["slot_base_x"] = self.slot_coords[0][0]
                self.coords["slot_y"] = self.slot_coords[0][1]
            if len(self.slot_coords) >= 2:
                self.coords["slot_spacing_x"] = max(
                    20, abs(self.slot_coords[1][0] - self.slot_coords[0][0])
                )
        if "reward_coords" in coords:
            self.reward_coords = self._parse_reward_coords(coords["reward_coords"])
            if len(self.reward_coords) >= 1:
                self.coords["reward_x"] = self.reward_coords[0][0]
                self.coords["reward_y"] = self.reward_coords[0][1]

    @staticmethod
    def _compute_dynamic_reward_cards(banner_pos, screen_shape):
        """Hitung pusat kanonik (1280x720) 3 kartu Pick a Reward relatif terhadap posisi banner
        sehingga akurat di semua rasio layar (16:9, 21:9, 4:3) tanpa kalibrasi manual."""
        if not banner_pos or not screen_shape or len(screen_shape) < 2:
            return None
        img_h, img_w = int(screen_shape[0]), int(screen_shape[1])
        bx, by = banner_pos[0], banner_pos[1]
        if img_w <= 0 or img_h <= 0 or (bx <= 0 and by <= 0):
            return None
        card_y = by + (0.355 * img_h)
        card_dx = 0.356 * img_h
        cards = []
        for mult in (-1.0, 0.0, 1.0):
            nx = max(0.0, min(float(img_w), bx + mult * card_dx))
            ny = max(0.0, min(float(img_h), card_y))
            cx = int(round(nx * 1280.0 / float(img_w)))
            cy = int(round(ny * 720.0 / float(img_h)))
            cards.append((cx, cy))
        return cards

    def handle_pick_reward(self, mode="Focus", ui=None, banner_pos=None, screen_shape=None):
        """Pilih kartu pada popup 'Pick a Reward' sesuai mode ('Focus' atau 'Random').
        - Mode Random/Acak: memilih acak non-berulang di antara 3 kartu (kalibrasi atau deteksi dinamis).
        - Mode Focus/Fokus: memilih kartu 1 atau koordinat kalibrasi Fokus."""
        norm = str(mode or "Focus").strip().lower()
        is_random = norm in ("random", "acak")
        dynamic_cards = self._compute_dynamic_reward_cards(banner_pos, screen_shape)

        if is_random:
            if len(self.reward_coords) >= 2:
                pool = self.reward_coords
            elif dynamic_cards:
                pool = dynamic_cards
            else:
                pool = REWARD_CARD_CENTERS
            indices = list(range(len(pool)))
            if len(indices) > 1 and self._last_reward_idx in indices:
                indices = [i for i in indices if i != self._last_reward_idx]
            chosen_idx = random.choice(indices)
            self._last_reward_idx = chosen_idx
            base_x, base_y = pool[chosen_idx]
            mode_label = f"Random #{chosen_idx + 1}"
        else:
            if self.reward_coords:
                base_x, base_y = self.reward_coords[0]
            else:
                def_x, def_y = REWARD_CARD_CENTERS[0]
                cur_x = self.coords.get("reward_x", def_x)
                cur_y = self.coords.get("reward_y", def_y)
                if dynamic_cards and (cur_x == def_x and cur_y == def_y):
                    base_x, base_y = dynamic_cards[0]
                else:
                    base_x, base_y = cur_x, cur_y
            mode_label = "Focus"

        rx = int(base_x) + random.randint(-6, 6)
        ry = int(base_y) + random.randint(-6, 6)
        if ui is not None:
            ui.log(f"[+] Pick a Reward terdeteksi! Klik kartu ({rx}, {ry}) [Mode: {mode_label}]")
        self.adb.click_canonical(rx, ry)
        return (rx, ry)

    def get_slot_position(self, idx: int):
        """Return canonical (x, y) for slot index `idx`, or None if outside calibrated slots."""
        if self.slot_coords:
            if 0 <= idx < len(self.slot_coords):
                return self.slot_coords[idx]
            return None
        return (
            self.coords["slot_base_x"] + (idx * self.coords["slot_spacing_x"]),
            self.coords["slot_y"],
        )

    @staticmethod
    def _sleep(seconds, ui, step=0.05):
        """Interruptible sleep; return False seketika jika ui.bot_running menjadi False."""
        if seconds <= 0:
            return bool(ui.bot_running)
        end = time.monotonic() + seconds
        while True:
            if not ui.bot_running:
                return False
            remaining = end - time.monotonic()
            if remaining <= 0:
                return True
            time.sleep(min(step, remaining))

    @staticmethod
    def _resolve_pattern_path(unit_type, pattern_name):
        """Cari file JSON pattern: cek strategies/{type} dulu, lalu fallback Spell/Troops."""
        if not pattern_name or pattern_name == "Default":
            return None
        primary = f"strategies/{unit_type}/{pattern_name}.json"
        if os.path.exists(primary):
            return primary
        if unit_type in SPELL_TYPES:
            fallback = f"strategies/Spell/{pattern_name}.json"
            if os.path.exists(fallback):
                return fallback
        if unit_type in TROOP_FALLBACK_TYPES:
            fallback = f"strategies/Troops/{pattern_name}.json"
            if os.path.exists(fallback):
                return fallback
        return None

    @staticmethod
    def _find_pick_reward_banner(eye, screen):
        """Cek cepat (~15ms) apakah popup 3-kartu Pick a Reward sedang menutupi layar.
        Return (found, banner_pos)."""
        if screen is None or eye is None or not hasattr(eye, "find_template"):
            return False, None
        try:
            res = eye.find_template(screen, "templates/pick_reward.png", 0.68)
            if isinstance(res, tuple) and len(res) >= 2 and isinstance(res[0], bool):
                return res[0], (res[1] if res[0] else None)
        except Exception:
            pass
        return False, None

    @classmethod
    def _is_pick_reward_visible(cls, eye, screen):
        found, _ = cls._find_pick_reward_banner(eye, screen)
        return found

    def _invoke_pick_reward(self, reward_mode, ui, banner_pos=None, screen_shape=None):
        """Panggil handle_pick_reward secara aman (kompatibel dengan wrapper/mock 2-arg)."""
        try:
            return self.handle_pick_reward(
                reward_mode, ui, banner_pos=banner_pos, screen_shape=screen_shape
            )
        except TypeError:
            return self.handle_pick_reward(reward_mode, ui)

    def _clear_pick_reward_if_present(
        self, eye, ui, reward_mode="Focus", max_clears=3, capture_fn=None, on_clear=None
    ):
        """Tutup popup Pick a Reward bila muncul secara cepat & verifikasi sampai benar-benar hilang.
        Return True jika sempat menutup popup."""
        cleared = False
        cap = capture_fn if capture_fn is not None else self.adb.capture_screen
        for _ in range(max_clears):
            if not ui.bot_running:
                return cleared
            screen = cap()
            found, banner_pos = self._find_pick_reward_banner(eye, screen)
            if not found:
                break
            ui.log("[!] Pop-up Pick a Reward menghalangi aksi! Menutup cepat lalu lanjut eksekusi...")
            shape = getattr(screen, "shape", None)
            self._invoke_pick_reward(reward_mode, ui, banner_pos=banner_pos, screen_shape=shape)
            cleared = True
            if on_clear is not None:
                on_clear()
            if not self._sleep(0.25, ui):
                return cleared
        return cleared

    def _deploy_slot_guarded(
        self, idx, s, bx, jx, ys, ui, eye, default_delay, reward_mode, start_time, allow_retry=True
    ):
        """Deploy satu slot dengan proteksi Pick a Reward:
        - Cek & tutup popup SEBELUM slot dieksekusi (setelah battle >= 1.5s).
        - Untuk Troops/Siege/CC/Spells (allow_retry=True), cek SETELAH slot selesai;
          jika popup muncul di tengah penempatan sehingga klik terhalang, tutup popup
          lalu otomatis eksekusi ulang slot tersebut 1x."""
        if not ui.bot_running:
            return False
        if s.get("type", "Empty") == "Empty":
            return True

        if (time.time() - start_time) >= 3.0:
            self._clear_pick_reward_if_present(eye, ui, reward_mode)
            if not ui.bot_running:
                return False

        if not self._execute_slot(idx, s, bx, jx, ys, ui, default_delay=default_delay):
            return False

        if allow_retry and (time.time() - start_time) >= 3.0:
            if self._clear_pick_reward_if_present(eye, ui, reward_mode):
                if not ui.bot_running:
                    return False
                ui.log(
                    f"[!] Pick a Reward muncul saat deploy Slot {idx + 1} [{s.get('type')}], "
                    f"mengeksekusi ulang agar tidak ter-skip..."
                )
                return self._execute_slot(idx, s, bx, jx, ys, ui, default_delay=default_delay)

        return bool(ui.bot_running)

    def _trigger_hero_abilities(
        self, hero_slots, ui, screen=None, activated_ability_slots=None
    ):
        """Klik semua slot Hero yang terkalibrasi dan masih aktif untuk mengaktifkan Hero Ability.
        Lewati slot Hero yang sudah abu/mati/ability terpakai pada screenshot asli."""
        if screen is None and hasattr(self.adb, "capture_screen"):
            try:
                screen = self.adb.capture_screen()
            except Exception:
                screen = None
        for i, _ in hero_slots:
            if not ui.bot_running:
                return False
            pos = self.get_slot_position(i)
            if pos is None:
                continue
            if not self._is_hero_ability_available(screen, pos):
                if ui is not None:
                    ui.log(
                        f"[AI] Hero S{i + 1} sudah abu/mati/ability terpakai, skip klik! "
                        f"(Slot S{i + 1} sudah habis/nonaktif (x0))"
                    )
                if activated_ability_slots is not None:
                    activated_ability_slots.add(i)
                continue
            hx = pos[0] + random.randint(-3, 3)
            hy = pos[1] + random.randint(-3, 3)
            self.adb.click_canonical(hx, hy)
            if activated_ability_slots is not None:
                activated_ability_slots.add(i)
            if not self._sleep(0.10 + random.uniform(0.01, 0.04), ui):
                return False
        return True

    @staticmethod
    def _default_delay_for_type(unit_type):
        """Default jeda deploy kanonik (detik) berdasarkan tipe slot."""
        if unit_type in SIEGE_TYPES:
            return 0.25
        if unit_type in HERO_TYPES:
            return 0.35
        if unit_type in SPELL_TYPES:
            return 0.45
        return 0.06

    @staticmethod
    def _resolve_slot_delay(slot_cfg, default_delay):
        """Gunakan custom interval pada konfigurasi slot jika tersedia."""
        delay = default_delay
        raw_interval = (slot_cfg or {}).get("interval", "Default")
        if raw_interval not in (None, "", "Default"):
            text = str(raw_interval).strip().lower()
            if text.endswith("s"):
                text = text[:-1].strip()
            try:
                delay = max(0.0, float(text))
            except (ValueError, TypeError):
                pass
        return delay

    def _is_slot_depleted(self, screen, slot_pos) -> bool:
        """Deteksi apakah slot di bottom bar sudah habis (x0) atau Hero sudah mati/grayed-out.
        Mengembalikan False secara aman jika screen None/invalid atau frame dummy uniform (std < 3.0)."""
        if screen is None or slot_pos is None or cv2 is None or np is None:
            return False
        if not isinstance(screen, np.ndarray) or screen.size == 0 or screen.ndim != 3:
            return False
        if screen.shape[2] < 3:
            return False
        try:
            h, w = int(screen.shape[0]), int(screen.shape[1])
            if h <= 0 or w <= 0:
                return False
            cx, cy = float(slot_pos[0]), float(slot_pos[1])
            sx = int(round(cx * w / 1280.0))
            sy = int(round(cy * h / 720.0))
            rx = max(12, int(w * 0.018))
            ry = max(14, int(h * 0.032))
            x0, x1 = max(0, sx - rx), min(w, sx + rx)
            y0, y1 = max(0, sy - ry), min(h, sy + ry)
            if x1 <= x0 or y1 <= y0:
                return False
            patch = screen[y0:y1, x0:x1, :3]
            if patch.size == 0 or float(patch.std()) < 3.0:
                return False
            hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
            sat = hsv[:, :, 1]
            mean_sat = float(sat.mean())
            vivid_ratio = float((sat >= 50).mean())
            return bool(mean_sat < 26.0 and vivid_ratio < 0.09)
        except Exception:
            return False

    @staticmethod
    def _is_real_screen(screen) -> bool:
        """Return True hanya untuk screenshot BGR 3-channel asli yang tidak uniform (std >= 3.0)."""
        if screen is None or np is None:
            return False
        if not isinstance(screen, np.ndarray) or screen.size == 0 or screen.ndim != 3:
            return False
        if screen.shape[2] < 3:
            return False
        try:
            return bool(float(screen.std()) >= 3.0)
        except Exception:
            return False

    def _is_hero_ability_available(self, screen, slot_pos) -> bool:
        """Return False pada screenshot asli jika slot Hero sudah abu/mati/ability terpakai.
        Pada None atau frame dummy uniform (std < 3.0), return True agar unit test mock tetap lancar."""
        if slot_pos is None:
            return False
        if not self._is_real_screen(screen):
            return True
        return not self._is_slot_depleted(screen, slot_pos)

    @staticmethod
    def _is_warden_hero(hero_cfg) -> bool:
        raw_ai_unit = str((hero_cfg or {}).get("ai_unit") or "").strip()
        raw_scanned = str((hero_cfg or {}).get("scanned_unit") or "").strip()
        unit_hint = (
            raw_ai_unit if (raw_ai_unit and raw_ai_unit.lower() != "auto") else raw_scanned
        ).lower()
        return ("warden" in unit_hint and "apprentice" not in unit_hint) or unit_hint == "gw"

    def _check_hero_hp_rescue(
        self, screen, deployed_hero_slots, activated_ability_slots, ui, battle_elapsed=None
    ) -> int:
        """Closed-loop real-time Hero HP rescue + Smart Grand Warden team-save pressure trigger."""
        if not deployed_hero_slots:
            return 0
        if ui is not None and not getattr(ui, "bot_running", True):
            return 0
        if not self._is_real_screen(screen):
            return 0

        try:
            from army_scanner import read_hero_hp_ratio
        except Exception:
            return 0

        # Pre-scan all deployed Heroes so dead/gray slots are skipped without clicking
        # and Grand Warden can sense simultaneous team-wide damage pressure.
        hp_by_slot = {}
        available_by_slot = {}
        for h_idx, _h_cfg in deployed_hero_slots:
            slot_pos = self.get_slot_position(h_idx)
            if slot_pos is None:
                continue
            avail = self._is_hero_ability_available(screen, slot_pos)
            available_by_slot[h_idx] = avail
            if not avail and h_idx not in activated_ability_slots:
                if ui is not None:
                    ui.log(
                        f"[AI] Hero S{h_idx + 1} sudah abu/mati/ability terpakai, skip klik! "
                        f"(Slot S{h_idx + 1} sudah habis/nonaktif (x0))"
                    )
                activated_ability_slots.add(h_idx)
                continue
            try:
                hp_by_slot[h_idx] = read_hero_hp_ratio(screen, slot_pos)
            except Exception:
                hp_by_slot[h_idx] = None

        rescued = 0
        for h_idx, h_cfg in deployed_hero_slots:
            if ui is not None and not getattr(ui, "bot_running", True):
                break
            if h_idx in activated_ability_slots:
                continue
            if not available_by_slot.get(h_idx, False):
                continue
            hp = hp_by_slot.get(h_idx)
            is_warden = self._is_warden_hero(h_cfg)
            threshold = self.WARDEN_HP_RESCUE_THRESHOLD if is_warden else self.HERO_HP_RESCUE_THRESHOLD

            trigger_reason = None
            if hp is not None and hp <= threshold:
                trigger_reason = (
                    f"[AI] Hero S{h_idx + 1} HP kritis ({int(round(hp * 100))}%)! "
                    f"Auto-aktif Skill Hero darurat!"
                )
            elif is_warden and (
                battle_elapsed is None
                or float(battle_elapsed) >= self.WARDEN_TEAM_PRESSURE_MIN_ELAPSED
            ):
                hurt_others = [
                    o_idx
                    for o_idx, o_hp in hp_by_slot.items()
                    if o_idx != h_idx
                    and o_hp is not None
                    and o_hp < self.WARDEN_TEAM_PRESSURE_HP_THRESHOLD
                ]
                if len(hurt_others) >= 2:
                    trigger_reason = (
                        f"[AI] Grand Warden S{h_idx + 1} Team-Save! "
                        f"{len(hurt_others)} Hero lain HP < "
                        f"{int(self.WARDEN_TEAM_PRESSURE_HP_THRESHOLD * 100)}%, "
                        f"aktifkan Eternal Tome lindungi pasukan!"
                    )

            if trigger_reason:
                if ui is not None:
                    ui.log(trigger_reason)
                triggered = self._trigger_hero_abilities(
                    [(h_idx, h_cfg)],
                    ui,
                    screen=screen,
                    activated_ability_slots=activated_ability_slots,
                )
                activated_ability_slots.add(h_idx)
                rescued += 1
                if not triggered:
                    break
        return rescued

    def _poll_phase4_hero_rescue(
        self, screen, all_hero_slots, activated, ui, elapsed
    ) -> bool:
        """Continuous closed-loop Hero HP rescue & Phase-4 unused-Hero safety net.
        Returns False only if ui.bot_running became False."""
        if not ui.bot_running:
            return False
        if not all_hero_slots or not self._is_real_screen(screen):
            return True
        if not any(i not in activated for i, _ in all_hero_slots):
            return True

        self._check_hero_hp_rescue(
            screen, all_hero_slots, activated, ui, battle_elapsed=elapsed
        )
        if not ui.bot_running:
            return False

        try:
            from army_scanner import read_hero_hp_ratio
        except Exception:
            read_hero_hp_ratio = None

        for h_idx, h_cfg in all_hero_slots:
            if not ui.bot_running:
                return False
            if h_idx in activated:
                continue
            slot_pos = self.get_slot_position(h_idx)
            if slot_pos is None:
                continue
            if not self._is_hero_ability_available(screen, slot_pos):
                if ui is not None:
                    ui.log(
                        f"[AI] Hero S{h_idx + 1} sudah abu/mati/ability terpakai, skip klik! "
                        f"(Slot S{h_idx + 1} sudah habis/nonaktif (x0))"
                    )
                activated.add(h_idx)
                continue
            hp = None
            if read_hero_hp_ratio is not None:
                try:
                    hp = read_hero_hp_ratio(screen, slot_pos)
                except Exception:
                    hp = None
            if elapsed >= 22.0 or (hp is not None and hp < 0.65):
                reason = (
                    f"elapsed {elapsed:.1f}s >= 22s"
                    if elapsed >= 22.0
                    else f"HP {int(round(hp * 100))}% < 65%"
                )
                if ui is not None:
                    ui.log(
                        f"[AI] Phase-4 Safety Net: Hero S{h_idx + 1} masih hidup ({reason}), "
                        f"auto-aktifkan Skill Hero!"
                    )
                if not self._trigger_hero_abilities(
                    [(h_idx, h_cfg)],
                    ui,
                    screen=screen,
                    activated_ability_slots=activated,
                ):
                    return False
                activated.add(h_idx)
        return bool(ui.bot_running)

    @staticmethod
    def _nudge_point_outward(px, py, center_xy=(640.0, 327.0), dist_px: float = 34.0):
        """Shift a Red-Area-blocked outer deploy point outward away from base center Z5
        into safe green perimeter grass, clamped above the bottom Hero Equipment strip (y <= 524)."""
        cx, cy = float(center_xy[0]), float(center_xy[1])
        dx = float(px) - cx
        dy = float(py) - cy
        mag = math.hypot(dx, dy)
        if mag < 1.0:
            dx, dy, mag = 0.0, -1.0, 1.0
        nx = int(round(float(px) + (dx / mag) * float(dist_px)))
        ny = int(round(float(py) + (dy / mag) * float(dist_px)))
        nx = max(44, min(1236, nx))
        ny = max(44, min(524, ny))
        return (nx, ny)

    def _sweep_remaining_active_slots(
        self,
        slots,
        point_map,
        attack_side,
        depleted_slots,
        ui,
        clear_reward_fn=None,
        deployed_siege_slots=None,
    ) -> int:
        """Full-Army & Spell Completion Sweeper: setelah timeline AI selesai, pastikan 100%
        slot aktif non-Hero (Troops/un-deployed Siege/Spells) dihabiskan sampai x0 pada screenshot asli.
        PENTING: Siege yang SUDAH turun (`deployed_siege_slots`) TIDAK BOLEH diklik ulang agar tidak
        memecah Battle Blimp / Log Launcher / Flame Flinger sebelum sampai target!"""
        if not ui.bot_running or not slots or not isinstance(point_map, dict):
            return 0
        screen = self.adb.capture_screen()
        if not ui.bot_running or not self._is_real_screen(screen):
            return 0

        siege_already_out = set(deployed_siege_slots or ())

        outer_point_ids = {f"P{i}" for i in range(1, 17)}
        inner_zone_ids = {f"Z{i}" for i in range(1, 10)}
        side_key = str(attack_side or "NE").strip().upper()
        side_outer_order = {
            "NW": ["P2", "P3", "P1", "P4"],
            "NE": ["P6", "P7", "P5", "P8"],
            "SE": ["P10", "P11", "P9", "P12"],
            "SW": ["P14", "P15", "P13", "P16"],
        }.get(side_key, ["P6", "P7", "P5", "P8"])
        side_spell_order = {
            "NW": ["Z5", "Z4", "Z1", "Z6"],
            "NE": ["Z5", "Z2", "Z1", "Z8"],
            "SE": ["Z5", "Z6", "Z3", "Z4"],
            "SW": ["Z5", "Z8", "Z7", "Z2"],
        }.get(side_key, ["Z5", "Z2", "Z1", "Z8"])

        norm_map = {}
        for k, v in point_map.items():
            uk = str(k).strip().upper()
            if isinstance(v, (list, tuple)) and len(v) >= 2:
                try:
                    norm_map[uk] = (int(round(float(v[0]))), int(round(float(v[1]))))
                except (ValueError, TypeError):
                    continue

        z5_xy = norm_map.get("Z5", (640, 327))

        core_pts = [norm_map[pid] for pid in side_outer_order if pid in norm_map][:3]
        if not core_pts:
            core_pts = [
                norm_map[pid]
                for pid in sorted(
                    (k for k in norm_map if k in outer_point_ids),
                    key=lambda p: int(p[1:]),
                )
            ][:3]
        outward_core_pts = [
            self._nudge_point_outward(x, y, z5_xy, dist_px=38.0) for x, y in core_pts
        ]

        d_keys = sorted(
            (k for k in norm_map if k.startswith("D") and k[1:].isdigit()),
            key=lambda d: int(d[1:]),
        )
        spell_pt_keys = []
        for k in ["Z5"] + d_keys[:3] + side_spell_order:
            if k in norm_map and k not in spell_pt_keys:
                spell_pt_keys.append(k)
        if not spell_pt_keys:
            for k in sorted(k for k in norm_map if k in inner_zone_ids):
                if k not in spell_pt_keys:
                    spell_pt_keys.append(k)
        spell_pts = [norm_map[k] for k in spell_pt_keys]

        swept_passes = 0
        screen_dirty = False
        for slot_idx, slot_cfg in enumerate(slots):
            if not ui.bot_running:
                break
            if slot_idx in depleted_slots:
                continue
            unit_type = (slot_cfg or {}).get("type", "Empty")
            if unit_type == "Empty" or unit_type in HERO_TYPES:
                continue
            if unit_type in SIEGE_TYPES and slot_idx in siege_already_out:
                continue
            slot_pos = self.get_slot_position(slot_idx)
            if slot_pos is None:
                continue

            if screen_dirty:
                if not self._sleep(0.18, ui):
                    return swept_passes
                screen = self.adb.capture_screen()
                if not ui.bot_running or not self._is_real_screen(screen):
                    return swept_passes
                screen_dirty = False

            if self._is_slot_depleted(screen, slot_pos):
                depleted_slots.add(slot_idx)
                continue

            is_spell = unit_type in SPELL_TYPES
            is_siege = unit_type in SIEGE_TYPES
            try:
                cfg_qty = max(1, int((slot_cfg or {}).get("qty", 1)))
            except (ValueError, TypeError):
                cfg_qty = 1

            if is_spell:
                if not spell_pts:
                    continue
                max_passes = 3
                per_pass_qty = min(3, max(1, cfg_qty))
                is_outer = False
                is_single_select = False
                deploy_delay = 0.25
                style = "point"
            else:
                if not core_pts:
                    continue
                if is_siege:
                    max_passes = 1
                    per_pass_qty = 1
                    is_single_select = True
                    deploy_delay = 0.20
                    style = "point"
                else:
                    max_passes = 2
                    per_pass_qty = min(6, max(2, (cfg_qty + 1) // 2))
                    is_single_select = False
                    deploy_delay = 0.06
                    style = "line"
                is_outer = True

            for pass_idx in range(max_passes):
                if not ui.bot_running:
                    return swept_passes
                if pass_idx > 0:
                    if not self._sleep(0.18, ui):
                        return swept_passes
                    screen = self.adb.capture_screen()
                    if not ui.bot_running or not self._is_real_screen(screen):
                        return swept_passes
                    if self._is_slot_depleted(screen, slot_pos):
                        depleted_slots.add(slot_idx)
                        screen_dirty = False
                        break

                if clear_reward_fn is not None:
                    clear_reward_fn()
                    if not ui.bot_running:
                        return swept_passes

                if is_spell:
                    rot = pass_idx % len(spell_pts)
                    pass_pts = spell_pts[rot:] + spell_pts[:rot]
                elif pass_idx > 0 and outward_core_pts:
                    pass_pts = outward_core_pts
                else:
                    pass_pts = core_pts

                if ui is not None:
                    ui.log(
                        f"[AI] Sweeper Slot S{slot_idx + 1} [{unit_type}] masih aktif, "
                        f"habiskan sisa x{per_pass_qty} (pass {pass_idx + 1}/{max_passes})!"
                    )
                if not self._execute_ai_deploy(
                    slot_pos,
                    deploy_delay,
                    pass_pts,
                    per_pass_qty,
                    ui,
                    is_outer_spawn=is_outer,
                    is_hero=is_single_select,
                    style=style,
                ):
                    return swept_passes
                if is_siege:
                    siege_already_out.add(slot_idx)
                swept_passes += 1
                screen_dirty = True

        return swept_passes

    def _execute_ai_deploy(
        self,
        slot_pos,
        delay,
        mapped_points,
        qty,
        ui,
        is_outer_spawn=False,
        is_hero=False,
        style="point",
    ):
        """Pilih slot terkalibrasi (1x untuk Hero/Siege, double-tap untuk Troops/Spells) lalu deploy `qty` klik."""
        if not ui.bot_running:
            return False

        slot_x = int(slot_pos[0]) + random.randint(-4, 4)
        slot_y = int(slot_pos[1]) + random.randint(-4, 4)
        self.adb.click_canonical(slot_x, slot_y)
        if is_hero:
            if not self._sleep(0.07 + random.uniform(0.01, 0.03), ui):
                return False
        else:
            if not self._sleep(0.06 + random.uniform(0.01, 0.02), ui):
                return False
            self.adb.click_canonical(slot_x, slot_y)
            if not self._sleep(0.09 + random.uniform(0.01, 0.03), ui):
                return False

        points = self._build_smooth_deploy_points(
            mapped_points,
            qty,
            is_outer_spawn=is_outer_spawn,
            style=style,
        )
        if not points:
            return bool(ui.bot_running)

        if hasattr(self.adb, "tap_batch_canonical"):
            jitter_d = min(0.04, delay * 0.25) if delay > 0 else 0.0
            self.adb.tap_batch_canonical(
                points,
                delay=delay,
                stop_check=lambda: not ui.bot_running,
                delay_jitter=jitter_d,
            )
            return bool(ui.bot_running)

        for rx, ry in points:
            if not ui.bot_running:
                return False
            self.adb.click_canonical(rx, ry)
            human_delay = max(0.04, delay + random.uniform(-0.02, 0.05))
            if not self._sleep(human_delay, ui):
                return False
        return bool(ui.bot_running)

    def _run_phase4_monitoring(
        self,
        target,
        eye,
        ui,
        start_time,
        hero_slots,
        hero_deployed_at,
        reward_mode="Focus",
        activated_ability_slots=None,
    ):
        """FASE 4 bersama (dipakai deploy_dynamic & deploy_ai_timeline):
        Auto Hero Ability (untuk Hero yang belum diaktifkan), Pick a Reward fast-poll,
        Auto Surrender / End Battle, dan deteksi match selesai alami."""
        if not ui.bot_running:
            return False

        surrender_setting = target.get("surrender", "60s")
        ability_setting = target.get("ability_delay", "20s")
        surrender_time = _parse_seconds(surrender_setting, default=None)
        ability_sec = _parse_seconds(ability_setting, default=None)

        activated = set(activated_ability_slots or ())
        all_hero_slots = list(hero_slots or [])
        remaining_hero_slots = [(i, s) for i, s in all_hero_slots if i not in activated]
        ability_done = (
            (ability_sec is None)
            or (hero_deployed_at is None)
            or (not remaining_hero_slots)
        )

        ui.log(
            f"[*] FASE 4: Monitoring Match (Surrender: {surrender_setting} | "
            f"Ability: {ability_setting})..."
        )

        last_check_ts = time.time()
        last_pick_ts = last_check_ts
        last_hp_ts = last_check_ts
        check_interval = 2.0
        pick_interval = 0.60
        hp_interval = 0.60

        while ui.bot_running:
            now = time.time()
            elapsed = now - start_time

            # Auto Hero Ability (diukur dari hero_deployed_at) dengan proteksi pre & post Pick a Reward
            if not ability_done and (now - hero_deployed_at) >= ability_sec:
                self._clear_pick_reward_if_present(eye, ui, reward_mode)
                if not ui.bot_running:
                    return False
                ui.log(f"[!] Hero Ability Aktif ({ability_setting} setelah deploy Hero)!")
                if not self._trigger_hero_abilities(remaining_hero_slots, ui):
                    return False
                # Jika Pick a Reward tiba-tiba muncul tepat saat klik Hero ult, tutup lalu re-trigger ult!
                if self._clear_pick_reward_if_present(eye, ui, reward_mode):
                    if not ui.bot_running:
                        return False
                    ui.log("[!] Pick a Reward muncul saat Hero Ability, mengaktifkan ulang Skill Hero...")
                    if not self._trigger_hero_abilities(remaining_hero_slots, ui):
                        return False
                for h_idx, _ in remaining_hero_slots:
                    activated.add(h_idx)
                remaining_hero_slots = []
                ability_done = True

            # Auto Surrender (diukur dari mulai battle / deploy pertama)
            if surrender_time is not None and elapsed >= surrender_time:
                if not self._perform_surrender(eye, ui, surrender_time, reward_mode=reward_mode):
                    return False
                break

            # Cek selesai alami & popup Pick a Reward (full check tiap 2.0s)
            if (now - last_check_ts) >= check_interval:
                last_check_ts = now
                last_pick_ts = now
                screen = self.adb.capture_screen()
                if not ui.bot_running:
                    return False
                if screen is not None:
                    if hasattr(eye, "detect_screen"):
                        state, bpos = eye.detect_screen(screen)
                        if state == "PICK_REWARD":
                            self._invoke_pick_reward(
                                reward_mode, ui,
                                banner_pos=bpos,
                                screen_shape=getattr(screen, "shape", None),
                            )
                            if not self._sleep(0.25, ui):
                                return False
                            # Verifikasi cepat jika klik pertama kebetulan saat animasi slide-in
                            self._clear_pick_reward_if_present(eye, ui, reward_mode, max_clears=2)
                            continue
                        if state in (
                            "CONNECTION_LOST",
                            "BATTLE_END",
                            "HOME",
                            "EVENT_CHEST",
                            "EVENT_CONTINUE",
                            "STAR_BONUS",
                        ):
                            ui.log(f"[*] Match selesai secara alami ({state}).")
                            break
                        if state == "SURRENDER_MODAL":
                            ui.log("[*] Modal Surrender terdeteksi, lanjut ke konfirmasi...")
                            break
                    else:
                        if eye.find_template(screen, "templates/return_home.png", 0.65)[0]:
                            ui.log("[*] Match selesai secara alami.")
                            break
                    # Closed-loop Hero HP rescue & safety net memakai frame yang baru saja diambil (zero extra ADB)
                    if (now - last_hp_ts) >= hp_interval and remaining_hero_slots:
                        last_hp_ts = now
                        if not self._poll_phase4_hero_rescue(
                            screen, all_hero_slots, activated, ui, elapsed
                        ):
                            return False
                        remaining_hero_slots = [
                            (i, s) for i, s in all_hero_slots if i not in activated
                        ]
                        if not remaining_hero_slots:
                            ability_done = True
            # Fast-poll Pick a Reward (~15ms) tiap 0.6s agar langsung klik seketika popup muncul!
            elif (now - last_pick_ts) >= pick_interval:
                last_pick_ts = now
                captured_pick_screen = [None]

                def _cap_pick():
                    frm = self.adb.capture_screen()
                    captured_pick_screen[0] = frm
                    return frm

                cleared_pick = self._clear_pick_reward_if_present(
                    eye, ui, reward_mode, max_clears=2, capture_fn=_cap_pick
                )
                if not ui.bot_running:
                    return False
                if (
                    not cleared_pick
                    and (now - last_hp_ts) >= hp_interval
                    and remaining_hero_slots
                ):
                    last_hp_ts = now
                    if not self._poll_phase4_hero_rescue(
                        captured_pick_screen[0], all_hero_slots, activated, ui, elapsed
                    ):
                        return False
                    remaining_hero_slots = [
                        (i, s) for i, s in all_hero_slots if i not in activated
                    ]
                    if not remaining_hero_slots:
                        ability_done = True

            if not self._sleep(0.25 + random.uniform(0.01, 0.05), ui):
                return False

        return bool(ui.bot_running)

    def deploy_ai_timeline(self, plan, target, eye, ui):
        """Eksekusi Battle Timeline dari AI Strategist / Local Funnel dengan pause-aware clock,
        proteksi Pick a Reward, dan transisi mulus ke FASE 4 Monitoring."""
        if not ui.bot_running:
            return False

        raw_timeline = plan.get("timeline") if isinstance(plan, dict) else None
        base_map = plan.get("base_map") if isinstance(plan, dict) else None
        point_map = base_map.get("points") if isinstance(base_map, dict) else None

        if (
            not isinstance(raw_timeline, list)
            or not raw_timeline
            or not isinstance(point_map, dict)
            or not point_map
        ):
            ui.log("[!] Plan AI kosong / tidak valid, beralih ke Mode Manual Pattern...")
            return self.deploy_dynamic(target, eye, ui)

        def _step_time(st):
            try:
                return max(0.0, float(st.get("t", 0.0)))
            except (ValueError, TypeError):
                return 0.0

        steps = sorted([st for st in raw_timeline if isinstance(st, dict)], key=_step_time)
        if not steps:
            ui.log("[!] Timeline AI kosong, beralih ke Mode Manual Pattern...")
            return self.deploy_dynamic(target, eye, ui)

        source = plan.get("source", "ai")
        analysis = str(plan.get("analysis") or "").strip()
        slots = target.get("slots", [])
        reward_mode = target.get("reward_mode", "Focus")

        deploy_steps = [
            st for st in steps if str(st.get("action", "deploy") or "deploy").strip().lower() == "deploy"
        ]
        ui.log(
            f"[*] Mode Auto AI ({source}, {len(steps)} steps / {len(deploy_steps)} deploy): "
            f"{analysis or 'Menjalankan Battle Timeline...'}"
        )

        battle_start = time.time()
        paused_total = 0.0
        deployed_hero_slots = []
        deployed_hero_indices = set()
        deployed_siege_slots = set()
        hero_deployed_at = None
        activated_ability_slots = set()
        depleted_slots = set()
        flushed_troop_slots = set()
        z5_center = point_map.get("Z5", (640, 327))

        # Map scanned_army units by 1-based slot so Hero HP rescue knows Grand Warden even when GUI says "Auto"
        scanned_by_slot = {}
        for entry in (plan.get("scanned_army") or []):
            if isinstance(entry, dict):
                try:
                    sn = int(entry.get("slot", 0))
                    u = str(entry.get("unit", "") or "").strip()
                    if sn >= 1 and u:
                        scanned_by_slot[sn] = u
                except (ValueError, TypeError):
                    pass

        # Track the last deploy step index for each slot so main core troops can auto-flush leftovers
        last_deploy_step_idx = {}
        slot_planned_qty = {}
        for s_idx, st in enumerate(steps):
            if str(st.get("action", "deploy") or "deploy").strip().lower() == "deploy":
                try:
                    sn = int(st.get("slot", 0))
                    sq = max(1, int(st.get("qty", 1)))
                    if sn >= 1:
                        last_deploy_step_idx[sn] = s_idx
                        slot_planned_qty[sn] = slot_planned_qty.get(sn, 0) + sq
                except (ValueError, TypeError):
                    pass

        outer_point_ids = {f"P{i}" for i in range(1, 17)}
        inner_zone_ids = {f"Z{i}" for i in range(1, 10)}
        outer_points = {}
        for k, v in point_map.items():
            uk = str(k).strip().upper()
            if uk in outer_point_ids and isinstance(v, (list, tuple)) and len(v) >= 2:
                try:
                    outer_points[uk] = (int(round(float(v[0]))), int(round(float(v[1]))))
                except (ValueError, TypeError):
                    continue

        last_cap_screen = None
        last_cap_ts = 0.0
        frame_cache_ttl = 0.65

        def _invalidate_frame_cache():
            nonlocal last_cap_screen, last_cap_ts
            last_cap_screen = None
            last_cap_ts = 0.0

        def _get_cached_screen(force=False):
            nonlocal last_cap_screen, last_cap_ts
            now = time.time()
            if (
                not force
                and last_cap_screen is not None
                and 0.0 <= (now - last_cap_ts) < frame_cache_ttl
            ):
                return last_cap_screen
            frame = self.adb.capture_screen()
            if frame is not None:
                last_cap_screen = frame
                last_cap_ts = time.time()
            else:
                _invalidate_frame_cache()
            return frame

        def _clear_reward_timed(max_clears=3, force_fresh=False):
            nonlocal paused_total
            t0 = time.time()
            first_call = [True]

            def _cap():
                use_force = force_fresh and first_call[0]
                first_call[0] = False
                return _get_cached_screen(force=use_force)

            cleared = self._clear_pick_reward_if_present(
                eye,
                ui,
                reward_mode,
                max_clears=max_clears,
                capture_fn=_cap,
                on_clear=_invalidate_frame_cache,
            )
            if cleared:
                _invalidate_frame_cache()
                paused_total += max(0.0, time.time() - t0)
            return cleared

        for step_idx, step in enumerate(steps):
            if not ui.bot_running:
                return False

            target_t = _step_time(step)
            wait_rem = target_t - (time.time() - battle_start - paused_total)
            if wait_rem > 0:
                poll_during_wait = wait_rem >= 1.0
                last_wait_poll = time.time()
                while ui.bot_running:
                    now = time.time()
                    rem = target_t - (now - battle_start - paused_total)
                    if rem <= 0:
                        break
                    if (
                        poll_during_wait
                        and (now - battle_start) >= 3.0
                        and (now - last_wait_poll) >= 0.60
                    ):
                        last_wait_poll = now
                        cleared = _clear_reward_timed(max_clears=2, force_fresh=True)
                        if not ui.bot_running:
                            return False
                        if cleared:
                            continue
                        if any(
                            h_idx not in activated_ability_slots
                            for h_idx, _ in deployed_hero_slots
                        ):
                            rescued = self._check_hero_hp_rescue(
                                _get_cached_screen(),
                                deployed_hero_slots,
                                activated_ability_slots,
                                ui,
                                battle_elapsed=max(0.0, now - battle_start - paused_total),
                            )
                            if not ui.bot_running:
                                return False
                            if rescued:
                                _invalidate_frame_cache()
                    if not self._sleep(min(0.15, rem), ui):
                        return False

            if not ui.bot_running:
                return False

            action = str(step.get("action", "deploy") or "deploy").strip().lower()
            note = str(step.get("note") or "").strip()
            try:
                slot_num = int(step.get("slot", 0))
            except (ValueError, TypeError):
                continue

            if action == "ability":
                _clear_reward_timed()
                if not ui.bot_running:
                    return False

                if slot_num == 0:
                    if deployed_hero_slots:
                        candidate_heroes = [
                            (i, s)
                            for i, s in deployed_hero_slots
                            if i not in activated_ability_slots
                        ]
                    else:
                        candidate_heroes = [
                            (i, s)
                            for i, s in enumerate(slots)
                            if s.get("type") in HERO_TYPES
                            and self.get_slot_position(i) is not None
                            and i not in activated_ability_slots
                        ]
                elif slot_num >= 1:
                    slot_idx = slot_num - 1
                    if slot_idx in activated_ability_slots:
                        continue
                    slot_pos = self.get_slot_position(slot_idx)
                    if slot_pos is None:
                        ui.log(
                            f"[!] Skip Slot {slot_num}: belum dikalibrasi "
                            f"(hanya {len(self.slot_coords)} slot terkalibrasi)."
                        )
                        continue
                    slot_cfg = slots[slot_idx] if 0 <= slot_idx < len(slots) else {"type": "Hero"}
                    candidate_heroes = [(slot_idx, slot_cfg)]
                else:
                    continue

                if not candidate_heroes:
                    continue

                screen = _get_cached_screen()
                if not ui.bot_running:
                    return False

                target_heroes = []
                for h_idx, h_cfg in candidate_heroes:
                    h_pos = self.get_slot_position(h_idx)
                    if h_pos is None:
                        continue
                    if not self._is_hero_ability_available(screen, h_pos):
                        ui.log(
                            f"[AI] Hero S{h_idx + 1} sudah abu/mati/ability terpakai, skip klik! "
                            f"(Slot S{h_idx + 1} sudah habis/nonaktif (x0))"
                        )
                        activated_ability_slots.add(h_idx)
                        continue
                    target_heroes.append((h_idx, h_cfg))

                if not target_heroes:
                    continue

                slot_label = "Semua" if slot_num == 0 else f"S{slot_num}"
                ui.log(
                    f"[AI] Hero Ability Aktif (Slot {slot_label})"
                    f"{f' - {note}' if note else ''}!"
                )
                if not self._trigger_hero_abilities(
                    target_heroes,
                    ui,
                    screen=screen,
                    activated_ability_slots=activated_ability_slots,
                ):
                    return False
                _invalidate_frame_cache()
                if _clear_reward_timed():
                    if not ui.bot_running:
                        return False
                    ui.log(
                        "[!] Pick a Reward muncul saat AI Hero Ability, "
                        "mengaktifkan ulang Skill Hero..."
                    )
                    if not self._trigger_hero_abilities(
                        target_heroes,
                        ui,
                        screen=None,
                        activated_ability_slots=activated_ability_slots,
                    ):
                        return False
                    _invalidate_frame_cache()
                for h_idx, _ in target_heroes:
                    activated_ability_slots.add(h_idx)
                continue

            if slot_num < 1:
                continue

            slot_idx = slot_num - 1
            slot_pos = self.get_slot_position(slot_idx)
            if slot_pos is None:
                ui.log(
                    f"[!] Skip Slot {slot_num}: belum dikalibrasi "
                    f"(hanya {len(self.slot_coords)} slot terkalibrasi)."
                )
                continue

            if action == "siege_pop":
                _clear_reward_timed()
                if not ui.bot_running:
                    return False
                ui.log(f"[AI] Pecah Siege (Slot S{slot_num})!{f' ({note})' if note else ''}")
                sx = int(slot_pos[0]) + random.randint(-3, 3)
                sy = int(slot_pos[1]) + random.randint(-3, 3)
                self.adb.click_canonical(sx, sy)
                _invalidate_frame_cache()
                if not self._sleep(0.12 + random.uniform(0.01, 0.04), ui):
                    return False
                continue

            if action != "deploy":
                continue

            slot_cfg = slots[slot_idx] if 0 <= slot_idx < len(slots) else {}
            unit_type = slot_cfg.get("type", "Troops")
            if unit_type == "Empty":
                continue
            if slot_idx in depleted_slots:
                ui.log(f"[AI] Skip Slot S{slot_num}: sudah habis (x0).")
                continue

            is_outer_unit = unit_type not in SPELL_TYPES
            raw_pts = step.get("points") or []
            mapped_pts = []
            valid_ids = []
            remapped_notes = []
            for pid in raw_pts:
                key = str(pid).strip().upper()
                if is_outer_unit and key not in outer_point_ids and (key in inner_zone_ids or key in point_map):
                    if not outer_points:
                        continue
                    z_coord = point_map.get(key)
                    if isinstance(z_coord, (list, tuple)) and len(z_coord) >= 2:
                        try:
                            zx, zy = float(z_coord[0]), float(z_coord[1])
                            nearest_pid, nearest_xy = min(
                                outer_points.items(),
                                key=lambda item: (item[1][0] - zx) ** 2 + (item[1][1] - zy) ** 2,
                            )
                        except (ValueError, TypeError):
                            nearest_pid, nearest_xy = next(iter(outer_points.items()))
                    else:
                        nearest_pid, nearest_xy = next(iter(outer_points.items()))
                    mapped_pts.append(nearest_xy)
                    valid_ids.append(nearest_pid)
                    remapped_notes.append(f"{key}->{nearest_pid}")
                    continue
                if key in point_map:
                    coord = point_map[key]
                    if isinstance(coord, (list, tuple)) and len(coord) >= 2:
                        try:
                            mapped_pts.append(
                                (int(round(float(coord[0]))), int(round(float(coord[1]))))
                            )
                            valid_ids.append(key)
                        except (ValueError, TypeError):
                            continue
            if remapped_notes:
                ui.log(
                    f"[!] Red-Area Safety: remap Slot {slot_num} [{unit_type}] "
                    f"{', '.join(remapped_notes)}"
                )
            if not mapped_pts:
                ui.log(
                    f"[!] Skip AI Step Slot {slot_num}: tidak ada titik koordinat valid ({raw_pts})."
                )
                continue

            try:
                qty = max(1, int(step.get("qty", slot_cfg.get("qty", 1))))
            except (ValueError, TypeError):
                qty = 1

            delay = self._resolve_slot_delay(slot_cfg, self._default_delay_for_type(unit_type))
            style = str(step.get("style", "") or "").strip().lower() or "point"

            if (time.time() - battle_start) >= 3.0:
                _clear_reward_timed()
                if not ui.bot_running:
                    return False

            screen = _get_cached_screen()
            if not ui.bot_running:
                return False
            if (
                np is not None
                and isinstance(screen, np.ndarray)
                and screen.size > 0
                and screen.ndim == 3
                and self._is_slot_depleted(screen, slot_pos)
            ):
                ui.log(f"[AI] Slot S{slot_num} sudah habis/nonaktif (x0), skip tanpa spam!")
                depleted_slots.add(slot_idx)
                continue

            pts_label = ",".join(valid_ids[:4]) + ("..." if len(valid_ids) > 4 else "")
            ui.log(
                f" -> [AI t={target_t:.1f}s] Slot {slot_num} [{unit_type}] x{qty} @ {pts_label}"
                f"{f' ({note})' if note else ''}"
            )

            is_hero = unit_type in HERO_TYPES
            is_single_select = is_hero or (unit_type in SIEGE_TYPES)
            if not self._execute_ai_deploy(
                slot_pos,
                delay,
                mapped_pts,
                qty,
                ui,
                is_outer_spawn=is_outer_unit,
                is_hero=is_single_select,
                style=style,
            ):
                return False
            _invalidate_frame_cache()

            if unit_type in SIEGE_TYPES:
                deployed_siege_slots.add(slot_idx)

            if is_hero:
                # Red-Area Hero Spawn Guard: if real screenshot shows Hero is still colored
                # AND has NO green HP bar yet, the tap hit a Red Area -> retry outward!
                if mapped_pts:
                    chk_hero_scr = _get_cached_screen(force=True)
                    if (
                        self._is_real_screen(chk_hero_scr)
                        and not self._is_slot_depleted(chk_hero_scr, slot_pos)
                    ):
                        try:
                            from army_scanner import read_hero_hp_ratio
                            if read_hero_hp_ratio(chk_hero_scr, slot_pos) is None:
                                nudged_hero_pt = self._nudge_point_outward(
                                    mapped_pts[0][0], mapped_pts[0][1], z5_center, dist_px=38.0
                                )
                                ui.log(
                                    f"[AI] Hero S{slot_num} terkena Red Area, "
                                    f"retry geser keluar ke {nudged_hero_pt}!"
                                )
                                if not self._execute_ai_deploy(
                                    slot_pos,
                                    delay,
                                    [nudged_hero_pt],
                                    1,
                                    ui,
                                    is_outer_spawn=True,
                                    is_hero=True,
                                    style="point",
                                ):
                                    return False
                                _invalidate_frame_cache()
                        except Exception:
                            pass
                if slot_idx not in deployed_hero_indices:
                    deployed_hero_indices.add(slot_idx)
                    enriched_cfg = dict(slot_cfg) if isinstance(slot_cfg, dict) else {"type": "Hero"}
                    if (
                        not str(enriched_cfg.get("ai_unit", "") or "").strip()
                        or str(enriched_cfg.get("ai_unit", "")).strip().lower() == "auto"
                    ) and slot_num in scanned_by_slot:
                        enriched_cfg["scanned_unit"] = scanned_by_slot[slot_num]
                    deployed_hero_slots.append((slot_idx, enriched_cfg))
                hero_deployed_at = time.time()
            elif (time.time() - battle_start) >= 3.0:
                if _clear_reward_timed():
                    if not ui.bot_running:
                        return False
                    ui.log(
                        f"[!] Pick a Reward muncul saat AI deploy Slot {slot_num} [{unit_type}], "
                        f"mengeksekusi ulang agar tidak ter-skip..."
                    )
                    if not self._execute_ai_deploy(
                        slot_pos,
                        delay,
                        mapped_pts,
                        qty,
                        ui,
                        is_outer_spawn=is_outer_unit,
                        is_hero=is_single_select,
                        style=style,
                    ):
                        return False
                    _invalidate_frame_cache()

            # Main Core Troop Leftover Flush: after final wave of a main troop slot (qty >= 4),
            # if a real screenshot shows the slot is STILL NOT gray (x0) because 1-3 taps hit a Red Area,
            # flush remaining troops cleanly onto the safest outer point so ZERO Dragons sit unused!
            if (
                unit_type in TROOP_TYPES
                and slot_idx not in flushed_troop_slots
                and last_deploy_step_idx.get(slot_num) == step_idx
                and slot_planned_qty.get(slot_num, 0) >= 4
            ):
                flushed_troop_slots.add(slot_idx)
                if not self._sleep(0.22, ui):
                    return False
                chk_screen = _get_cached_screen(force=True)
                if (
                    np is not None
                    and isinstance(chk_screen, np.ndarray)
                    and chk_screen.size > 0
                    and chk_screen.ndim == 3
                    and float(chk_screen.std()) >= 3.0
                    and not self._is_slot_depleted(chk_screen, slot_pos)
                ):
                    flush_qty = min(4, max(2, slot_planned_qty.get(slot_num, 4) // 3))
                    outward_flush_pts = [
                        self._nudge_point_outward(px, py, z5_center, dist_px=34.0)
                        for px, py in mapped_pts[:2]
                    ]
                    ui.log(
                        f"[AI] Slot S{slot_num} [{unit_type}] masih tersisa di bar (Red Area), "
                        f"auto-flush x{flush_qty} geser keluar ke titik aman!"
                    )
                    if not self._execute_ai_deploy(
                        slot_pos,
                        0.06,
                        outward_flush_pts or mapped_pts[:2],
                        flush_qty,
                        ui,
                        is_outer_spawn=True,
                        is_hero=False,
                        style="line",
                    ):
                        return False
                    _invalidate_frame_cache()

        self._sweep_remaining_active_slots(
            slots=slots,
            point_map=point_map,
            attack_side=plan.get("attack_side"),
            depleted_slots=depleted_slots,
            ui=ui,
            clear_reward_fn=(
                (lambda: _clear_reward_timed(max_clears=2, force_fresh=True))
                if (time.time() - battle_start) >= 3.0
                else None
            ),
            deployed_siege_slots=deployed_siege_slots,
        )
        if not ui.bot_running:
            return False

        return self._run_phase4_monitoring(
            target=target,
            eye=eye,
            ui=ui,
            start_time=battle_start,
            hero_slots=deployed_hero_slots,
            hero_deployed_at=hero_deployed_at,
            reward_mode=reward_mode,
            activated_ability_slots=activated_ability_slots,
        )

    def deploy_dynamic(self, target, eye, ui):
        if not ui.bot_running:
            return False

        start_time = time.time()
        y_slot = self.coords["slot_y"]
        base_x = self.coords["slot_base_x"]
        jarak_x = self.coords["slot_spacing_x"]
        slots = target.get("slots", [])
        reward_mode = target.get("reward_mode", "Focus")

        ui.log("[*] Memulai Serangan dengan Humanized Randomization...")

        # --- FASE 1: TROOPS ---
        if not ui.bot_running:
            return False
        troop_slots = [(i, s) for i, s in enumerate(slots) if s.get("type") in TROOP_TYPES]
        if troop_slots:
            ui.log("[*] FASE 1: Deploy Troops...")
            for i, s in troop_slots:
                if not ui.bot_running:
                    return False
                if not self._deploy_slot_guarded(
                    i, s, base_x, jarak_x, y_slot, ui, eye,
                    default_delay=0.06, reward_mode=reward_mode,
                    start_time=start_time, allow_retry=True,
                ):
                    return False

        # --- FASE 1b: SIEGE / CC ---
        if not ui.bot_running:
            return False
        siege_slots = [(i, s) for i, s in enumerate(slots) if s.get("type") in SIEGE_TYPES]
        if siege_slots:
            ui.log("[*] FASE 1b: Deploy Siege / CC...")
            for i, s in siege_slots:
                if not ui.bot_running:
                    return False
                if not self._deploy_slot_guarded(
                    i, s, base_x, jarak_x, y_slot, ui, eye,
                    default_delay=0.25, reward_mode=reward_mode,
                    start_time=start_time, allow_retry=True,
                ):
                    return False

        # --- FASE 2: HERO ---
        if not ui.bot_running:
            return False
        hero_slots = [(i, s) for i, s in enumerate(slots) if s.get("type") in HERO_TYPES]
        hero_deployed_at = None
        if hero_slots:
            ui.log("[*] FASE 2: Menurunkan Hero...")
            for i, s in hero_slots:
                if not ui.bot_running:
                    return False
                # Pre-check popup sebelum tiap Hero (tanpa post-retry agar tidak memicu Hero Ability terlalu awal)
                if not self._deploy_slot_guarded(
                    i, s, base_x, jarak_x, y_slot, ui, eye,
                    default_delay=0.35, reward_mode=reward_mode,
                    start_time=start_time, allow_retry=False,
                ):
                    return False
            # Timer Hero Ability dimulai TEPAT setelah Fase 2 selesai
            hero_deployed_at = time.time()

        # --- FASE 3: SPELL ---
        if not ui.bot_running:
            return False
        spell_slots = [(i, s) for i, s in enumerate(slots) if s.get("type") in SPELL_TYPES]
        if spell_slots:
            ui.log("[*] FASE 3: Melepaskan Spell...")
            if not self._sleep(0.7 + random.uniform(0.05, 0.2), ui):
                return False
            for i, s in spell_slots:
                if not ui.bot_running:
                    return False
                if not self._deploy_slot_guarded(
                    i, s, base_x, jarak_x, y_slot, ui, eye,
                    default_delay=0.6, reward_mode=reward_mode,
                    start_time=start_time, allow_retry=True,
                ):
                    return False

        # --- FASE 4: MONITORING ABILITY & SURRENDER ---
        return self._run_phase4_monitoring(
            target=target,
            eye=eye,
            ui=ui,
            start_time=start_time,
            hero_slots=hero_slots,
            hero_deployed_at=hero_deployed_at,
            reward_mode=reward_mode,
            activated_ability_slots=None,
        )

    def _perform_surrender(self, eye, ui, surrender_time, reward_mode="Focus"):
        """Klik Surrender lalu Okay memakai deteksi template dulu (fallback koordinat kanonik),
        dengan penanganan popup Pick a Reward dan 1x retry jika modal Surrender masih muncul."""
        ui.log(f"[!] Waktu habis ({int(surrender_time)}s). Menyerah...")

        if not ui.bot_running:
            return False

        # 1. Klik tombol Surrender / End Battle (tangani dulu jika popup Pick a Reward menghalangi
        #    atau battle sudah selesai alami seperti 3 bintang)
        screen = self.adb.capture_screen()
        if screen is not None and hasattr(eye, "detect_screen"):
            st_pre, _ = eye.detect_screen(screen)
            if st_pre == "PICK_REWARD":
                self.handle_pick_reward(reward_mode, ui)
                if not self._sleep(0.45, ui):
                    return False
                screen = self.adb.capture_screen()
            elif st_pre in (
                "BATTLE_END",
                "HOME",
                "EVENT_CHEST",
                "EVENT_CONTINUE",
                "STAR_BONUS",
            ):
                ui.log(f"[*] Battle sudah berakhir ({st_pre}), tidak perlu surrender.")
                return True

        clicked_surrender = False
        if screen is not None:
            for btn_tpl in ("templates/surrender_button.png", "templates/end_battle_button.png"):
                found, pos = eye.find_template(screen, btn_tpl, 0.65)
                if found:
                    self.adb.click(pos[0], pos[1])
                    clicked_surrender = True
                    break
        if not clicked_surrender:
            self.adb.click_canonical(
                self.coords["surrender_x"] + random.randint(-3, 3),
                self.coords["surrender_y"] + random.randint(-3, 3),
            )

        if not self._sleep(0.6 + random.uniform(0.05, 0.12), ui):
            return False

        # 2. Klik tombol Okay (retry sekali jika SURRENDER_MODAL masih terlihat)
        for attempt in range(2):
            if not ui.bot_running:
                return False

            screen = self.adb.capture_screen()
            clicked_ok = False
            if screen is not None:
                found_ok, pos_ok = eye.find_template(screen, "templates/surrender_okay.png", 0.65)
                if found_ok:
                    self.adb.click(pos_ok[0], pos_ok[1])
                    clicked_ok = True
                elif attempt == 0:
                    # Jika popup Pick a Reward muncul di sela surrender, tutup dulu lalu coba lagi
                    if hasattr(eye, "detect_screen"):
                        st, _ = eye.detect_screen(screen)
                        if st == "PICK_REWARD":
                            self.handle_pick_reward(reward_mode, ui)
                            if not self._sleep(0.45, ui):
                                return False
                            retry_screen = self.adb.capture_screen()
                            if retry_screen is not None:
                                f_ok2, p_ok2 = eye.find_template(
                                    retry_screen, "templates/surrender_okay.png", 0.65
                                )
                                if f_ok2:
                                    self.adb.click(p_ok2[0], p_ok2[1])
                                    clicked_ok = True
                                else:
                                    # Jika klik Surrender tadi terhalang Pick a Reward sehingga tombol masih ada,
                                    # klik ulang Surrender/End Battle lalu klik Okay!
                                    for btn_tpl in (
                                        "templates/surrender_button.png",
                                        "templates/end_battle_button.png",
                                    ):
                                        f_s2, p_s2 = eye.find_template(retry_screen, btn_tpl, 0.65)
                                        if f_s2:
                                            ui.log("[!] Klik Surrender terhalang Pick a Reward, mengulang Surrender...")
                                            self.adb.click(p_s2[0], p_s2[1])
                                            if not self._sleep(0.6, ui):
                                                return False
                                            ok_scr = self.adb.capture_screen()
                                            if ok_scr is not None:
                                                f_ok3, p_ok3 = eye.find_template(
                                                    ok_scr, "templates/surrender_okay.png", 0.65
                                                )
                                                if f_ok3:
                                                    self.adb.click(p_ok3[0], p_ok3[1])
                                                    clicked_ok = True
                                            break
                        elif st in (
                            "BATTLE_END",
                            "HOME",
                            "EVENT_CHEST",
                            "EVENT_CONTINUE",
                            "STAR_BONUS",
                        ):
                            return True
                    if not clicked_ok:
                        self.adb.click_canonical(
                            self.coords["confirm_x"] + random.randint(-4, 4),
                            self.coords["confirm_y"] + random.randint(-4, 4),
                        )
                        clicked_ok = True
                else:
                    # Attempt ke-2 tapi modal sudah hilang
                    break
            elif attempt == 0:
                self.adb.click_canonical(
                    self.coords["confirm_x"] + random.randint(-4, 4),
                    self.coords["confirm_y"] + random.randint(-4, 4),
                )
                clicked_ok = True
            else:
                break

            if attempt == 0 and clicked_ok:
                if not self._sleep(0.6, ui):
                    return False
                verify_screen = self.adb.capture_screen()
                if verify_screen is None:
                    break
                still_modal = False
                if hasattr(eye, "detect_screen"):
                    st, _ = eye.detect_screen(verify_screen)
                    still_modal = st == "SURRENDER_MODAL"
                else:
                    still_modal = eye.find_template(
                        verify_screen, "templates/surrender_okay.png", 0.65
                    )[0]
                if still_modal:
                    ui.log("[!] Modal Surrender masih terlihat, coba klik Okay lagi...")
                    continue
                break

        return bool(ui.bot_running)

    def _execute_slot(self, idx, s, bx, jx, ys, ui, default_delay):
        if not ui.bot_running:
            return False

        unit_type = s.get("type", "Empty")
        if unit_type == "Empty":
            return True

        pos = self.get_slot_position(idx)
        if pos is None:
            ui.log(
                f"[!] Skip Slot {idx + 1}: belum dikalibrasi "
                f"(hanya {len(self.slot_coords)} slot terkalibrasi)."
            )
            return True

        # Penentuan Custom Interval
        delay = default_delay
        raw_interval = s.get("interval", "Default")
        if raw_interval not in (None, "", "Default"):
            try:
                delay = max(0.0, float(raw_interval))
            except (ValueError, TypeError):
                pass

        pattern_name = s.get("pattern", "Default")
        path = self._resolve_pattern_path(unit_type, pattern_name)
        marks = []
        if path:
            try:
                with open(path, "r", encoding="utf-8") as f:
                    loaded = json.load(f)
                if isinstance(loaded, list):
                    marks = [p for p in loaded if isinstance(p, dict) and "x" in p and "y" in p]
            except (OSError, json.JSONDecodeError) as e:
                ui.log(f"[!] Skip Slot {idx + 1}: Gagal baca pattern '{pattern_name}' ({e}).")
                return True

        if not marks:
            ui.log(f"[!] Skip Slot {idx + 1}: Pattern {unit_type} belum dipilih / tidak ditemukan.")
            return True

        try:
            qty = max(1, int(s.get("qty", 1)))
        except (ValueError, TypeError):
            qty = 1

        ui.log(f" -> Slot {idx + 1} [{unit_type}]: Klik {qty}x (Jeda ~{delay:.2f}s)")

        # DOUBLE TAP SLOT BAWAH (Random offset kecil biar tidak statis)
        slot_x = pos[0] + random.randint(-4, 4)
        slot_y = pos[1] + random.randint(-3, 3)

        if not ui.bot_running:
            return False
        self.adb.click_canonical(slot_x, slot_y)
        if not self._sleep(0.12 + random.uniform(0.01, 0.05), ui):
            return False
        self.adb.click_canonical(slot_x, slot_y)
        if not self._sleep(0.18 + random.uniform(0.02, 0.06), ui):
            return False

        # Siapkan koordinat deploy ter-humanisasi (radius +/-5px)
        points = []
        for n in range(qty):
            pt = marks[n % len(marks)]
            points.append((pt["x"] + random.randint(-5, 5), pt["y"] + random.randint(-5, 5)))

        # Gunakan fast batch tap jika tersedia di ADBController
        if hasattr(self.adb, "tap_batch_canonical"):
            jitter_d = min(0.04, delay * 0.25) if delay > 0 else 0.0
            self.adb.tap_batch_canonical(
                points,
                delay=delay,
                stop_check=lambda: not ui.bot_running,
                delay_jitter=jitter_d,
            )
            return bool(ui.bot_running)

        # Fallback aman untuk mock ADB lama
        for rx, ry in points:
            if not ui.bot_running:
                return False
            self.adb.click_canonical(rx, ry)
            human_delay = max(0.05, delay + random.uniform(-0.02, 0.06))
            if not self._sleep(human_delay, ui):
                return False
        return bool(ui.bot_running)
