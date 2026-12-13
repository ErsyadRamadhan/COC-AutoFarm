import json
import os
import random
import time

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


class AttackLogic:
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

    def _clear_pick_reward_if_present(self, eye, ui, reward_mode="Focus", max_clears=3):
        """Tutup popup Pick a Reward bila muncul secara cepat & verifikasi sampai benar-benar hilang.
        Return True jika sempat menutup popup."""
        cleared = False
        for _ in range(max_clears):
            if not ui.bot_running:
                return cleared
            screen = self.adb.capture_screen()
            found, banner_pos = self._find_pick_reward_banner(eye, screen)
            if not found:
                break
            ui.log("[!] Pop-up Pick a Reward menghalangi aksi! Menutup cepat lalu lanjut eksekusi...")
            shape = getattr(screen, "shape", None)
            self._invoke_pick_reward(reward_mode, ui, banner_pos=banner_pos, screen_shape=shape)
            cleared = True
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

    def _trigger_hero_abilities(self, hero_slots, ui):
        """Klik semua slot Hero yang terkalibrasi untuk mengaktifkan Hero Ability."""
        for i, _ in hero_slots:
            if not ui.bot_running:
                return False
            pos = self.get_slot_position(i)
            if pos is None:
                continue
            hx = pos[0] + random.randint(-3, 3)
            hy = pos[1] + random.randint(-3, 3)
            self.adb.click_canonical(hx, hy)
            if not self._sleep(0.10 + random.uniform(0.01, 0.04), ui):
                return False
        return True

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
        if not ui.bot_running:
            return False

        surrender_setting = target.get("surrender", "60s")
        ability_setting = target.get("ability_delay", "20s")
        surrender_time = _parse_seconds(surrender_setting, default=None)
        ability_sec = _parse_seconds(ability_setting, default=None)

        ability_done = (ability_sec is None) or (hero_deployed_at is None) or (not hero_slots)

        ui.log(
            f"[*] FASE 4: Monitoring Match (Surrender: {surrender_setting} | "
            f"Ability: {ability_setting})..."
        )

        last_check_ts = time.time()
        last_pick_ts = last_check_ts
        check_interval = 2.0
        pick_interval = 0.60

        while ui.bot_running:
            now = time.time()
            elapsed = now - start_time

            # Auto Hero Ability (diukur dari hero_deployed_at) dengan proteksi pre & post Pick a Reward
            if not ability_done and (now - hero_deployed_at) >= ability_sec:
                self._clear_pick_reward_if_present(eye, ui, reward_mode)
                if not ui.bot_running:
                    return False
                ui.log(f"[!] Hero Ability Aktif ({ability_setting} setelah deploy Hero)!")
                if not self._trigger_hero_abilities(hero_slots, ui):
                    return False
                # Jika Pick a Reward tiba-tiba muncul tepat saat klik Hero ult, tutup lalu re-trigger ult!
                if self._clear_pick_reward_if_present(eye, ui, reward_mode):
                    if not ui.bot_running:
                        return False
                    ui.log("[!] Pick a Reward muncul saat Hero Ability, mengaktifkan ulang Skill Hero...")
                    if not self._trigger_hero_abilities(hero_slots, ui):
                        return False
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
            # Fast-poll Pick a Reward (~15ms) tiap 0.6s agar langsung klik seketika popup muncul!
            elif (now - last_pick_ts) >= pick_interval:
                last_pick_ts = now
                self._clear_pick_reward_if_present(eye, ui, reward_mode, max_clears=2)

            if not self._sleep(0.25 + random.uniform(0.01, 0.05), ui):
                return False

        return bool(ui.bot_running)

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
