import random
import time

HOME_TEMPLATES = [
    "templates/battle_button.png",
    "templates/attack_button.png",
]


def parse_reload_delay(value):
    """Parse reload_delay setting ('Auto', '1m'..'10m', 'Off', '30s') into seconds or None.

    Returns:
        None  -> Auto-reload disabled ('Off')
        0.0   -> Immediate reload ('Auto')
        float -> Wait duration in seconds before clicking RELOAD
    """
    if value is None:
        return 0.0
    text = str(value).strip().lower()
    if not text or text in ("auto", "instant", "0", "0m", "0s"):
        return 0.0
    if text == "off":
        return None
    if text.endswith("menit"):
        num_str = text[:-5].strip()
        mult = 60.0
    elif text.endswith("min"):
        num_str = text[:-3].strip()
        mult = 60.0
    elif text.endswith("m"):
        num_str = text[:-1].strip()
        mult = 60.0
    elif text.endswith("s"):
        num_str = text[:-1].strip()
        mult = 1.0
    else:
        num_str = text
        mult = 60.0
    try:
        sec = float(num_str) * mult
        return max(0.0, sec)
    except ValueError:
        return 0.0


def evaluate_loot(gold, elixir, dark, min_gold, min_elixir, min_dark, loot_mode="AND"):
    """Evaluasi apakah loot memenuhi target sesuai mode ('AND', 'OR', 'TOTAL')."""
    mode = (loot_mode or "AND").strip().upper()
    if mode == "OR":
        checks = []
        if min_gold > 0:
            checks.append(gold >= min_gold)
        if min_elixir > 0:
            checks.append(elixir >= min_elixir)
        if min_dark > 0:
            checks.append(dark >= min_dark)
        return any(checks) if checks else True

    if mode == "TOTAL":
        total_ok = (gold + elixir) >= (min_gold + min_elixir)
        dark_ok = (min_dark == 0) or (dark >= min_dark)
        return total_ok and dark_ok

    # Default: AND (input 0 = diabaikan / lolos)
    cek_gold = (min_gold == 0) or (gold >= min_gold)
    cek_elixir = (min_elixir == 0) or (elixir >= min_elixir)
    cek_dark = (min_dark == 0) or (dark >= min_dark)
    return cek_gold and cek_elixir and cek_dark


class BotEngine:
    def __init__(self, ui):
        self.ui = ui
        self.STATE = "DETECT_SCREEN"
        self._state_since = time.time()
        self.returning_since = 0.0
        self.confirm_since = 0.0
        self._status_logged = False
        self.search_misses = 0
        self.detect_misses = 0
        self.attacks_completed = 0
        self._stopped_notified = False
        self._zoomed_out_search = False
        self._pending_ai_plan = None

    # ---------- HELPERS ----------

    def _set_state(self, new_state):
        self.STATE = new_state
        self._state_since = time.time()
        if hasattr(self.ui, "set_engine_state"):
            self.ui.set_engine_state(new_state)

    def _update_stats(self, attacks=0, skips=0, gold=0, elixir=0, dark=0):
        if hasattr(self.ui, "update_stats"):
            self.ui.update_stats(
                attacks=attacks,
                skips=skips,
                gold=gold,
                elixir=elixir,
                dark=dark,
            )

    def _stop_cleanly(self, reason=""):
        self._pending_ai_plan = None
        if self._stopped_notified:
            return
        self._stopped_notified = True
        self.ui.bot_running = False
        if reason:
            self.ui.log(f"[*] {reason}")
        if hasattr(self.ui, "set_engine_state"):
            self.ui.set_engine_state("IDLE")
        if hasattr(self.ui, "on_bot_stopped"):
            self.ui.on_bot_stopped(reason)

    def _check_max_attacks(self, max_attacks):
        if max_attacks > 0 and self.attacks_completed >= max_attacks:
            self._stop_cleanly(
                f"Target {self.attacks_completed}/{max_attacks} serangan tercapai. Bot berhenti."
            )
            return True
        return False

    def _sleep(self, seconds, step=0.05):
        """Interruptible sleep; berhenti instan ketika ui.bot_running == False."""
        if seconds <= 0:
            return bool(self.ui.bot_running)
        end = time.monotonic() + seconds
        while True:
            if not self.ui.bot_running:
                return False
            remaining = end - time.monotonic()
            if remaining <= 0:
                return True
            time.sleep(min(step, remaining))

    def _find_any(self, screen, templates, threshold=0.65):
        if hasattr(self.ui.eye, "find_any"):
            return self.ui.eye.find_any(screen, templates, threshold)
        for tpl in templates:
            f, p = self.ui.eye.find_template(screen, tpl, threshold)
            if f:
                return True, p, tpl
        return False, (0, 0), None

    def _read_all_loot(self, screen):
        if hasattr(self.ui.eye, "read_all_loot"):
            res = self.ui.eye.read_all_loot(screen) or {}
            return {
                "gold": int(res.get("gold", 0) or 0),
                "elixir": int(res.get("elixir", 0) or 0),
                "dark": int(res.get("dark", 0) or 0),
            }
        return {
            "gold": int(self.ui.eye.read_loot(screen, "templates/gold_icon.png") or 0),
            "elixir": int(self.ui.eye.read_loot(screen, "templates/elixir_icon.png") or 0),
            "dark": int(self.ui.eye.read_loot(screen, "templates/dark_icon.png") or 0),
        }

    def _handle_event_chest(self, pos):
        """Buka peti hadiah event (EVENT_CHEST) dengan 4x tap lalu deteksi ulang layar."""
        self.detect_misses = 0
        self.returning_since = time.time()
        has_pos = bool(pos and (pos[0] > 0 or pos[1] > 0))
        self._set_state("EVENT_CHEST")
        self.ui.log("[+] Terdeteksi EVENT_CHEST! Tap peti 4x untuk membuka...")
        for tap_idx in range(4):
            if not self.ui.bot_running:
                return
            if has_pos:
                self.ui.adb.click(pos[0], pos[1])
            else:
                self.ui.adb.click_canonical(640, 360)
            if tap_idx < 3 and not self._sleep(0.55):
                return
        self._sleep(0.55)
        self._set_state("DETECT_SCREEN")

    def _handle_event_continue(self, pos):
        """Klik tombol Continue pada layar hadiah event (EVENT_CONTINUE)."""
        self.detect_misses = 0
        self.returning_since = time.time()
        has_pos = bool(pos and (pos[0] > 0 or pos[1] > 0))
        self._set_state("EVENT_CONTINUE")
        self.ui.log("[+] Terdeteksi EVENT_CONTINUE! Klik Continue...")
        if has_pos:
            self.ui.adb.click(pos[0], pos[1])
        self._zoomed_out_search = False
        self._sleep(1.0)
        self._set_state("DETECT_SCREEN")

    def _handle_star_bonus(self, pos):
        """Klik tombol Claim pada popup Star Bonus (STAR_BONUS)."""
        self.detect_misses = 0
        self.returning_since = time.time()
        has_pos = bool(pos and (pos[0] > 0 or pos[1] > 0))
        self._set_state("STAR_BONUS")
        self.ui.log("[+] Terdeteksi STAR_BONUS! Klik Claim...")
        if has_pos:
            self.ui.adb.click(pos[0], pos[1])
        self._zoomed_out_search = False
        self._sleep(0.8)
        self._set_state("DETECT_SCREEN")

    def _handle_pick_reward(self, target=None, banner_pos=None, screen_shape=None):
        """Tangani popup 3-kartu Pick a Reward secara cepat sesuai mode Focus / Random."""
        self.detect_misses = 0
        self.returning_since = time.time()
        self._set_state("PICK_REWARD")
        reward_mode = (target or {}).get("reward_mode", "Focus")
        if hasattr(self.ui.logic, "handle_pick_reward"):
            try:
                self.ui.logic.handle_pick_reward(
                    reward_mode, self.ui, banner_pos=banner_pos, screen_shape=screen_shape
                )
            except TypeError:
                self.ui.logic.handle_pick_reward(reward_mode, self.ui)
        else:
            self.ui.log(f"[+] Terdeteksi PICK_REWARD! Klik default kartu ({reward_mode})...")
            self.ui.adb.click_canonical(390, 378)
        self._sleep(0.28)
        self._set_state("DETECT_SCREEN")

    def _handle_connection_lost(self, pos, target=None):
        """Tangani popup 'Connection lost / Another device' dengan delay reload yang bisa diatur."""
        self.detect_misses = 0
        self._pending_ai_plan = None
        self.returning_since = time.time()
        self._set_state("CONNECTION_LOST")
        raw_delay = (target or {}).get("reload_delay", "Auto")
        delay_sec = parse_reload_delay(raw_delay)

        if delay_sec is None:
            self.ui.log("[!] Connection lost terdeteksi. Reload = Off, menunggu...")
            self._sleep(3.0)
            self._set_state("DETECT_SCREEN")
            return

        if delay_sec > 0:
            self.ui.log(
                f"[!] Connection lost (Another device)! Menunggu {raw_delay} sebelum klik RELOAD..."
            )
            remaining = delay_sec
            while remaining > 0 and self.ui.bot_running:
                chunk = min(60.0, remaining)
                if not self._sleep(chunk):
                    return
                remaining -= chunk
                if remaining >= 30.0 and self.ui.bot_running:
                    mins_left = max(1, int(round(remaining / 60.0)))
                    self.ui.log(f"[*] Menunggu reload... sisa ~{mins_left} menit.")
            if not self.ui.bot_running:
                return
            fresh = self.ui.adb.capture_screen()
            if fresh is not None and hasattr(self.ui.eye, "detect_screen"):
                st_now, pos_now = self.ui.eye.detect_screen(fresh)
                if st_now == "CONNECTION_LOST" and pos_now and (pos_now[0] > 0 or pos_now[1] > 0):
                    pos = pos_now
                elif st_now not in ("CONNECTION_LOST", "UNKNOWN"):
                    self.ui.log(f"[*] Layar sudah berpindah ke {st_now}, batal klik RELOAD.")
                    self._set_state("DETECT_SCREEN")
                    return
        else:
            self.ui.log("[!] Connection lost terdeteksi! Auto Reload klik RELOAD...")
            if not self._sleep(1.0):
                return

        if not self.ui.bot_running:
            return
        has_pos = bool(pos and (pos[0] > 0 or pos[1] > 0))
        if has_pos:
            self.ui.adb.click(pos[0], pos[1])
        else:
            self.ui.adb.click_canonical(380, 460)
        self._zoomed_out_search = False
        self.ui.log("[+] Klik RELOAD! Menunggu Clash of Clans memuat ulang...")
        self._sleep(5.0)
        self._set_state("DETECT_SCREEN")

    def _try_handle_event_overlay(self, screen, target=None):
        """Deteksi & tangani popup event / connection lost dari state mana pun. Return True jika tertangani."""
        if not hasattr(self.ui.eye, "detect_screen"):
            return False
        detected, pos = self.ui.eye.detect_screen(screen)
        if detected == "CONNECTION_LOST":
            self._handle_connection_lost(pos, target)
            return True
        if detected == "EVENT_CHEST":
            self._handle_event_chest(pos)
            return True
        if detected == "EVENT_CONTINUE":
            self._handle_event_continue(pos)
            return True
        if detected == "STAR_BONUS":
            self._handle_star_bonus(pos)
            return True
        if detected == "PICK_REWARD":
            self._handle_pick_reward(target, banner_pos=pos, screen_shape=getattr(screen, "shape", None))
            return True
        return False

    @staticmethod
    def _summarize_active_slots(slots, slot_limit=None):
        items = list(slots or [])
        if slot_limit is not None and slot_limit > 0:
            items = items[:int(slot_limit)]
        active_count = 0
        total_units = 0
        for s in items:
            if not isinstance(s, dict):
                continue
            utype = str(s.get("type", "") or "").strip().lower()
            if not utype or utype == "empty":
                continue
            try:
                qty = int(str(s.get("qty", 0) or 0).strip())
            except ValueError:
                qty = 0
            if qty > 0:
                active_count += 1
                total_units += qty
        return active_count, total_units

    def _prepare_ai_plan(self, screen, target):
        """Analisis base musuh dengan AI Strategist secara aman; return plan dict atau None untuk fallback Manual."""
        try:
            from ai_strategist import plan_attack
        except Exception as e:
            self.ui.log(f"[!] Modul AI Strategist tidak tersedia ({e}).")
            self.ui.log("[AI] Fallback ke Mode Manual Pattern...")
            return None

        slot_coords = getattr(self.ui.logic, "slot_coords", None)
        slot_limit = len(slot_coords) if slot_coords else None
        raw_slots = target.get("slots", []) or []
        active_count, total_units = self._summarize_active_slots(raw_slots, slot_limit=slot_limit)
        self.ui.log(f"[AI] Pasukan aktif: {active_count} slot ({total_units} unit)")
        if active_count == 1 and total_units == 1 and slot_coords and len(slot_coords) >= 3:
            self.ui.log(
                f"[!] PERINGATAN: Slot Pasukan hanya 1 slot (qty=1), padahal {len(slot_coords)} slot sudah terkalibrasi! "
                "Pilih Profil (misal: Haste / baru) atau tambahkan slot pasukan di tab Auto Farm agar AI tidak hanya deploy 1 troop."
            )

        self.ui.log("[AI] Menganalisis base musuh & menyusun Battle Timeline...")
        try:
            try:
                plan = plan_attack(
                    screen,
                    target.get("slots", []),
                    target,
                    slot_limit=slot_limit,
                    slot_coords=slot_coords,
                )
            except TypeError as te:
                if "slot_coords" not in str(te):
                    raise
                plan = plan_attack(
                    screen,
                    target.get("slots", []),
                    target,
                    slot_limit=slot_limit,
                )
        except Exception as e:
            self.ui.log(f"[!] AI Strategist gagal ({e}).")
            self.ui.log("[AI] Fallback ke Mode Manual Pattern...")
            return None

        if (
            isinstance(plan, dict)
            and plan.get("timeline")
            and plan.get("source") != "manual_fallback"
        ):
            source = plan.get("source", "ai")
            ms = float(plan.get("latency_ms", 0.0) or 0.0)
            analysis = str(plan.get("analysis") or "").strip()
            err = str(plan.get("error") or "").strip()
            if err and source == "local_funnel":
                self.ui.log(f"[!] Vision LLM fallback ke Local Funnel ({err})")
            archetype = str(plan.get("archetype") or "").strip()
            scanned_army = plan.get("scanned_army") or []
            scan_summary = ""
            if scanned_army:
                try:
                    from army_scanner import format_scanned_army_summary

                    scan_summary = str(format_scanned_army_summary(scanned_army) or "").strip()
                except Exception:
                    parts = []
                    if isinstance(scanned_army, list):
                        for item in scanned_army:
                            if not isinstance(item, dict):
                                continue
                            s_num = item.get("slot")
                            unit = str(item.get("unit") or "").strip()
                            if s_num and unit:
                                qty = item.get("qty")
                                parts.append(
                                    f"S{s_num}:{unit}(x{qty})" if qty else f"S{s_num}:{unit}"
                                )
                    scan_summary = ", ".join(parts)
            if archetype or scan_summary:
                self.ui.log(
                    f"[AI] Taktik: {archetype or '-'} | Scan: {scan_summary or '-'}"
                )
            self.ui.log(f"[AI] Strategi siap ({source}, {ms:.0f}ms): {analysis}")
            return plan

        err = str(plan.get("error") or "").strip() if isinstance(plan, dict) else ""
        if err:
            self.ui.log(f"[!] AI Strategist tidak menghasilkan timeline ({err}).")
        self.ui.log("[AI] Fallback ke Mode Manual Pattern...")
        return None

    # ---------- LOOP UTAMA ----------

    def run(self):
        self._set_state("DETECT_SCREEN")
        while self.ui.bot_running:
            try:
                self._tick()
            except Exception as e:
                self.ui.log(f"[!] Engine error: {e}")
                self._sleep(1.0)
        if not self._stopped_notified and hasattr(self.ui, "set_engine_state"):
            self.ui.set_engine_state("IDLE")

    def _tick(self):
        if not self.ui.bot_running:
            return

        target = self.ui.get_current_settings() or {}
        min_gold = int(target.get("min_gold", 0) or 0)
        min_elixir = int(target.get("min_elixir", 0) or 0)
        min_dark = int(target.get("min_dark", 0) or 0)
        loot_mode = target.get("loot_mode", "AND")
        max_attacks = int(target.get("max_attacks", 0) or 0)

        # State ATTACKING langsung deploy tanpa perlu screenshot tambahan
        if self.STATE == "ATTACKING":
            plan = self._pending_ai_plan
            self._pending_ai_plan = None
            if plan and hasattr(self.ui.logic, "deploy_ai_timeline"):
                self.ui.log("[*] Menjalankan Serangan Auto AI Timeline...")
                self.ui.logic.deploy_ai_timeline(plan, target, self.ui.eye, self.ui)
            else:
                self.ui.log("[*] Menjalankan Serangan Pola Dinamis...")
                self.ui.logic.deploy_dynamic(target, self.ui.eye, self.ui)
            if not self.ui.bot_running:
                return
            self.attacks_completed += 1
            self._zoomed_out_search = False
            self._set_state("RETURNING")
            self.returning_since = time.time()
            return

        # State HOME: cek batas max_attacks sebelum mulai serangan baru
        if self.STATE == "HOME" and self._check_max_attacks(max_attacks):
            return

        screen = self.ui.adb.capture_screen()
        if screen is None:
            self.ui.log("[!] Screenshot gagal, coba reconnect ADB...")
            self.ui.adb.reconnect()
            self._sleep(1.0)
            return

        if not self._status_logged:
            w, h = self.ui.adb.get_screen_size()
            self.ui.log(f"[ADB] Device: {self.ui.adb.device_id} | Resolusi layar: {w}x{h}")
            self._status_logged = True

        # ---------- STATE MACHINE ----------

        if self.STATE == "DETECT_SCREEN":
            self._handle_detect_screen(screen, max_attacks, target=target)

        elif self.STATE == "HOME":
            self._pending_ai_plan = None
            if self._try_handle_event_overlay(screen, target):
                return
            f, p, _ = self._find_any(screen, HOME_TEMPLATES, 0.65)
            if f:
                self.ui.log("[+] Tombol Battle/Attack Ketemu! Klik...")
                self._zoomed_out_search = False
                self.ui.adb.click(p[0], p[1])
                self._set_state("MENU_ATTACK")
                self._sleep(0.5)
            elif time.time() - self._state_since > 8.0:
                self.ui.log("[!] Tombol Battle tidak muncul di HOME, deteksi ulang layar...")
                self._set_state("DETECT_SCREEN")
            else:
                self._sleep(0.4)

        elif self.STATE == "MENU_ATTACK":
            f, p = self.ui.eye.find_template(screen, "templates/find_match.png", 0.65)
            if f:
                self.ui.log("[+] Mencari Lawan (Find a Match)...")
                self.ui.adb.click(p[0], p[1])
                self._set_state("CONFIRM_ATTACK")
                self.confirm_since = time.time()
                self._sleep(0.6)
            elif self._try_handle_event_overlay(screen, target):
                return
            elif time.time() - self._state_since > 8.0:
                self.ui.log("[!] Timeout di MENU_ATTACK (>8s), deteksi ulang layar...")
                self._set_state("DETECT_SCREEN")
            else:
                self._sleep(0.4)

        elif self.STATE == "CONFIRM_ATTACK":
            f, p = self.ui.eye.find_template(screen, "templates/confirm_attack.png", 0.65)
            if f:
                self.ui.log("[+] Konfirmasi Attack! Klik...")
                self._zoomed_out_search = False
                self.ui.adb.click(p[0], p[1])
                self._set_state("SEARCHING")
                self.search_misses = 0
                self._sleep(1.5)
            elif self.ui.eye.find_template(screen, "templates/next_button.png", 0.65)[0]:
                self.ui.log("[+] Langsung masuk layar Scouting...")
                self._zoomed_out_search = False
                self._set_state("SEARCHING")
                self.search_misses = 0
            elif self._try_handle_event_overlay(screen, target):
                return
            elif time.time() - self.confirm_since > 6.0:
                self.ui.log("[!] Timeout di CONFIRM_ATTACK (>6s), deteksi ulang layar...")
                self._set_state("DETECT_SCREEN")
            else:
                self._sleep(0.4)

        elif self.STATE == "SEARCHING":
            # WAJIB: pastikan base sudah termuat (tombol Next terlihat) sebelum baca loot!
            f_next, p_next = self.ui.eye.find_template(screen, "templates/next_button.png", 0.62)
            if not f_next:
                if self._try_handle_event_overlay(screen, target):
                    return
                self.search_misses += 1
                if self.search_misses >= 8:
                    self.ui.log("[!] Tombol Next tidak terlihat (8x), self-healing layar...")
                    self.search_misses = 0
                    self._handle_detect_screen(screen, max_attacks, target=target)
                else:
                    self._sleep(0.5)
                return

            self.search_misses = 0

            # Auto Zoom Out sekali pada base pertama di sesi pencarian ini (sebelum baca loot / deploy)
            if not self._zoomed_out_search and target.get("auto_zoom_out", True):
                self._zoomed_out_search = True
                if hasattr(self.ui.adb, "zoom_out"):
                    self.ui.log("[*] Auto Zoom Out dari tengah layar...")
                    self.ui.adb.zoom_out()
                    if not self._sleep(0.35):
                        return
                    zoomed_screen = self.ui.adb.capture_screen()
                    if zoomed_screen is not None:
                        screen = zoomed_screen

            loot = self._read_all_loot(screen)
            g, e, d = loot["gold"], loot["elixir"], loot["dark"]

            # Jika semua 0 atau Gold 0 saat min_gold > 0, tunggu 0.4s lalu baca ulang SEMUA 3
            if (g == 0 and e == 0 and d == 0) or (g == 0 and min_gold > 0):
                if not self._sleep(0.4):
                    return
                retry_screen = self.ui.adb.capture_screen()
                if retry_screen is not None:
                    screen = retry_screen
                    loot = self._read_all_loot(screen)
                    g, e, d = loot["gold"], loot["elixir"], loot["dark"]

            self.ui.log(f"Real-time Loot: G:{g:,} | E:{e:,} | D:{d:,} (Mode: {loot_mode})")

            if evaluate_loot(g, e, d, min_gold, min_elixir, min_dark, loot_mode):
                self.ui.log("[+] Loot Cocok! Memulai Deploy Commander...")
                self._update_stats(attacks=1, gold=g, elixir=e, dark=d)
                attack_mode = str(target.get("attack_mode", "manual") or "manual").strip().lower()
                if attack_mode == "auto_ai":
                    self._pending_ai_plan = self._prepare_ai_plan(screen, target)
                    if not self.ui.bot_running:
                        self._pending_ai_plan = None
                        return
                else:
                    self._pending_ai_plan = None
                self._set_state("ATTACKING")
            else:
                self.ui.adb.click(p_next[0], p_next[1])
                self._update_stats(skips=1)
                self._sleep(1.2)

        elif self.STATE == "RETURNING":
            # 0. Tangani popup event pasca-serangan & 3-bintang (EVENT_CHEST / EVENT_CONTINUE / STAR_BONUS / PICK_REWARD)
            if self._try_handle_event_overlay(screen, target):
                return

            # 1. Cek tombol Return Home (transisi ke DETECT_SCREEN agar popup pasca-Return-Home
            #    seperti 3-bintang Pick a Reward / Event Chest / Star Bonus langsung tertangkap!)
            f_ret, p_ret = self.ui.eye.find_template(screen, "templates/return_home.png", 0.62)
            if f_ret:
                self.ui.log("[+] Tombol Return Home ketemu! Kembali ke lobby...")
                self._zoomed_out_search = False
                self.ui.adb.click(p_ret[0], p_ret[1])
                self._set_state("DETECT_SCREEN")
                self._sleep(2.2)
                return

            # 2. Cek apakah sudah kembali di HOME (cegah blind fallback clicking!)
            f_home, _, _ = self._find_any(screen, HOME_TEMPLATES, 0.65)
            if f_home:
                self.ui.log("[+] Sudah berada di layar HOME!")
                self._zoomed_out_search = False
                self._pending_ai_plan = None
                self._set_state("HOME")
                self._check_max_attacks(max_attacks)
                return

            # 3. Cek apakah masih tersangkut di modal Surrender?
            f_ok, p_ok = self.ui.eye.find_template(screen, "templates/surrender_okay.png", 0.65)
            if f_ok:
                self.ui.log("[!] Modal Surrender masih terbuka, klik Okay...")
                self.ui.adb.click(p_ok[0], p_ok[1])
                self.returning_since = time.time()
                self._sleep(0.8)
                return

            # 4. Cek apakah battle masih berjalan (IN_BATTLE: tombol Surrender atau End Battle terlihat)
            f_bat, p_bat, _ = self._find_any(
                screen,
                ("templates/surrender_button.png", "templates/end_battle_button.png"),
                0.65,
            )
            if f_bat:
                sur_setting = str(target.get("surrender", "60s") or "").strip().lower()
                if sur_setting in ("", "off"):
                    # Mode tanpa surrender: tunggu battle selesai alami tanpa trigger timeout fallback
                    self.returning_since = time.time()
                    self._sleep(1.0)
                    return
                if time.time() - self.returning_since > 4.0:
                    self.ui.log("[!] Battle masih aktif di RETURNING, klik End Battle/Surrender lagi...")
                    self.ui.adb.click(p_bat[0], p_bat[1])
                    self.returning_since = time.time()
                    self._sleep(0.8)
                    return
                self._sleep(0.8)
                return

            # 5. Fallback klik OK hanya jika > 25 detik benar-benar UNKNOWN
            if time.time() - self.returning_since > 25.0:
                if hasattr(self.ui.eye, "detect_screen"):
                    st_chk, _ = self.ui.eye.detect_screen(screen)
                    if st_chk != "UNKNOWN":
                        self._handle_detect_screen(screen, max_attacks, target=target)
                        return
                cfg = self.ui.logic.coords
                ok_x = cfg.get("fallback_ok_x", 640) + random.randint(-3, 3)
                ok_y = cfg.get("fallback_ok_y", 630) + random.randint(-3, 3)
                self.ui.log("[*] Layar akhir tidak terdeteksi (>25s), klik OK manual...")
                self.ui.adb.click_canonical(ok_x, ok_y)
                self.returning_since = time.time() - 20.0  # retry lagi ~5 detik
                self._sleep(1.5)
            else:
                self._sleep(1.0)

    def _handle_detect_screen(self, screen, max_attacks, target=None):
        """Deteksi layar saat ini untuk startup dari layar mana pun & self-healing."""
        if hasattr(self.ui.eye, "detect_screen"):
            detected, pos = self.ui.eye.detect_screen(screen)
        else:
            detected, pos = self._fallback_detect_screen(screen)

        has_pos = bool(pos and (pos[0] > 0 or pos[1] > 0))

        if detected == "CONNECTION_LOST":
            self._handle_connection_lost(pos, target)

        elif detected == "EVENT_CHEST":
            self._handle_event_chest(pos)

        elif detected == "EVENT_CONTINUE":
            self._handle_event_continue(pos)

        elif detected == "STAR_BONUS":
            self._handle_star_bonus(pos)

        elif detected == "PICK_REWARD":
            self._handle_pick_reward(target, banner_pos=pos, screen_shape=getattr(screen, "shape", None))

        elif detected == "HOME":
            self.detect_misses = 0
            self._zoomed_out_search = False
            self._pending_ai_plan = None
            self._set_state("HOME")
            if self._check_max_attacks(max_attacks):
                return
            if has_pos:
                self.ui.log("[+] Terdeteksi HOME! Klik Battle...")
                self.ui.adb.click(pos[0], pos[1])
                self._set_state("MENU_ATTACK")
                self._sleep(0.5)

        elif detected == "MENU_ATTACK":
            self.detect_misses = 0
            if has_pos:
                self.ui.log("[+] Terdeteksi MENU_ATTACK! Klik Find a Match...")
                self.ui.adb.click(pos[0], pos[1])
                self._set_state("CONFIRM_ATTACK")
                self.confirm_since = time.time()
                self._sleep(0.6)
            else:
                self._set_state("MENU_ATTACK")

        elif detected == "CONFIRM_ATTACK":
            self.detect_misses = 0
            if has_pos:
                self.ui.log("[+] Terdeteksi CONFIRM_ATTACK! Klik Attack!...")
                self._zoomed_out_search = False
                self.ui.adb.click(pos[0], pos[1])
                self._set_state("SEARCHING")
                self.search_misses = 0
                self._sleep(1.5)
            else:
                self._set_state("CONFIRM_ATTACK")
                self.confirm_since = time.time()

        elif detected == "SCOUTING":
            self.detect_misses = 0
            self.ui.log("[+] Terdeteksi SCOUTING! Evaluasi loot...")
            self._set_state("SEARCHING")
            self.search_misses = 0

        elif detected == "IN_BATTLE":
            self.detect_misses = 0
            self.ui.log("[+] Terdeteksi IN_BATTLE! Menunggu battle selesai...")
            self._set_state("RETURNING")
            self.returning_since = time.time()

        elif detected == "SURRENDER_MODAL":
            self.detect_misses = 0
            self.ui.log("[+] Terdeteksi SURRENDER_MODAL! Klik Okay...")
            if has_pos:
                self.ui.adb.click(pos[0], pos[1])
            self._set_state("RETURNING")
            self.returning_since = time.time()
            self._sleep(0.8)

        elif detected == "BATTLE_END":
            self.detect_misses = 0
            self._zoomed_out_search = False
            self.ui.log("[+] Terdeteksi BATTLE_END! Klik Return Home...")
            if has_pos:
                self.ui.adb.click(pos[0], pos[1])
                self._set_state("DETECT_SCREEN")
                self._sleep(2.2)
            else:
                self._set_state("RETURNING")
                self.returning_since = time.time()

        else:
            self.detect_misses += 1
            if self.detect_misses == 1 or self.detect_misses % 5 == 0:
                self.ui.log("[*] Menunggu layar dikenali (loading / awan)...")
            self._sleep(0.8)

    def _fallback_detect_screen(self, screen):
        """Fallback sederhana jika objek eye tidak memiliki detect_screen()."""
        checks = [
            ("SURRENDER_MODAL", "templates/surrender_okay.png", 0.65),
            ("BATTLE_END", "templates/return_home.png", 0.65),
            ("CONFIRM_ATTACK", "templates/confirm_attack.png", 0.65),
            ("MENU_ATTACK", "templates/find_match.png", 0.65),
            ("SCOUTING", "templates/next_button.png", 0.62),
            ("IN_BATTLE", "templates/surrender_button.png", 0.65),
            ("HOME", "templates/battle_button.png", 0.65),
            ("HOME", "templates/attack_button.png", 0.65),
        ]
        for state, tpl, thresh in checks:
            f, p = self.ui.eye.find_template(screen, tpl, thresh)
            if f:
                return state, p
        return "UNKNOWN", (0, 0)
