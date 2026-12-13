"""Bilingual (ID / EN) localization module for COC Auto Farm GUI."""

SUPPORTED_LANGUAGES = ("ID", "EN")
DEFAULT_LANG = "ID"


def normalize_lang(lang) -> str:
    """Normalize language code to 'ID' or 'EN'."""
    if str(lang or "").strip().upper() == "EN":
        return "EN"
    return "ID"


STATE_LABELS = {
    "ID": {
        "IDLE": "DIAM",
        "DETECT_SCREEN": "DETEKSI",
        "HOME": "BERANDA",
        "MENU_ATTACK": "MENU SERANG",
        "CONFIRM_ATTACK": "KONFIRMASI",
        "SEARCHING": "MENCARI",
        "ATTACKING": "MENYERANG",
        "RETURNING": "KEMBALI",
        "SURRENDER_MODAL": "MENYERAH",
        "BATTLE_END": "SELESAI",
        "EVENT_CHEST": "PETI EVENT",
        "EVENT_CONTINUE": "LANJUTKAN",
        "PICK_REWARD": "PILIH HADIAH",
        "STAR_BONUS": "BONUS BINTANG",
        "CONNECTION_LOST": "TERPUTUS",
    },
    "EN": {
        "IDLE": "IDLE",
        "DETECT_SCREEN": "DETECTING",
        "HOME": "HOME",
        "MENU_ATTACK": "ATTACK MENU",
        "CONFIRM_ATTACK": "CONFIRM",
        "SEARCHING": "SEARCHING",
        "ATTACKING": "ATTACKING",
        "RETURNING": "RETURNING",
        "SURRENDER_MODAL": "SURRENDER",
        "BATTLE_END": "BATTLE END",
        "EVENT_CHEST": "EVENT CHEST",
        "EVENT_CONTINUE": "CONTINUE",
        "PICK_REWARD": "PICK REWARD",
        "STAR_BONUS": "STAR BONUS",
        "CONNECTION_LOST": "CONN LOST",
    },
}


STRINGS = {
    "ID": {
        # Header & status
        "status_connected": "Terhubung",
        "status_offline": "Terputus",
        "btn_test_ocr": "Uji OCR",
        "btn_testing_ocr": "Menguji...",
        "btn_calibrate": "Kalibrasi",
        "tip_refresh_adb": "Muat ulang daftar device ADB (F5)",
        "tip_lang_switch": "Ganti bahasa antarmuka (ID / EN)",

        # Navigation & config save
        "tab_farming": "Auto Farm",
        "tab_recorder": "Rekam Pola",
        "shortcut_hint": "F3: Rekam  |  Ctrl+S: Simpan",
        "btn_save_cfg": "Simpan Pengaturan",
        "btn_save_cfg_dirty": "Simpan Pengaturan ●",
        "tip_save_cfg": "Simpan Target Jarahan & Aturan Perang ke config.ini (Ctrl+S)",

        # Target Loot & Battle Rules
        "card_target_loot": "Target Jarahan",
        "lbl_mode": "Mode",
        "lbl_gold": "Gold",
        "lbl_elixir": "Elixir",
        "lbl_dark": "Dark",
        "card_battle_rules": "Aturan Perang",
        "lbl_surrender": "Menyerah",
        "lbl_ability": "Skill Hero",
        "lbl_max_atk": "Maks Serang (0=∞)",
        "lbl_event_reward": "Hadiah Event",
        "reward_mode_focus": "Fokus",
        "reward_mode_random": "Acak",
        "lbl_auto_zoom_out": "Auto Zoom Out",
        "lbl_reload": "Reload",
        "tip_reload": "Jeda klik RELOAD saat muncul Connection lost / Another device (Auto = langsung, 1m-10m = tunggu dulu, Off = nonaktif)",
        "tip_event_reward": "Mode pilih pop-up Pick a Reward saat serang (Fokus = titik 1 / kalibrasi, Acak = kartu 1-3)",
        "tip_auto_zoom_out": "Otomatis pinch zoom-out dari tengah layar saat scouting base musuh",

        # Army Slots
        "card_army_slots": "Slot Pasukan",
        "lbl_profile": "Profil",
        "profile_placeholder": "Pilih Profil...",
        "btn_save_profile": "Simpan",
        "btn_add_slot": "+ Slot",
        "tip_del_profile": "Hapus profil terpilih",
        "col_slot": "SLOT",
        "col_unit": "UNIT",
        "col_qty": "JML",
        "col_pattern": "POLA",
        "col_delay": "JEDA",
        "delay_auto": "Otomatis",
        "tip_grip": "Tahan & geser atas/bawah untuk pindah urutan slot",
        "tip_move_up": "Geser slot ke atas",
        "tip_move_down": "Geser slot ke bawah",
        "tip_del_slot": "Hapus slot ini",
        "tip_slot_delay": "Klik untuk atur jeda antar tap unit",
        "empty_slots_title": "Belum ada slot unit dikonfigurasi.",
        "empty_slots_sub": "Tambahkan slot atau muat profil tersimpan untuk mulai farming.",
        "btn_add_first_slot": "+ Tambah Slot Pertama",

        # Telemetry & Console
        "stat_atk": "Serang {n}",
        "stat_skip": "Lewat {n}",
        "btn_clear": "Bersihkan",
        "tip_reset_stats": "Reset statistik & timer sesi",

        # Footer
        "btn_start_bot": "▸  Mulai Bot",
        "btn_bot_running": "●  Bot Berjalan...",
        "btn_stop_bot": "■  Berhenti",

        # Pattern Recorder tab
        "card_recorder": "Perekam Pola Serangan",
        "btn_record_points": "●  Rekam Titik (F3)",
        "lbl_pts_count": "{n} titik",
        "btn_reset": "Reset",
        "btn_save_pattern": "Simpan Pola",
        "preview_empty": (
            "  Belum ada titik terekam untuk {cat}.\n"
            "  Tekan 'Rekam Titik (F3)', lalu klik kiri lokasi deploy pada screenshot emulator.\n"
            "  Klik kanan di canvas untuk Undo titik terakhir."
        ),
        "card_saved_patterns": "Pola Tersimpan",
        "lbl_files_count": "{n} file",
        "btn_delete_pattern": "Hapus Pola",
        "saved_preview_hint": "Pilih pola tersimpan untuk melihat ringkasan koordinat.",
        "saved_preview_missing": "File pola '{sel}' tidak ditemukan.",
        "saved_preview_summary": "{sel}: {n} titik  |  {sample}{more}",
        "saved_preview_more": "  +{n} lagi",
        "saved_preview_empty": "{sel}: 0 titik tersimpan.",
        "saved_preview_error": "{sel}: gagal membaca JSON.",

        # Modals & prompts
        "btn_save": "Simpan",
        "btn_cancel": "Batal",
        "dlg_limit_title": "Batas Slot",
        "dlg_limit_msg": "Maksimal {max_slots} slot!",
        "dlg_calib_limit_msg": "Batas slot aktif mengikuti kalibrasi: {limit} slot. Tambah titik di Kalibrasi jika butuh lebih banyak.",
        "dlg_delay_title": "Jeda per Klik",
        "dlg_delay_prompt": (
            "Interval per klik dalam detik (saat ini: {current}).\n"
            "Contoh: 0.15 atau 1.0 (kosongkan untuk Otomatis):"
        ),
        "dlg_error_title": "Kesalahan",
        "dlg_delay_invalid": "Masukkan angka desimal non-negatif yang valid! (Contoh: 0.15)",
        "dlg_save_profile_title": "Simpan Profil Slot",
        "dlg_save_profile_prompt": "Nama Profil (Contoh: Farm_Siang):",
        "dlg_invalid_name_title": "Nama Tidak Valid",
        "dlg_invalid_profile_msg": "Nama profil kosong atau mengandung karakter tidak valid.",
        "dlg_invalid_pattern_msg": "Nama pola kosong atau mengandung karakter tidak valid.",
        "dlg_info_title": "Info",
        "dlg_pick_profile_del": "Pilih profil yang ingin dihapus terlebih dahulu.",
        "dlg_del_profile_title": "Hapus Profil",
        "dlg_del_profile_confirm": "Yakin ingin menghapus profil '{name}'?",
        "dlg_profile_broken_title": "Profil Rusak",
        "dlg_profile_broken_msg": "Gagal membaca profil '{name}':\n{err}",
        "dlg_no_device_title": "Device Tidak Ditemukan",
        "dlg_no_device_msg": "Tidak ada emulator/device terdeteksi.\nNyalakan emulator lalu klik ⟳.",
        "dlg_empty_record_title": "Kosong",
        "dlg_empty_record_msg": "Belum ada titik yang direkam!",
        "dlg_save_pattern_title": "Simpan Pola: {cat}",
        "dlg_save_pattern_prompt": "Nama Pola {cat} ({n} titik):",
        "dlg_overwrite_pattern_title": "Timpa Pola",
        "dlg_overwrite_pattern_confirm": "Pola '{name}' sudah ada. Timpa?",
        "dlg_del_pattern_title": "Hapus Pola",
        "dlg_del_pattern_confirm": "Yakin ingin menghapus pola '{name}' ({cat})?",

        # Visual Picker
        "picker_title": "Bidik Koordinat: {cat}",
        "picker_hint": "Klik kiri: tambah titik • Klik kanan: Undo • angka = urutan",
        "picker_btn_undo": "Undo (Klik Kanan)",
        "picker_btn_done": "Selesai Bidik",

        # Calibration modal
        "calib_win_title": "Kalibrasi Slot & Tombol (Maks {max_slots} Slot)",
        "calib_header": "Kalibrasi Koordinat",
        "calib_hint": "Klik kiri: tandai • Klik kanan: Undo • OK kapan saja (parsial)",
        "calib_mode_slots": "Slot (Maks 30)",
        "calib_mode_surrender": "Menyerah",
        "calib_mode_confirm": "Okay",
        "calib_mode_fallback": "Beranda",
        "calib_mode_reward": "Hadiah (1-3)",
        "calib_prompt_slots": "Slot terkalibrasi: {n}/{max_slots}  |  Klik posisi Slot S{next_n} di bar bawah, atau langsung klik OK.",
        "calib_prompt_slots_full": "Maksimal {max_slots}/{max_slots} slot tercapai. Klik OK untuk menerapkan kalibrasi.",
        "calib_prompt_surrender": "[Opsional] Klik tombol SURRENDER (merah di kiri bawah saat battle).",
        "calib_prompt_confirm": "[Opsional] Klik tombol OKAY / CONFIRM pada pop-up menyerah.",
        "calib_prompt_fallback": "[Opsional] Klik tombol RETURN HOME pada layar hasil battle.",
        "calib_prompt_reward": "[Opsional] Klik 1 titik (Fokus) atau maks 3 kartu Pick a Reward ({n}/3). Klik kanan: Undo.",
        "calib_prompt_reward_full": "Maksimal 3/3 kartu Hadiah ditandai. Klik OK untuk simpan atau Undo untuk ubah.",
        "calib_btn_reset": "Reset Slot",
        "calib_btn_undo": "Undo",
        "calib_btn_save": "OK / Simpan Kalibrasi",
        "calib_preview_slots": "Slot aktif: {n}/{max_slots} ({sample}{more})  |  Autofarm hanya klik S1..S{n}",
        "calib_preview_none": "Belum ada titik slot (0/{max_slots})  |  Akan memakai mode otomatis linear",
        "calib_preview_reward_suffix": "  |  Hadiah: {n} titik",

        # Console log messages
        "log_adb_connected": "[ADB] Terhubung ke: {dev}",
        "log_adb_none": "[ADB] Tidak ada device ketemu. Nyalakan emulator lalu klik ⟳.",
        "log_adb_active": "[ADB] Device aktif: {dev}",
        "log_adb_unavailable": "[ADB] Device '{choice}' tidak tersedia!",
        "log_hotkey_fail": "[!] Hotkey F3 gagal terdaftar: {err}",
        "log_stats_reset": "[*] Statistik sesi di-reset.",
        "log_bot_stopped_reason": "[|||] Bot berhenti: {reason}",
        "log_bot_stopped": "[|||] ENGINE DIHENTIKAN",
        "log_ocr_no_dev": "[!] Uji OCR gagal: Tidak ada device ADB! Klik ⟳ dulu.",
        "log_ocr_cap_fail": "[!] Uji OCR: Screenshot gagal, cek koneksi ADB!",
        "log_ocr_result": "[OCR] Status: {state} @{pos} | Jarahan: G:{g:,} E:{e:,} D:{d:,} | Vision: {vis:.0f}ms (Cap: {cap:.0f}ms)",
        "log_ocr_err": "[!] Uji OCR error: {err}",
        "log_calib_no_dev": "[!] Kalibrasi gagal: Tidak ada device ADB! Klik ⟳ dulu.",
        "log_calib_capturing": "[*] Mengambil screenshot untuk Kalibrasi...",
        "log_calib_cap_fail": "[!] Screenshot kalibrasi gagal, cek koneksi ADB!",
        "log_calib_saved": "[+] Kalibrasi disimpan: Slot1=({sx},{sy}) Jarak={spc} Sur=({surx},{sury})",
        "log_calib_slots_saved": "[+] Kalibrasi diterapkan: {n} slot terkalibrasi (S1..S{n}). Autofarm hanya klik {n} slot tersebut.",
        "log_calib_cleared": "[+] Kalibrasi slot dikosongkan (mode linear otomatis). Tombol opsional diperbarui.",
        "log_settings_saved": "[+] Target jarahan & pengaturan disimpan ke config.ini!",
        "log_slot_missing_pat": "[!] Slot S{idx}: pola '{pat}' tidak ditemukan!",
        "log_slot_uncalibrated": "[!] Slot S{idx} melebihi batas kalibrasi ({limit} slot) dan akan dilewati saat autofarm.",
        "log_interval_auto": "[*] Jeda dikembalikan ke Otomatis (Default)",
        "log_interval_custom": "[*] Jeda kustom diatur: {val}s",
        "log_profile_saved": "[+] Profil '{name}' berhasil disimpan!",
        "log_profile_deleted": "[-] Profil '{name}' dihapus!",
        "log_profile_del_fail": "[!] Gagal menghapus profil '{name}': {err}",
        "log_profile_missing": "[!] File profil '{name}' tidak ditemukan!",
        "log_profile_load_fail": "[!] Gagal memuat profil '{name}': {err}",
        "log_profile_loaded_missing": "[!] Profil '{name}' dimuat dengan {count} pola tidak ditemukan (ditandai merah).",
        "log_profile_loaded": "[*] Profil '{name}' berhasil dimuat!",
        "log_picker_no_dev": "[!] Tidak ada device ADB! Klik ⟳ dulu.",
        "log_picker_capturing": "[*] Mengambil screenshot untuk {cat}...",
        "log_picker_cap_fail": "[!] Screenshot gagal, cek koneksi ADB!",
        "log_record_reset": "[*] Memori titik {cat} di-reset.",
        "log_pattern_saved": "[+] Pola {cat} disimpan: {name} ({n} titik)",
        "log_pattern_deleted": "[-] Pola {name} dihapus!",
        "log_start_no_dev": "[!] Tidak ada device ADB! Klik ⟳ dulu.",
        "log_engine_crash": "[!] Engine error: {err}",
        "log_lang_changed": "[*] Bahasa diubah ke Bahasa Indonesia (ID).",
    },
    "EN": {
        # Header & status
        "status_connected": "Connected",
        "status_offline": "Offline",
        "btn_test_ocr": "Test OCR",
        "btn_testing_ocr": "Testing...",
        "btn_calibrate": "Calibrate",
        "tip_refresh_adb": "Refresh ADB device list (F5)",
        "tip_lang_switch": "Switch interface language (ID / EN)",

        # Navigation & config save
        "tab_farming": "Farming",
        "tab_recorder": "Pattern Recorder",
        "shortcut_hint": "F3: Record  |  Ctrl+S: Save",
        "btn_save_cfg": "Save Config",
        "btn_save_cfg_dirty": "Save Config ●",
        "tip_save_cfg": "Save Target Loot & Battle Rules to config.ini (Ctrl+S)",

        # Target Loot & Battle Rules
        "card_target_loot": "Target Loot",
        "lbl_mode": "Mode",
        "lbl_gold": "Gold",
        "lbl_elixir": "Elixir",
        "lbl_dark": "Dark",
        "card_battle_rules": "Battle Rules",
        "lbl_surrender": "Surrender",
        "lbl_ability": "Ability",
        "lbl_max_atk": "Max Atk (0=∞)",
        "lbl_event_reward": "Event Reward",
        "reward_mode_focus": "Focus",
        "reward_mode_random": "Random",
        "lbl_auto_zoom_out": "Auto Zoom Out",
        "lbl_reload": "Reload",
        "tip_reload": "Auto-reload delay on Connection lost / Another device popup (Auto = instant, 1m-10m = wait first, Off = disabled)",
        "tip_event_reward": "Mid-battle Pick a Reward popup mode (Focus = card 1 / calibrated, Random = cards 1-3)",
        "tip_auto_zoom_out": "Automatically pinch zoom-out from screen center when scouting enemy base",

        # Army Slots
        "card_army_slots": "Army Slots",
        "lbl_profile": "Profile",
        "profile_placeholder": "Select Profile...",
        "btn_save_profile": "Save",
        "btn_add_slot": "+ Slot",
        "tip_del_profile": "Delete selected profile",
        "col_slot": "SLOT",
        "col_unit": "UNIT",
        "col_qty": "QTY",
        "col_pattern": "PATTERN",
        "col_delay": "DELAY",
        "delay_auto": "Auto",
        "tip_grip": "Hold & drag up/down to reorder slot",
        "tip_move_up": "Move slot up",
        "tip_move_down": "Move slot down",
        "tip_del_slot": "Remove this slot",
        "tip_slot_delay": "Click to set per-tap delay",
        "empty_slots_title": "No unit slots configured yet.",
        "empty_slots_sub": "Add a slot or load a saved profile to start farming.",
        "btn_add_first_slot": "+ Add First Slot",

        # Telemetry & Console
        "stat_atk": "Atk {n}",
        "stat_skip": "Skip {n}",
        "btn_clear": "Clear",
        "tip_reset_stats": "Reset session stats & timer",

        # Footer
        "btn_start_bot": "▸  Start Bot",
        "btn_bot_running": "●  Bot Running...",
        "btn_stop_bot": "■  Stop",

        # Pattern Recorder tab
        "card_recorder": "Attack Pattern Recorder",
        "btn_record_points": "●  Record Points (F3)",
        "lbl_pts_count": "{n} pts",
        "btn_reset": "Reset",
        "btn_save_pattern": "Save Pattern",
        "preview_empty": (
            "  No points recorded for {cat} yet.\n"
            "  Press 'Record Points (F3)', then left-click deploy targets on the emulator screenshot.\n"
            "  Right-click on the canvas to Undo the last point."
        ),
        "card_saved_patterns": "Saved Patterns",
        "lbl_files_count": "{n} files",
        "btn_delete_pattern": "Delete Pattern",
        "saved_preview_hint": "Select a saved pattern to preview its coordinates.",
        "saved_preview_missing": "Pattern file '{sel}' was not found.",
        "saved_preview_summary": "{sel}: {n} pts  |  {sample}{more}",
        "saved_preview_more": "  +{n} more",
        "saved_preview_empty": "{sel}: 0 saved points.",
        "saved_preview_error": "{sel}: failed to read JSON.",

        # Modals & prompts
        "btn_save": "Save",
        "btn_cancel": "Cancel",
        "dlg_limit_title": "Slot Limit",
        "dlg_limit_msg": "Maximum {max_slots} slots allowed!",
        "dlg_calib_limit_msg": "Active slot limit matches calibration: {limit} slots. Add more points in Calibrate if needed.",
        "dlg_delay_title": "Tap Delay",
        "dlg_delay_prompt": (
            "Delay per tap in seconds (current: {current}).\n"
            "Example: 0.15 or 1.0 (leave blank for Auto):"
        ),
        "dlg_error_title": "Error",
        "dlg_delay_invalid": "Enter a valid non-negative decimal number! (Example: 0.15)",
        "dlg_save_profile_title": "Save Slot Profile",
        "dlg_save_profile_prompt": "Profile Name (Example: Farm_Day):",
        "dlg_invalid_name_title": "Invalid Name",
        "dlg_invalid_profile_msg": "Profile name is empty or contains invalid characters.",
        "dlg_invalid_pattern_msg": "Pattern name is empty or contains invalid characters.",
        "dlg_info_title": "Info",
        "dlg_pick_profile_del": "Select a profile to delete first.",
        "dlg_del_profile_title": "Delete Profile",
        "dlg_del_profile_confirm": "Delete profile '{name}'?",
        "dlg_profile_broken_title": "Invalid Profile",
        "dlg_profile_broken_msg": "Failed to read profile '{name}':\n{err}",
        "dlg_no_device_title": "No Device",
        "dlg_no_device_msg": "No emulator/device detected.\nStart your emulator then click ⟳.",
        "dlg_empty_record_title": "Empty",
        "dlg_empty_record_msg": "No points recorded yet!",
        "dlg_save_pattern_title": "Save Pattern: {cat}",
        "dlg_save_pattern_prompt": "Pattern Name for {cat} ({n} points):",
        "dlg_overwrite_pattern_title": "Overwrite Pattern",
        "dlg_overwrite_pattern_confirm": "Pattern '{name}' already exists. Overwrite?",
        "dlg_del_pattern_title": "Delete Pattern",
        "dlg_del_pattern_confirm": "Delete pattern '{name}' ({cat})?",

        # Visual Picker
        "picker_title": "Pick Coordinates: {cat}",
        "picker_hint": "Left-click: add point • Right-click: Undo • number = order",
        "picker_btn_undo": "Undo (Right-Click)",
        "picker_btn_done": "Done Picking",

        # Calibration modal
        "calib_win_title": "Slot & Button Calibration (Max {max_slots} Slots)",
        "calib_header": "Coordinate Calibration",
        "calib_hint": "Left-click: mark • Right-click: Undo • OK anytime (partial allowed)",
        "calib_mode_slots": "Slots (Max 30)",
        "calib_mode_surrender": "Surrender",
        "calib_mode_confirm": "Okay",
        "calib_mode_fallback": "Home",
        "calib_mode_reward": "Reward (1-3)",
        "calib_prompt_slots": "Calibrated slots: {n}/{max_slots}  |  Click Slot S{next_n} on the bottom bar, or click OK anytime.",
        "calib_prompt_slots_full": "Maximum {max_slots}/{max_slots} slots reached. Click OK to apply calibration.",
        "calib_prompt_surrender": "[Optional] Click the SURRENDER button (red, bottom-left during battle).",
        "calib_prompt_confirm": "[Optional] Click the OKAY / CONFIRM button on the surrender modal.",
        "calib_prompt_fallback": "[Optional] Click the RETURN HOME button on the battle end screen.",
        "calib_prompt_reward": "[Optional] Click 1 point (Focus) or up to 3 Pick a Reward cards ({n}/3). Right-click: Undo.",
        "calib_prompt_reward_full": "Maximum 3/3 Reward cards marked. Click OK to save or Undo to adjust.",
        "calib_btn_reset": "Reset Slots",
        "calib_btn_undo": "Undo",
        "calib_btn_save": "OK / Save Calibration",
        "calib_preview_slots": "Active slots: {n}/{max_slots} ({sample}{more})  |  Autofarm clicks S1..S{n} only",
        "calib_preview_none": "No slot points set (0/{max_slots})  |  Uses linear fallback",
        "calib_preview_reward_suffix": "  |  Reward: {n} pts",

        # Console log messages
        "log_adb_connected": "[ADB] Connected to: {dev}",
        "log_adb_none": "[ADB] No device found. Start your emulator then click ⟳.",
        "log_adb_active": "[ADB] Active device: {dev}",
        "log_adb_unavailable": "[ADB] Device '{choice}' is unavailable!",
        "log_hotkey_fail": "[!] Failed to register F3 hotkey: {err}",
        "log_stats_reset": "[*] Session statistics reset.",
        "log_bot_stopped_reason": "[|||] Bot stopped: {reason}",
        "log_bot_stopped": "[|||] ENGINE STOPPED",
        "log_ocr_no_dev": "[!] Test OCR failed: No ADB device! Click ⟳ first.",
        "log_ocr_cap_fail": "[!] Test OCR: Screenshot failed, check ADB connection!",
        "log_ocr_result": "[OCR] State: {state} @{pos} | Loot: G:{g:,} E:{e:,} D:{d:,} | Vision: {vis:.0f}ms (Cap: {cap:.0f}ms)",
        "log_ocr_err": "[!] Test OCR error: {err}",
        "log_calib_no_dev": "[!] Calibration failed: No ADB device! Click ⟳ first.",
        "log_calib_capturing": "[*] Capturing screenshot for Calibration...",
        "log_calib_cap_fail": "[!] Calibration screenshot failed, check ADB connection!",
        "log_calib_saved": "[+] Calibration saved: Slot1=({sx},{sy}) Spacing={spc} Sur=({surx},{sury})",
        "log_calib_slots_saved": "[+] Calibration applied: {n} calibrated slots (S1..S{n}). Autofarm will only click those {n} slots.",
        "log_calib_cleared": "[+] Slot calibration cleared (linear fallback active). Optional button coordinates updated.",
        "log_settings_saved": "[+] Target loot & settings saved to config.ini!",
        "log_slot_missing_pat": "[!] Slot S{idx}: pattern '{pat}' not found!",
        "log_slot_uncalibrated": "[!] Slot S{idx} exceeds calibrated limit ({limit} slots) and will be skipped during autofarm.",
        "log_interval_auto": "[*] Delay reset to Auto (Default)",
        "log_interval_custom": "[*] Custom delay set: {val}s",
        "log_profile_saved": "[+] Profile '{name}' saved!",
        "log_profile_deleted": "[-] Profile '{name}' deleted!",
        "log_profile_del_fail": "[!] Failed to delete profile '{name}': {err}",
        "log_profile_missing": "[!] Profile file '{name}' not found!",
        "log_profile_load_fail": "[!] Failed to load profile '{name}': {err}",
        "log_profile_loaded_missing": "[!] Profile '{name}' loaded with {count} missing pattern(s) (highlighted in red).",
        "log_profile_loaded": "[*] Profile '{name}' loaded!",
        "log_picker_no_dev": "[!] No ADB device! Click ⟳ first.",
        "log_picker_capturing": "[*] Capturing screenshot for {cat}...",
        "log_picker_cap_fail": "[!] Screenshot failed, check ADB connection!",
        "log_record_reset": "[*] Recorded points for {cat} cleared.",
        "log_pattern_saved": "[+] Pattern {cat} saved: {name} ({n} points)",
        "log_pattern_deleted": "[-] Pattern {name} deleted!",
        "log_start_no_dev": "[!] No ADB device! Click ⟳ first.",
        "log_engine_crash": "[!] Engine crash: {err}",
        "log_lang_changed": "[*] Language switched to English (EN).",
    },
}


def tr(lang: str, key: str, **kwargs) -> str:
    """Translate a UI string key for the given language ('ID' or 'EN')."""
    code = normalize_lang(lang)
    template = STRINGS.get(code, STRINGS["EN"]).get(key, STRINGS["EN"].get(key, key))
    if kwargs:
        try:
            return template.format(**kwargs)
        except (KeyError, ValueError):
            return template
    return template


def state_label(lang: str, state: str) -> str:
    """Translate internal engine state code to a clean localized badge label."""
    code = normalize_lang(lang)
    clean = str(state or "IDLE").upper()
    return STATE_LABELS.get(code, STATE_LABELS["EN"]).get(clean, clean)
