import configparser
import copy
import json
import math
import os
import re
import threading
import time
import tkinter as tk
from tkinter import messagebox

import customtkinter as ctk
import cv2
import keyboard
from PIL import Image, ImageTk

from adb_controller import ADBController
from attack_logic import MAX_CALIB_SLOTS, AttackLogic
from i18n import normalize_lang, state_label, tr
from main import BotEngine
from vision import Vision

try:
    from ai_strategist import (
        AI_FALLBACK_MODES,
        AI_PROVIDERS,
        AI_UNIT_PRESETS,
        DEFAULT_AI_MODELS,
        get_api_key,
        plan_attack,
        set_api_key,
    )
except ImportError:
    AI_PROVIDERS = ("gemini", "openrouter", "custom")
    DEFAULT_AI_MODELS = {
        "gemini": "gemini-3.5-flash-lite",
        "openrouter": "google/gemini-2.0-flash-exp:free",
        "custom": "qwen2.5vl",
    }
    AI_FALLBACK_MODES = ("local_funnel", "manual")
    AI_UNIT_PRESETS = [
        "Auto", "Dragon", "Balloon", "Electro Dragon", "Baby Dragon",
        "Lava Hound", "Yeti", "Root Rider", "Barbarian", "Archer",
        "Super Barbarian", "Sneaky Goblin", "Wall Breaker", "Super Wall Breaker",
        "Stone Slammer", "Battle Blimp", "Log Launcher", "Flame Flinger",
        "Barbarian King", "Archer Queen", "Grand Warden", "Royal Champion",
        "Minion Prince", "Rage Spell", "Freeze Spell", "Lightning Spell",
        "Heal Spell", "Invisibility Spell", "Overgrowth Spell", "Poison Spell",
        "Clone Spell",
    ]

    def get_api_key(_provider: str) -> str:
        return ""

    def set_api_key(_provider: str, _api_key: str) -> None:
        return None

    def plan_attack(*_args, **_kwargs) -> dict:
        raise RuntimeError("ai_strategist module is not available")

try:
    from base_analyzer import render_annotated_image, render_plan_overlay_image
except ImportError:
    def render_annotated_image(img_bgr, _base_map, selected_points=None, timeline=None, max_width=960):
        return img_bgr

    def render_plan_overlay_image(img_bgr, _base_map, plan=None, max_width=960):
        return img_bgr

try:
    from coc_knowledge import HERO_EQUIPMENT_DB
except ImportError:
    HERO_EQUIPMENT_DB = {}

# ================= DESIGN TOKENS =================
# 3-tier neutral dark elevation ladder (never pure #000000)
C_BG        = "#0D0F13"   # window canvas
C_CARD      = "#14171E"   # primary cards & header
C_INNER     = "#1B1F29"   # inputs, dropdowns, slot rows
C_SLATE     = "#242A36"   # secondary fill / active segment
C_SLATE_H   = "#2E3545"   # hover state
C_CONSOLE   = "#0A0C10"   # console well
C_BORDER    = "#282F3E"   # 1px card hairline border
C_BORDER_CTRL = "#343D4F" # interactive control border (higher dark-mode visibility)
C_DIVIDER   = "#1D222D"   # subtle inner divider

# Typography (all >= 4.5:1 WCAG AA on C_CARD and C_INNER)
C_TEXT      = "#EDF0F5"   # primary off-white (15.7:1)
C_MUTED     = "#A0A9B8"   # secondary labels (7.57:1 on card, 6.95:1 on inner)
C_FAINT     = "#828B9B"   # hints & column headers (5.22:1 on card, 4.80:1 on inner)

# Restrained Accents
C_GREEN     = "#167E52"   # primary action (5.07:1 with #FFFFFF, WCAG AA)
C_GREEN_H   = "#198758"   # hover (4.55:1 with #FFFFFF, WCAG AA)
C_GREEN_BG  = "#132920"
C_GREEN_TXT = "#4ADE80"

C_ACCENT    = "#D9A441"   # brand / focus accent (desaturated gold)
C_ACC_HOV   = "#E5B55A"
C_ACC_TXT   = "#16130E"
C_ACC_BG    = "#262015"

C_RED       = "#C94A4A"   # semantic danger (active Stop / missing / delete hover)
C_RED_H     = "#DC5A5A"
C_RED_BG    = "#2A1719"
C_RED_TXT   = "#F28B82"

C_CYAN      = "#06B6D4"   # reward calibration & mid-battle reward accent
C_CYAN_BG   = "#102730"
C_CYAN_TXT  = "#22D3EE"
C_AI_ACTIVE = "#0E6073"   # Auto AI active segment fill (6.37:1 WCAG AA with C_TEXT)
C_AI_ACT_H  = "#12758C"   # Auto AI active hover fill (4.78:1 WCAG AA with C_TEXT)

# Desaturated resource indicators
GOLD_C      = "#E5B94C"
ELIXIR_C    = "#C27DF2"
DARK_C      = "#8F8AE8"

FONT        = "Segoe UI"
MONO        = "Consolas"
CANON_W     = 1280
CANON_H     = 720
MAX_SLOTS   = MAX_CALIB_SLOTS
MAX_REWARD_POINTS = 3
MAX_LOG_LINES = 500

ASSETS_DIR      = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets")
APP_ICON_ICO    = os.path.join(ASSETS_DIR, "app_icon.ico")
APP_LOGO_PNG    = os.path.join(ASSETS_DIR, "app_logo.png")
HEADER_LOGO_PNG = os.path.join(ASSETS_DIR, "logo_header.png")

SLOT_TYPES = ["Troops", "Siege", "CC", "Hero", "Spells", "Empty"]
LOOT_MODES = ["AND", "OR", "TOTAL"]
REWARD_MODES = ("Focus", "Random")
ATTACK_MODES = ("manual", "auto_ai")
AI_PROVIDER_LABELS = {
    "gemini": "Gemini",
    "openrouter": "OpenRouter",
    "custom": "Custom",
}
AI_LABEL_TO_PROVIDER = {v.lower(): k for k, v in AI_PROVIDER_LABELS.items()}
SURRENDER_OPTIONS = ["Off", "40s", "50s", "60s", "70s", "80s", "90s"]
ABILITY_OPTIONS = ["Off", "10s", "15s", "20s", "25s"]
RELOAD_OPTIONS = ["Auto", "1m", "2m", "3m", "4m", "5m", "6m", "7m", "8m", "9m", "10m", "Off"]

STATE_COLORS = {
    "IDLE":            (C_INNER,    C_MUTED),
    "DETECT_SCREEN":   ("#1A2638",  "#7DD3FC"),
    "HOME":            (C_ACC_BG,   C_ACCENT),
    "MENU_ATTACK":     (C_ACC_BG,   C_ACCENT),
    "CONFIRM_ATTACK":  (C_ACC_BG,   C_ACCENT),
    "SEARCHING":       ("#282113",  GOLD_C),
    "ATTACKING":       (C_GREEN_BG, C_GREEN_TXT),
    "RETURNING":       ("#1B2436",  "#93C5FD"),
    "SURRENDER_MODAL": (C_RED_BG,   C_RED_TXT),
    "BATTLE_END":      ("#1B2436",  "#93C5FD"),
    "EVENT_CHEST":     ("#282113",  GOLD_C),
    "EVENT_CONTINUE":  ("#1B2436",  "#93C5FD"),
    "PICK_REWARD":     (C_CYAN_BG,  C_CYAN_TXT),
    "STAR_BONUS":      ("#282113",  GOLD_C),
    "CONNECTION_LOST": (C_RED_BG,   C_RED_TXT),
}


# ================= PURE HELPERS =================

def parse_number(text) -> int:
    """Parse human-friendly loot numbers into non-negative int.

    Examples:
        "1.5m" / "1,5m" -> 1500000
        "1.5k" / "2.5k" -> 1500 / 2500
        "300k"          -> 300000
        "300.000"       -> 300000
        "300,000"       -> 300000
        "0" / "" / "abc" -> 0
    """
    if text is None:
        return 0
    t = str(text).strip().lower().replace(" ", "").replace("_", "")
    if not t:
        return 0

    mult = 1
    if t.endswith("k"):
        mult = 1_000
        t = t[:-1]
    elif t.endswith("m"):
        mult = 1_000_000
        t = t[:-1]

    if not t:
        return 0

    if mult > 1:
        if "." in t and "," in t:
            if t.rfind(",") > t.rfind("."):
                t = t.replace(".", "").replace(",", ".")
            else:
                t = t.replace(",", "")
        elif "," in t:
            t = t.replace(",", ".") if t.count(",") == 1 else t.replace(",", "")
        elif t.count(".") > 1:
            t = t.replace(".", "")
        try:
            val = float(t) * mult
            if not math.isfinite(val):
                return 0
            return max(0, int(round(val)))
        except (ValueError, OverflowError):
            return 0

    if "." in t and "," in t:
        if t.rfind(",") > t.rfind("."):
            t = t.replace(".", "").replace(",", ".")
        else:
            t = t.replace(",", "")
        try:
            val = float(t)
            return max(0, int(round(val))) if math.isfinite(val) else 0
        except (ValueError, OverflowError):
            return 0

    for sep in (".", ","):
        if sep in t:
            parts = t.split(sep)
            if (
                parts[0]
                and all(p.isdigit() for p in parts)
                and all(len(p) == 3 for p in parts[1:])
            ):
                t = "".join(parts)
            elif len(parts) == 2 and all(p.isdigit() for p in parts if p):
                t = f"{parts[0]}.{parts[1]}"
            else:
                return 0
            break

    try:
        val = float(t)
        if not math.isfinite(val):
            return 0
        return max(0, int(round(val)))
    except (ValueError, OverflowError):
        return 0


def sanitize_filename(name: str) -> str:
    """Strip illegal path/filename characters cleanly."""
    if not name:
        return ""
    cleaned = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "", str(name))
    cleaned = cleaned.replace("..", "").strip().strip(".")
    return cleaned


def normalize_unit_type(unit_type: str) -> str:
    """Normalize legacy or unknown unit type names into current SLOT_TYPES."""
    if not unit_type:
        return "Troops"
    val = str(unit_type).strip()
    if val in ("Naga", "Balloon"):
        return "Troops"
    if val == "Spell":
        return "Spells"
    if val in SLOT_TYPES:
        return val
    return "Troops"


def resolve_strategy_folder(unit_type: str, base_dir: str = "strategies"):
    """Map slot unit type to its strategy folder (backward-compatible)."""
    if not unit_type or unit_type == "Empty":
        return None
    if unit_type == "Hero":
        return os.path.join(base_dir, "Hero")
    if unit_type in ("Spell", "Spells"):
        spells_dir = os.path.join(base_dir, "Spells")
        if os.path.isdir(spells_dir):
            return spells_dir
        return os.path.join(base_dir, "Spell")
    specific = os.path.join(base_dir, unit_type)
    if os.path.isdir(specific):
        return specific
    return os.path.join(base_dir, "Troops")


def list_patterns_for_type(unit_type: str, base_dir: str = "strategies") -> list:
    folder = resolve_strategy_folder(unit_type, base_dir=base_dir)
    if not folder or not os.path.isdir(folder):
        return []
    return sorted(
        f[:-5] for f in os.listdir(folder) if f.lower().endswith(".json")
    )


def pattern_exists(unit_type: str, pattern_name: str, base_dir: str = "strategies") -> bool:
    if not unit_type or unit_type == "Empty":
        return True
    if not pattern_name or pattern_name == "Default":
        return True
    folder = resolve_strategy_folder(unit_type, base_dir=base_dir)
    if not folder:
        return False
    return os.path.isfile(os.path.join(folder, f"{pattern_name}.json"))


def format_compact_number(n: int) -> str:
    n = int(n or 0)
    if n >= 1_000_000:
        s = f"{n / 1_000_000:.2f}".rstrip("0").rstrip(".")
        return f"{s}M"
    if n >= 1_000:
        s = f"{n / 1_000:.1f}".rstrip("0").rstrip(".")
        return f"{s}k"
    return str(n)


def format_duration(seconds: float) -> str:
    secs = max(0, int(seconds))
    h, rem = divmod(secs, 3600)
    m, s = divmod(rem, 60)
    return f"{h:02d}:{m:02d}:{s:02d}"


def _parse_bool_setting(value, default: bool = True) -> bool:
    if isinstance(value, bool):
        return value
    if value is None:
        return default
    text = str(value).strip().lower()
    if text in ("1", "true", "yes", "on"):
        return True
    if text in ("0", "false", "no", "off"):
        return False
    return default


def _normalize_reward_mode(value) -> str:
    """Normalize localized or raw event reward mode to canonical 'Focus' or 'Random'."""
    text = str(value or "").strip().lower()
    if text in ("random", "acak"):
        return "Random"
    return "Focus"


def _normalize_attack_mode(value) -> str:
    """Normalize localized or raw attack mode to canonical 'manual' or 'auto_ai'."""
    text = str(value or "").strip().lower().replace(" ", "_")
    if text in ("auto_ai", "auto", "ai"):
        return "auto_ai"
    return "manual"


def _normalize_ai_provider(value) -> str:
    """Normalize provider display label or slug to canonical provider id."""
    text = str(value or "").strip().lower()
    if text in AI_PROVIDERS:
        return text
    if text in AI_LABEL_TO_PROVIDER:
        return AI_LABEL_TO_PROVIDER[text]
    return "gemini"


def _normalize_ai_fallback(value) -> str:
    """Normalize localized or raw AI fallback mode to canonical 'local_funnel' or 'manual'."""
    text = str(value or "").strip().lower().replace(" ", "_")
    if text in ("manual", "manual_pattern", "pattern_manual"):
        return "manual"
    return "local_funnel"


class _Tooltip:
    """Lightweight hover tooltip for icon-only and compact desktop controls."""

    def __init__(self, widget, text: str, delay_ms: int = 350):
        self.widget = widget
        self.text = text
        self.delay_ms = delay_ms
        self._after_id = None
        self._tip_win = None
        if isinstance(widget, ctk.CTkSegmentedButton) and hasattr(widget, "_buttons_dict"):
            targets = list(widget._buttons_dict.values())
        elif isinstance(widget, ctk.CTkSwitch):
            targets = [
                t for t in (getattr(widget, "_canvas", None), getattr(widget, "_text_label", None))
                if t is not None
            ] or [widget]
        else:
            targets = [widget]
        for target in targets:
            try:
                target.bind("<Enter>", self._schedule, add="+")
                target.bind("<Leave>", self._hide, add="+")
                target.bind("<ButtonPress>", self._hide, add="+")
                target.bind("<Destroy>", self._hide, add="+")
            except (NotImplementedError, tk.TclError):
                pass

    def set_text(self, text: str):
        self.text = text

    def _schedule(self, _event=None):
        self._cancel()
        try:
            self._after_id = self.widget.after(self.delay_ms, self._show)
        except tk.TclError:
            self._after_id = None

    def _cancel(self):
        if self._after_id is not None:
            try:
                self.widget.after_cancel(self._after_id)
            except tk.TclError:
                pass
            self._after_id = None

    def _show(self):
        self._after_id = None
        if self._tip_win is not None:
            return
        try:
            if not self.widget.winfo_exists():
                return
            x = self.widget.winfo_rootx() + 6
            y = self.widget.winfo_rooty() + self.widget.winfo_height() + 6
            win = tk.Toplevel(self.widget)
            win.wm_overrideredirect(True)
            win.wm_attributes("-topmost", True)
            win.configure(bg=C_BORDER_CTRL)
            lbl = tk.Label(
                win, text=self.text, bg=C_CARD, fg=C_TEXT,
                font=(FONT, 9), padx=8, pady=4,
            )
            lbl.pack(padx=1, pady=1)
            win.wm_geometry(f"+{x}+{y}")
            self._tip_win = win
        except tk.TclError:
            self._tip_win = None

    def _hide(self, _event=None):
        self._cancel()
        if self._tip_win is not None:
            try:
                self._tip_win.destroy()
            except tk.TclError:
                pass
            self._tip_win = None


# ================= MAIN APPLICATION =================

class CoCMasterUI(ctk.CTk):
    def __init__(self):
        super().__init__()
        self.title("COC Auto Farm")
        screen_h = self.winfo_screenheight()
        win_h = min(740, max(680, screen_h - 80))
        self.geometry(f"820x{win_h}+60+30")
        self.minsize(780, 680)
        self.configure(fg_color=C_BG)
        ctk.set_appearance_mode("dark")

        # --- THREAD-SAFE STATE ---
        self._closing = False
        self._ui_ready = False
        self._settings_lock = threading.Lock()
        self._stats_lock = threading.Lock()
        self._settings_snapshot = {
            "min_gold": 0,
            "min_elixir": 0,
            "min_dark": 0,
            "loot_mode": "AND",
            "slots": [],
            "surrender": "60s",
            "ability_delay": "20s",
            "max_attacks": 0,
            "reward_mode": "Focus",
            "auto_zoom_out": True,
            "reload_delay": "Auto",
            "attack_mode": "manual",
            "ai_provider": "gemini",
            "ai_model": DEFAULT_AI_MODELS.get("gemini", "gemini-2.5-flash"),
            "ai_endpoint": "",
            "ai_fallback": "local_funnel",
        }
        self._stats = {"attacks": 0, "skips": 0, "gold": 0, "elixir": 0, "dark": 0}
        self._engine_state = "IDLE"
        self._session_started_at = None
        self._session_elapsed = 0.0
        self._timer_after_id = None
        self._icon_after_id = None
        self._icon_photo = None
        self._header_logo_img = None
        self._capturing_picker = False
        self._testing_vision = False
        self._testing_ai = False
        self._ai_key_visible = False
        self._ai_has_preview_result = False
        self._hotkey_handle = None
        self._config_dirty = False
        self._active_tab_key = "farming"
        self._selected_profile = None

        # --- CONFIGURATION (config.ini) ---
        self.config = configparser.ConfigParser()
        self.config.read("config.ini", encoding="utf-8")
        for section in ["Settings", "Loot", "Coordinates"]:
            if section not in self.config:
                self.config[section] = {}

        self.lang = normalize_lang(self.config["Settings"].get("language", "id"))
        self._reward_mode = _normalize_reward_mode(
            self.config["Settings"].get("event_reward_mode", "Focus")
        )
        self._attack_mode = _normalize_attack_mode(
            self.config["Settings"].get("attack_mode", "manual")
        )
        self._ai_provider = _normalize_ai_provider(
            self.config["Settings"].get("ai_provider", "gemini")
        )
        _default_model = DEFAULT_AI_MODELS.get(self._ai_provider, "gemini-2.5-flash")
        self._ai_model_init = (
            (self.config["Settings"].get("ai_model", "") or "").strip() or _default_model
        )
        self._ai_endpoint_init = (self.config["Settings"].get("ai_endpoint", "") or "").strip()
        self._ai_fallback = _normalize_ai_fallback(
            self.config["Settings"].get("ai_fallback", "local_funnel")
        )
        self.auto_zoom_out_var = ctk.BooleanVar(
            value=_parse_bool_setting(
                self.config["Settings"].get("auto_zoom_out", "true"),
                default=True,
            )
        )
        preferred_device = self.config["Settings"].get("adb_device", "auto")
        try:
            match_threshold = float(self.config["Settings"].get("match_threshold", "0.7"))
        except ValueError:
            match_threshold = 0.7

        self.adb = ADBController(preferred=preferred_device)
        self.eye = Vision(threshold=match_threshold)
        coords = dict(self.config["Coordinates"]) if self.config["Coordinates"] else None
        self.logic = AttackLogic(self.adb, coords=coords)
        self.bot_running = False

        self.troop_slots = []
        self._drag_slot = None
        self._drag_pending = None
        self._drag_hold_after_id = None
        self._drag_ghost = None
        self._drag_ghost_label = None
        self._drag_scroll_after_id = None
        self._drag_last_y = 0
        self.temp_records = {"Troops": [], "Hero": [], "Spells": []}
        self.active_record_category = "Troops"
        self._pattern_sel = {}
        self.picker_win = None
        self.calib_win = None
        self.ai_preview_win = None
        self._picker_scale = 1.0
        self._picker_img_size = (CANON_W, CANON_H)

        os.makedirs("profiles", exist_ok=True)
        os.makedirs("strategies", exist_ok=True)

        # ============ 1. TOP APP HEADER BAR ============
        header = ctk.CTkFrame(self, fg_color=C_CARD, corner_radius=0, height=52)
        header.pack(fill="x", side="top")
        header.pack_propagate(False)

        # Left: Brand logo + title + version tag
        brand = ctk.CTkFrame(header, fg_color="transparent")
        brand.pack(side="left", padx=(18, 0))
        logo_path = HEADER_LOGO_PNG if os.path.isfile(HEADER_LOGO_PNG) else APP_LOGO_PNG
        if os.path.isfile(logo_path):
            try:
                _logo_pil = Image.open(logo_path).convert("RGBA")
                self._header_logo_img = ctk.CTkImage(
                    light_image=_logo_pil, dark_image=_logo_pil, size=(28, 28)
                )
                ctk.CTkLabel(
                    brand, image=self._header_logo_img, text=""
                ).pack(side="left", padx=(0, 9))
            except Exception:
                self._header_logo_img = None
        ctk.CTkLabel(
            brand, text="COC Auto Farm", font=(FONT, 14, "bold"), text_color=C_TEXT
        ).pack(side="left")
        ctk.CTkLabel(
            brand, text="v3", font=(MONO, 10, "bold"),
            fg_color=C_INNER, text_color=C_ACCENT, corner_radius=5,
            height=20, padx=6,
        ).pack(side="left", padx=(8, 0))

        # Right: Utility actions + Language toggle (ID | EN)
        utils = ctk.CTkFrame(header, fg_color="transparent")
        utils.pack(side="right", padx=(0, 18))

        self.lang_switch = ctk.CTkSegmentedButton(
            utils, values=["ID", "EN"], width=66, height=30, corner_radius=7,
            font=(FONT, 10, "bold"),
            fg_color=C_INNER, selected_color=C_SLATE, selected_hover_color=C_SLATE_H,
            unselected_color=C_INNER, unselected_hover_color=C_BG,
            text_color=C_TEXT, command=self.on_language_change,
        )
        self.lang_switch.set(self.lang)
        self.lang_switch.pack(side="right", padx=(8, 0))
        self._tip_lang = _Tooltip(self.lang_switch, self._t("tip_lang_switch"))

        self.btn_calib = ctk.CTkButton(
            utils, text=self._t("btn_calibrate"), width=74, height=30, corner_radius=7,
            fg_color=C_INNER, hover_color=C_SLATE, border_width=1,
            border_color=C_BORDER_CTRL, text_color=C_TEXT, font=(FONT, 11),
            command=self.open_calibration_modal,
        )
        self.btn_calib.pack(side="right")

        self.btn_test_ocr = ctk.CTkButton(
            utils, text=self._t("btn_test_ocr"), width=72, height=30, corner_radius=7,
            fg_color=C_INNER, hover_color=C_SLATE, border_width=1,
            border_color=C_BORDER_CTRL, text_color=C_TEXT, font=(FONT, 11),
            command=self.test_vision,
        )
        self.btn_test_ocr.pack(side="right", padx=(0, 6))

        # Center-right: Device controls + status pill
        dev_box = ctk.CTkFrame(header, fg_color="transparent")
        dev_box.pack(side="right", padx=(0, 10))

        self.status_pill = ctk.CTkFrame(
            dev_box, fg_color=C_INNER, corner_radius=7, height=30,
            border_width=1, border_color=C_BORDER,
        )
        self.status_pill.pack(side="right", padx=(6, 0))
        self.lbl_status = ctk.CTkLabel(
            self.status_pill, text="●", font=(FONT, 9), text_color=C_RED_TXT
        )
        self.lbl_status.pack(side="left", padx=(8, 4), pady=4)
        self.lbl_device = ctk.CTkLabel(
            self.status_pill, text=self._t("status_offline"), font=(FONT, 11), text_color=C_MUTED
        )
        self.lbl_device.pack(side="left", padx=(0, 9), pady=4)

        self.btn_refresh_dev = ctk.CTkButton(
            dev_box, text="⟳", width=30, height=30, corner_radius=7,
            fg_color=C_INNER, hover_color=C_SLATE, border_width=1,
            border_color=C_BORDER_CTRL, text_color=C_MUTED, font=(FONT, 13),
            command=self.refresh_devices,
        )
        self.btn_refresh_dev.pack(side="right", padx=(6, 0))
        self._tip_refresh_dev = _Tooltip(self.btn_refresh_dev, self._t("tip_refresh_adb"))

        self.device_menu = ctk.CTkOptionMenu(
            dev_box, values=["auto"], width=130, height=30, corner_radius=7,
            command=self.on_device_change, dynamic_resizing=False,
            fg_color=C_INNER, button_color=C_SLATE, button_hover_color=C_SLATE_H,
            text_color=C_TEXT, font=(FONT, 11), anchor="w",
        )
        self.device_menu.pack(side="right")

        # Hairline divider under header
        ctk.CTkFrame(self, height=1, fg_color=C_BORDER, corner_radius=0).pack(fill="x", side="top")

        # ============ 2. PERSISTENT COMMAND FOOTER ============
        footer_wrap = ctk.CTkFrame(self, fg_color=C_BG, corner_radius=0)
        footer_wrap.pack(side="bottom", fill="x", padx=18, pady=(6, 14))

        self.btn_start = ctk.CTkButton(
            footer_wrap, text=self._t("btn_start_bot"), height=42, corner_radius=8,
            fg_color=C_GREEN, hover_color=C_GREEN_H, text_color="#FFFFFF",
            font=(FONT, 13, "bold"), command=self.start_bot,
        )
        self.btn_start.pack(side="left", fill="x", expand=True, padx=(0, 8))

        self.btn_stop = ctk.CTkButton(
            footer_wrap, text=self._t("btn_stop_bot"), height=42, width=116, corner_radius=8,
            fg_color=C_CARD, hover_color=C_CARD, border_width=1,
            border_color=C_BORDER, text_color=C_FAINT, text_color_disabled=C_FAINT,
            font=(FONT, 12, "bold"), state="disabled", command=self.stop_bot,
        )
        self.btn_stop.pack(side="right")

        # ============ 3. WORKSPACE NAVIGATION BAR ============
        nav = ctk.CTkFrame(self, fg_color="transparent")
        nav.pack(fill="x", padx=18, pady=(12, 8))

        self.main_tabs = ctk.CTkSegmentedButton(
            nav,
            values=[self._t("tab_farming"), self._t("tab_recorder"), self._t("tab_ai")],
            height=32, corner_radius=8, font=(FONT, 10, "bold"),
            fg_color=C_CARD, selected_color=C_SLATE, selected_hover_color=C_SLATE_H,
            unselected_color=C_CARD, unselected_hover_color=C_INNER,
            text_color=C_TEXT, command=self.switch_main_tab,
        )
        self.main_tabs.set(self._t("tab_farming"))
        self.main_tabs.pack(side="left")

        self.attack_mode_wrap = ctk.CTkFrame(
            nav, fg_color=C_CARD, corner_radius=9, border_width=1,
            border_color=C_CYAN if self._attack_mode == "auto_ai" else C_BORDER,
        )
        self.attack_mode_wrap.pack(side="left", padx=(10, 0))
        manual_lbl = self._t("mode_manual")
        auto_ai_lbl = self._t("mode_auto_ai")
        self.attack_mode_switch = ctk.CTkSegmentedButton(
            self.attack_mode_wrap,
            values=[manual_lbl, auto_ai_lbl],
            height=28, corner_radius=6, font=(FONT, 10, "bold"),
            fg_color=C_CARD,
            selected_color=C_AI_ACTIVE if self._attack_mode == "auto_ai" else C_SLATE,
            selected_hover_color=C_AI_ACT_H if self._attack_mode == "auto_ai" else C_SLATE_H,
            unselected_color=C_CARD, unselected_hover_color=C_INNER,
            text_color=C_TEXT,
            command=self.on_attack_mode_change,
        )
        self.attack_mode_switch.set(
            auto_ai_lbl if self._attack_mode == "auto_ai" else manual_lbl
        )
        self.attack_mode_switch.pack(padx=2, pady=2)
        self._tip_attack_mode = _Tooltip(self.attack_mode_switch, self._t("tip_attack_mode"))

        self.btn_save_cfg = ctk.CTkButton(
            nav, text=self._t("btn_save_cfg"), width=128, height=30, corner_radius=7,
            fg_color=C_CARD, hover_color=C_SLATE, border_width=1,
            border_color=C_BORDER_CTRL, text_color=C_TEXT, font=(FONT, 11),
            command=self.save_settings,
        )
        self.btn_save_cfg.pack(side="right")
        self._tip_save_cfg = _Tooltip(self.btn_save_cfg, self._t("tip_save_cfg"))

        self.lbl_shortcut_hint = ctk.CTkLabel(
            nav, text=self._t("shortcut_hint"), font=(FONT, 9), text_color=C_FAINT
        )
        self.lbl_shortcut_hint.pack(side="right", padx=(0, 8))

        # ============ 4. CONTENT AREA (3 TABS) ============
        self.content_area = ctk.CTkFrame(self, fg_color="transparent")
        self.content_area.pack(fill="both", expand=True, padx=18, pady=(0, 4))

        self.tab_farming = ctk.CTkFrame(self.content_area, fg_color="transparent")
        self.tab_recorder = ctk.CTkFrame(self.content_area, fg_color="transparent")
        self.tab_ai = ctk.CTkFrame(self.content_area, fg_color="transparent")

        self._build_farming_tab(self.tab_farming)
        self._build_recorder_tab(self.tab_recorder)
        self._build_ai_tab(self.tab_ai)

        self.tab_farming.pack(fill="both", expand=True)

        # ============ INIT DATA ============
        self.refresh_profiles()
        restored_slots = self._restore_last_slots_on_startup()
        if not restored_slots:
            self.add_new_slot()
        self._apply_attack_mode_to_slots()
        self.refresh_devices()
        self.switch_category("Troops")
        self._ui_ready = True
        self._refresh_settings_snapshot()
        self._mark_config_clean()
        self._sync_action_button_states()

        if restored_slots:
            if self._selected_profile:
                self.log(
                    self._t(
                        "log_slots_restored_profile",
                        count=len(self.troop_slots),
                        name=self._selected_profile,
                    )
                )
            else:
                self.log(self._t("log_slots_restored", count=len(self.troop_slots)))

        if self._attack_mode == "auto_ai":
            self._maybe_warmup_yolo()

        # Desktop keyboard shortcuts (antislop R-32)
        self.bind("<Control-s>", lambda _e: self.save_settings())
        self.bind("<Control-S>", lambda _e: self.save_settings())
        self.bind("<F5>", lambda _e: self.refresh_devices())
        self.bind("<Control-Key-1>", lambda _e: self._select_tab("farming"))
        self.bind("<Control-Key-2>", lambda _e: self._select_tab("recorder"))
        self.bind("<Control-Key-3>", lambda _e: self._select_tab("ai"))
        self.bind("<Escape>", self._cancel_slot_drag)

        try:
            self._hotkey_handle = keyboard.add_hotkey("f3", self.trigger_popup)
        except Exception as exc:
            self.log(self._t("log_hotkey_fail", err=exc))

        self.protocol("WM_DELETE_WINDOW", self.on_close)

        # Apply custom window/taskbar icon immediately and again after CTk's 200ms default icon hook
        self._apply_window_icon()
        try:
            self._icon_after_id = self.after(260, self._apply_window_icon)
        except tk.TclError:
            self._icon_after_id = None

        if self.adb.device_id:
            self.log(self._t("log_adb_connected", dev=self.adb.device_id))
        else:
            self.log(self._t("log_adb_none"))

    def _t(self, key: str, **kwargs) -> str:
        return tr(self.lang, key, **kwargs)

    def _profile_placeholder(self) -> str:
        return self._t("profile_placeholder")

    def on_language_change(self, lang: str):
        new_lang = normalize_lang(lang)
        if new_lang == self.lang:
            return
        self.lang = new_lang
        self.config["Settings"]["language"] = self.lang.lower()
        self._write_config()
        self.apply_language()
        self.log(self._t("log_lang_changed"))

    def apply_language(self):
        """Re-render every visible UI label, button, tab, state pill, and tooltip in active language."""
        try:
            self.lang_switch.set(self.lang)
        except tk.TclError:
            pass

        # Header & tools
        self.refresh_status_label()
        self.btn_test_ocr.configure(
            text=self._t("btn_testing_ocr") if self._testing_vision else self._t("btn_test_ocr")
        )
        self.btn_calib.configure(text=self._t("btn_calibrate"))
        self._tip_refresh_dev.set_text(self._t("tip_refresh_adb"))
        self._tip_lang.set_text(self._t("tip_lang_switch"))

        # Nav & config save
        farm_lbl = self._t("tab_farming")
        rec_lbl = self._t("tab_recorder")
        ai_lbl = self._t("tab_ai")
        self.main_tabs.configure(values=[farm_lbl, rec_lbl, ai_lbl])
        tab_label_map = {"farming": farm_lbl, "recorder": rec_lbl, "ai": ai_lbl}
        self.main_tabs.set(tab_label_map.get(self._active_tab_key, farm_lbl))

        manual_lbl = self._t("mode_manual")
        auto_ai_lbl = self._t("mode_auto_ai")
        self.attack_mode_switch.configure(values=[manual_lbl, auto_ai_lbl])
        self.attack_mode_switch.set(
            auto_ai_lbl if self._attack_mode == "auto_ai" else manual_lbl
        )
        if hasattr(self, "_tip_attack_mode"):
            self._tip_attack_mode._hide()
        self._tip_attack_mode = _Tooltip(self.attack_mode_switch, self._t("tip_attack_mode"))

        self.lbl_shortcut_hint.configure(text=self._t("shortcut_hint"))
        self.btn_save_cfg.configure(
            text=self._t("btn_save_cfg_dirty") if self._config_dirty else self._t("btn_save_cfg")
        )
        self._tip_save_cfg.set_text(self._t("tip_save_cfg"))

        # Target Loot & Battle Rules
        self.lbl_card_loot.configure(text=self._t("card_target_loot"))
        self.lbl_loot_mode.configure(text=self._t("lbl_mode"))
        self.lbl_card_battle.configure(text=self._t("card_battle_rules"))
        self.lbl_reload.configure(text=self._t("lbl_reload"))
        self._tip_reload.set_text(self._t("tip_reload"))
        self.lbl_surrender.configure(text=self._t("lbl_surrender"))
        self.lbl_ability.configure(text=self._t("lbl_ability"))
        self.lbl_max_atk.configure(text=self._t("lbl_max_atk"))
        self.lbl_event_reward.configure(text=self._t("lbl_event_reward"))
        cur_reward_mode = self._get_reward_mode_canonical()
        self._reward_mode = cur_reward_mode
        focus_lbl = self._t("reward_mode_focus")
        random_lbl = self._t("reward_mode_random")
        self.reward_mode_switch.configure(values=[focus_lbl, random_lbl])
        self.reward_mode_switch.set(random_lbl if cur_reward_mode == "Random" else focus_lbl)
        if hasattr(self, "_tip_event_reward"):
            self._tip_event_reward._hide()
        self._tip_event_reward = _Tooltip(self.reward_mode_switch, self._t("tip_event_reward"))
        self._tip_event_reward_lbl.set_text(self._t("tip_event_reward"))
        self.switch_auto_zoom.configure(text=self._t("lbl_auto_zoom_out"))
        self._tip_auto_zoom.set_text(self._t("tip_auto_zoom_out"))

        # Army Slots header, columns, empty state & existing slots
        self.lbl_card_slots.configure(text=self._t("card_army_slots"))
        self.lbl_profile.configure(text=self._t("lbl_profile"))
        self.btn_save_profile.configure(text=self._t("btn_save_profile"))
        self.btn_add_slot.configure(text=self._t("btn_add_slot"))
        self._tip_del_profile.set_text(self._t("tip_del_profile"))
        self.lbl_col_slot.configure(text=self._t("col_slot"))
        self.lbl_col_unit.configure(text=self._t("col_unit"))
        self.lbl_col_qty.configure(text=self._t("col_qty"))
        self.lbl_col_pattern.configure(
            text=self._t("col_ai_unit") if self._attack_mode == "auto_ai" else self._t("col_pattern")
        )
        self.lbl_col_delay.configure(text=self._t("col_delay"))
        self.lbl_empty_title.configure(text=self._t("empty_slots_title"))
        self.lbl_empty_sub.configure(text=self._t("empty_slots_sub"))
        self.btn_add_first_slot.configure(text=self._t("btn_add_first_slot"))

        # Profile dropdown placeholder (preserve selected real profile name)
        self.refresh_profiles()

        for f in self.troop_slots:
            self._update_interval_button_style(f)
            if hasattr(f, "_tip_grip"):
                f._tip_grip.set_text(self._t("tip_grip"))
            if hasattr(f, "_tip_num"):
                f._tip_num.set_text(self._t("tip_grip"))
            if hasattr(f, "_tip_up"):
                f._tip_up.set_text(self._t("tip_move_up"))
            if hasattr(f, "_tip_down"):
                f._tip_down.set_text(self._t("tip_move_down"))
            if hasattr(f, "_tip_del"):
                f._tip_del.set_text(self._t("tip_del_slot"))
            if hasattr(f, "_tip_delay"):
                f._tip_delay.set_text(self._t("tip_slot_delay"))

        # Telemetry & Console
        with self._stats_lock:
            st = self._engine_state
            snap = dict(self._stats)
        self._render_engine_state(st)
        self._render_stats(snap)
        self.btn_clear_console.configure(text=self._t("btn_clear"))
        self._tip_reset_stats.set_text(self._t("tip_reset_stats"))

        # Footer
        self.btn_start.configure(
            text=self._t("btn_bot_running") if self.bot_running else self._t("btn_start_bot")
        )
        self.btn_stop.configure(text=self._t("btn_stop_bot"))

        # Pattern Recorder tab
        self.lbl_card_recorder.configure(text=self._t("card_recorder"))
        self.btn_record_pts.configure(text=self._t("btn_record_points"))
        self.btn_reset_rec.configure(text=self._t("btn_reset"))
        self.btn_save_pattern.configure(text=self._t("btn_save_pattern"))
        self.lbl_card_saved.configure(text=self._t("card_saved_patterns"))
        self.btn_del_pattern.configure(text=self._t("btn_delete_pattern"))
        files_n = len(list_patterns_for_type(self.active_record_category))
        self.lbl_saved_count.configure(text=self._t("lbl_files_count", n=files_n))
        self._refresh_preview()
        self._update_saved_pattern_preview()

        # AI Strategist tab
        self.lbl_card_ai_config.configure(text=self._t("card_ai_config"))
        self.lbl_ai_provider.configure(text=self._t("lbl_ai_provider"))
        self.lbl_ai_model.configure(text=self._t("lbl_ai_model"))
        self.lbl_ai_fallback.configure(text=self._t("lbl_ai_fallback"))
        self.lbl_ai_endpoint.configure(text=self._t("lbl_ai_endpoint"))
        self.lbl_ai_apikey.configure(text=self._t("lbl_ai_apikey"))
        funnel_lbl = self._t("ai_fallback_funnel")
        manual_fb_lbl = self._t("ai_fallback_manual")
        self.ai_fallback_switch.configure(values=[funnel_lbl, manual_fb_lbl])
        self.ai_fallback_switch.set(
            manual_fb_lbl if self._ai_fallback == "manual" else funnel_lbl
        )
        self.btn_toggle_key.configure(
            text=self._t("btn_hide_key") if self._ai_key_visible else self._t("btn_show_key")
        )
        self.btn_save_apikey.configure(text=self._t("btn_save_apikey"))
        self._refresh_ai_key_badge()
        self.lbl_card_ai_preview.configure(text=self._t("card_ai_preview"))
        self.btn_test_ai.configure(
            text=self._t("btn_testing_ai") if self._testing_ai else self._t("btn_test_ai")
        )
        if not self._ai_has_preview_result:
            self._render_ai_preview_text(self._t("ai_preview_hint"))
        self._sync_action_button_states()

    # ---------- TAB BUILDERS ----------

    def _build_farming_tab(self, parent):
        # --- Row A: Two-Column Configuration Grid (Target Loot | Battle Rules) ---
        cfg_grid = ctk.CTkFrame(parent, fg_color="transparent")
        cfg_grid.pack(fill="x", pady=(0, 10))
        cfg_grid.columnconfigure(0, weight=50, uniform="cfg")
        cfg_grid.columnconfigure(1, weight=50, uniform="cfg")

        # Left Card: Target Loot
        loot_card = ctk.CTkFrame(
            cfg_grid, fg_color=C_CARD, corner_radius=10,
            border_width=1, border_color=C_BORDER,
        )
        loot_card.grid(row=0, column=0, sticky="nsew", padx=(0, 5))

        lh = ctk.CTkFrame(loot_card, fg_color="transparent")
        lh.pack(fill="x", padx=14, pady=(10, 8))
        self.lbl_card_loot = ctk.CTkLabel(
            lh, text=self._t("card_target_loot"), font=(FONT, 12, "bold"), text_color=C_TEXT
        )
        self.lbl_card_loot.pack(side="left")

        saved_mode = self.config["Settings"].get("loot_mode", "AND").upper()
        if saved_mode not in LOOT_MODES:
            saved_mode = "AND"
        self.loot_mode_val = ctk.CTkOptionMenu(
            lh, values=LOOT_MODES, width=74, height=26, corner_radius=6,
            dynamic_resizing=False, fg_color=C_INNER, button_color=C_SLATE,
            button_hover_color=C_SLATE_H, text_color=C_TEXT,
            font=(FONT, 11, "bold"),
            command=lambda _: self._on_config_edited(),
        )
        self.loot_mode_val.set(saved_mode)
        self.loot_mode_val.pack(side="right")
        self.lbl_loot_mode = ctk.CTkLabel(
            lh, text=self._t("lbl_mode"), font=(FONT, 10), text_color=C_FAINT
        )
        self.lbl_loot_mode.pack(side="right", padx=(0, 6))

        loot_fields = ctk.CTkFrame(loot_card, fg_color="transparent")
        loot_fields.pack(fill="x", padx=14, pady=(0, 12))
        for col in range(3):
            loot_fields.columnconfigure(col, weight=1, uniform="lf")

        self.ent_gold = self._build_loot_column(loot_fields, 0, GOLD_C, self._t("lbl_gold"), "min_gold", pad_r=6)
        self.ent_elixir = self._build_loot_column(loot_fields, 1, ELIXIR_C, self._t("lbl_elixir"), "min_elixir", pad_l=3, pad_r=3)
        self.ent_dark = self._build_loot_column(loot_fields, 2, DARK_C, self._t("lbl_dark"), "min_dark", pad_l=6)

        # Right Card: Battle Rules
        battle_card = ctk.CTkFrame(
            cfg_grid, fg_color=C_CARD, corner_radius=10,
            border_width=1, border_color=C_BORDER,
        )
        battle_card.grid(row=0, column=1, sticky="nsew", padx=(5, 0))

        bh = ctk.CTkFrame(battle_card, fg_color="transparent")
        bh.pack(fill="x", padx=14, pady=(10, 8))
        self.lbl_card_battle = ctk.CTkLabel(
            bh, text=self._t("card_battle_rules"), font=(FONT, 12, "bold"), text_color=C_TEXT
        )
        self.lbl_card_battle.pack(side="left")

        saved_reload = self.config["Settings"].get("reload_delay", "Auto").strip() or "Auto"
        reload_vals = list(RELOAD_OPTIONS)
        if saved_reload not in reload_vals:
            reload_vals.append(saved_reload)
        self.reload_val = ctk.CTkOptionMenu(
            bh, values=reload_vals, width=74, height=26, corner_radius=6,
            dynamic_resizing=False, fg_color=C_INNER, button_color=C_SLATE,
            button_hover_color=C_SLATE_H, text_color=C_TEXT,
            font=(MONO, 11, "bold"),
            command=lambda _: self._on_config_edited(),
        )
        self.reload_val.set(saved_reload)
        self.reload_val.pack(side="right")
        self._tip_reload = _Tooltip(self.reload_val, self._t("tip_reload"))
        self.lbl_reload = ctk.CTkLabel(
            bh, text=self._t("lbl_reload"), font=(FONT, 10), text_color=C_FAINT
        )
        self.lbl_reload.pack(side="right", padx=(0, 6))

        battle_fields = ctk.CTkFrame(battle_card, fg_color="transparent")
        battle_fields.pack(fill="x", padx=14, pady=(0, 8))
        for col in range(3):
            battle_fields.columnconfigure(col, weight=1, uniform="bf")

        # Col 0: Surrender
        c0 = ctk.CTkFrame(battle_fields, fg_color="transparent")
        c0.grid(row=0, column=0, sticky="ew", padx=(0, 5))
        self.lbl_surrender = ctk.CTkLabel(c0, text=self._t("lbl_surrender"), font=(FONT, 10), text_color=C_MUTED)
        self.lbl_surrender.pack(anchor="w", pady=(0, 4))
        saved_sur = self.config["Settings"].get("surrender", "60s")
        sur_vals = list(SURRENDER_OPTIONS)
        if saved_sur not in sur_vals:
            sur_vals.append(saved_sur)
        self.surrender_val = ctk.CTkOptionMenu(
            c0, values=sur_vals, height=32, corner_radius=7, dynamic_resizing=False,
            fg_color=C_INNER, button_color=C_SLATE, button_hover_color=C_SLATE_H,
            text_color=C_TEXT, font=(MONO, 11, "bold"),
            command=lambda _: self._on_config_edited(),
        )
        self.surrender_val.set(saved_sur)
        self.surrender_val.pack(fill="x")

        # Col 1: Ability
        c1 = ctk.CTkFrame(battle_fields, fg_color="transparent")
        c1.grid(row=0, column=1, sticky="ew", padx=3)
        self.lbl_ability = ctk.CTkLabel(c1, text=self._t("lbl_ability"), font=(FONT, 10), text_color=C_MUTED)
        self.lbl_ability.pack(anchor="w", pady=(0, 4))
        saved_ab = self.config["Settings"].get("ability_delay", "20s")
        ab_vals = list(ABILITY_OPTIONS)
        if saved_ab not in ab_vals:
            ab_vals.append(saved_ab)
        self.ability_val = ctk.CTkOptionMenu(
            c1, values=ab_vals, height=32, corner_radius=7, dynamic_resizing=False,
            fg_color=C_INNER, button_color=C_SLATE, button_hover_color=C_SLATE_H,
            text_color=C_TEXT, font=(MONO, 11, "bold"),
            command=lambda _: self._on_config_edited(),
        )
        self.ability_val.set(saved_ab)
        self.ability_val.pack(fill="x")

        # Col 2: Max Atk
        c2 = ctk.CTkFrame(battle_fields, fg_color="transparent")
        c2.grid(row=0, column=2, sticky="ew", padx=(5, 0))
        self.lbl_max_atk = ctk.CTkLabel(c2, text=self._t("lbl_max_atk"), font=(FONT, 10), text_color=C_MUTED)
        self.lbl_max_atk.pack(anchor="w", pady=(0, 4))
        self.ent_max_atk = ctk.CTkEntry(
            c2, height=32, corner_radius=7, justify="center",
            fg_color=C_INNER, border_width=1, border_color=C_BORDER_CTRL,
            text_color=C_TEXT, font=(MONO, 12, "bold"),
        )
        self.ent_max_atk.insert(0, str(parse_number(self.config["Settings"].get("max_attacks", "0"))))
        self.ent_max_atk.pack(fill="x")
        self.ent_max_atk.bind("<KeyRelease>", lambda _: self._on_numeric_config_edited(self.ent_max_atk))
        self.ent_max_atk.bind("<FocusOut>", lambda _: self._validate_numeric_entry(self.ent_max_atk))

        # Smart Controls Row: Event Reward Mode (left) + Auto Zoom Out toggle (right)
        ctk.CTkFrame(battle_card, height=1, fg_color=C_DIVIDER, corner_radius=0).pack(
            fill="x", padx=14, pady=(0, 8)
        )
        battle_smart = ctk.CTkFrame(battle_card, fg_color="transparent")
        battle_smart.pack(fill="x", padx=14, pady=(0, 10))

        self.lbl_event_reward = ctk.CTkLabel(
            battle_smart, text=self._t("lbl_event_reward"), font=(FONT, 10), text_color=C_MUTED
        )
        self.lbl_event_reward.pack(side="left", padx=(0, 6))
        self._tip_event_reward_lbl = _Tooltip(self.lbl_event_reward, self._t("tip_event_reward"))

        focus_lbl = self._t("reward_mode_focus")
        random_lbl = self._t("reward_mode_random")
        self.reward_mode_switch = ctk.CTkSegmentedButton(
            battle_smart,
            values=[focus_lbl, random_lbl],
            width=112, height=26, corner_radius=6,
            font=(FONT, 10, "bold"),
            fg_color=C_INNER, selected_color=C_SLATE, selected_hover_color=C_SLATE_H,
            unselected_color=C_INNER, unselected_hover_color=C_BG,
            text_color=C_TEXT,
            command=self._on_reward_mode_change,
        )
        self.reward_mode_switch.set(
            random_lbl if self._reward_mode == "Random" else focus_lbl
        )
        self.reward_mode_switch.pack(side="left")
        self._tip_event_reward = _Tooltip(self.reward_mode_switch, self._t("tip_event_reward"))

        self.switch_auto_zoom = ctk.CTkSwitch(
            battle_smart,
            text=self._t("lbl_auto_zoom_out"),
            variable=self.auto_zoom_out_var,
            onvalue=True, offvalue=False,
            switch_width=34, switch_height=18,
            fg_color=C_INNER, progress_color=C_GREEN,
            button_color=C_TEXT, button_hover_color="#FFFFFF",
            text_color=C_TEXT, font=(FONT, 10, "bold"),
            command=self._on_auto_zoom_toggle,
        )
        self.switch_auto_zoom.pack(side="right")
        self._tip_auto_zoom = _Tooltip(self.switch_auto_zoom, self._t("tip_auto_zoom_out"))

        # --- Row C: Unified Telemetry & Console Panel (pack bottom-first so console never clips) ---
        tel_card = ctk.CTkFrame(
            parent, fg_color=C_CARD, corner_radius=10,
            border_width=1, border_color=C_BORDER,
        )
        tel_card.pack(fill="x", side="bottom")

        tb = ctk.CTkFrame(tel_card, fg_color="transparent")
        tb.pack(fill="x", padx=12, pady=(8, 6))

        self.state_pill = ctk.CTkLabel(
            tb, text=f" {state_label(self.lang, 'IDLE')} ", font=(MONO, 10, "bold"),
            fg_color=C_INNER, text_color=C_MUTED, corner_radius=6,
            height=24, padx=8,
        )
        self.state_pill.pack(side="left", padx=(0, 12))

        self.lbl_stat_atk = ctk.CTkLabel(tb, text=self._t("stat_atk", n=0), font=(MONO, 11, "bold"), text_color=C_TEXT)
        self.lbl_stat_atk.pack(side="left", padx=(0, 10))
        self.lbl_stat_skip = ctk.CTkLabel(tb, text=self._t("stat_skip", n=0), font=(MONO, 11), text_color=C_MUTED)
        self.lbl_stat_skip.pack(side="left", padx=(0, 10))

        ctk.CTkFrame(tb, width=1, height=14, fg_color=C_BORDER).pack(side="left", padx=(0, 10))

        self.lbl_stat_gold = ctk.CTkLabel(tb, text="G 0", font=(MONO, 11, "bold"), text_color=GOLD_C)
        self.lbl_stat_gold.pack(side="left", padx=(0, 10))
        self.lbl_stat_elixir = ctk.CTkLabel(tb, text="E 0", font=(MONO, 11, "bold"), text_color=ELIXIR_C)
        self.lbl_stat_elixir.pack(side="left", padx=(0, 10))
        self.lbl_stat_dark = ctk.CTkLabel(tb, text="D 0", font=(MONO, 11, "bold"), text_color=DARK_C)
        self.lbl_stat_dark.pack(side="left")

        self.btn_clear_console = ctk.CTkButton(
            tb, text=self._t("btn_clear"), width=66, height=24, corner_radius=6,
            fg_color="transparent", hover_color=C_SLATE, border_width=1,
            border_color=C_BORDER_CTRL, text_color=C_MUTED, font=(FONT, 10),
            command=self.clear_console,
        )
        self.btn_clear_console.pack(side="right")

        self.btn_reset_stats = ctk.CTkButton(
            tb, text="↺", width=26, height=24, corner_radius=6,
            fg_color="transparent", hover_color=C_SLATE, border_width=1,
            border_color=C_BORDER_CTRL, text_color=C_MUTED, font=(FONT, 12),
            command=self.reset_stats,
        )
        self.btn_reset_stats.pack(side="right", padx=(0, 6))
        self._tip_reset_stats = _Tooltip(self.btn_reset_stats, self._t("tip_reset_stats"))

        self.lbl_timer = ctk.CTkLabel(
            tb, text="00:00:00", font=(MONO, 11, "bold"), text_color=C_MUTED
        )
        self.lbl_timer.pack(side="right", padx=(0, 10))

        ctk.CTkFrame(tel_card, height=1, fg_color=C_DIVIDER, corner_radius=0).pack(fill="x")

        self.console = ctk.CTkTextbox(
            tel_card, height=96, fg_color=C_CONSOLE, corner_radius=6,
            text_color="#9CE3A8", font=(MONO, 11), border_width=0,
            wrap="word", state="disabled",
        )
        self.console.pack(padx=10, pady=(6, 10), fill="x")

        # --- Row B: Army Slots Card (Primary Focus, fills remaining space) ---
        slots_card = ctk.CTkFrame(
            parent, fg_color=C_CARD, corner_radius=10,
            border_width=1, border_color=C_BORDER,
        )
        slots_card.pack(fill="both", expand=True, pady=(0, 10))

        sh = ctk.CTkFrame(slots_card, fg_color="transparent")
        sh.pack(fill="x", padx=14, pady=(10, 6))

        self.lbl_card_slots = ctk.CTkLabel(
            sh, text=self._t("card_army_slots"), font=(FONT, 12, "bold"), text_color=C_TEXT
        )
        self.lbl_card_slots.pack(side="left")
        self.lbl_slot_count = ctk.CTkLabel(
            sh, text=f"0 / {self._effective_slot_limit()}", font=(MONO, 10, "bold"),
            fg_color=C_INNER, text_color=C_MUTED, corner_radius=5, height=22, padx=7,
        )
        self.lbl_slot_count.pack(side="left", padx=(8, 0))

        # Right side of header: Profile controls + Add Slot
        self.btn_add_slot = ctk.CTkButton(
            sh, text=self._t("btn_add_slot"), width=72, height=28, corner_radius=7,
            fg_color=C_ACC_BG, hover_color=C_SLATE, border_width=1,
            border_color=C_ACCENT, text_color=C_ACCENT, font=(FONT, 11, "bold"),
            command=self.add_new_slot,
        )
        self.btn_add_slot.pack(side="right")

        ctk.CTkFrame(sh, width=1, height=18, fg_color=C_BORDER).pack(side="right", padx=10)

        self.btn_del_profile = ctk.CTkButton(
            sh, text="✕", width=28, height=28, corner_radius=7,
            fg_color="transparent", hover_color=C_RED_BG, border_width=1,
            border_color=C_BORDER_CTRL, text_color=C_MUTED, text_color_disabled=C_FAINT,
            font=(FONT, 11), state="disabled", command=self.delete_profile,
        )
        self.btn_del_profile.pack(side="right")
        self._tip_del_profile = _Tooltip(self.btn_del_profile, self._t("tip_del_profile"))

        self.btn_save_profile = ctk.CTkButton(
            sh, text=self._t("btn_save_profile"), width=62, height=28, corner_radius=7,
            fg_color=C_INNER, hover_color=C_SLATE, border_width=1,
            border_color=C_BORDER_CTRL, text_color=C_MUTED, font=(FONT, 11),
            command=self.save_profile,
        )
        self.btn_save_profile.pack(side="right", padx=(6, 4))
        self.profile_menu = ctk.CTkOptionMenu(
            sh, values=[self._profile_placeholder()], width=148, height=28, corner_radius=7,
            command=self.load_profile, dynamic_resizing=False,
            fg_color=C_INNER, button_color=C_SLATE, button_hover_color=C_SLATE_H,
            text_color=C_TEXT, font=(FONT, 11), anchor="w",
        )
        self.profile_menu.pack(side="right")
        self.lbl_profile = ctk.CTkLabel(
            sh, text=self._t("lbl_profile"), font=(FONT, 10), text_color=C_FAINT
        )
        self.lbl_profile.pack(side="right", padx=(0, 6))

        # Table Column Header Strip (aligned with [grip] [S1] [UNIT] [QTY] [PATTERN] [DELAY] [▲] [▼] [✕])
        cols = ctk.CTkFrame(slots_card, fg_color="transparent")
        cols.pack(fill="x", padx=(26, 36), pady=(2, 2))
        self.lbl_col_slot = ctk.CTkLabel(cols, text=self._t("col_slot"), width=32, anchor="center", font=(FONT, 9, "bold"), text_color=C_FAINT)
        self.lbl_col_slot.pack(side="left", padx=(22, 6))
        self.lbl_col_unit = ctk.CTkLabel(cols, text=self._t("col_unit"), width=96, anchor="w", font=(FONT, 9, "bold"), text_color=C_FAINT)
        self.lbl_col_unit.pack(side="left", padx=(2, 0))
        self.lbl_col_qty = ctk.CTkLabel(cols, text=self._t("col_qty"), width=48, anchor="center", font=(FONT, 9, "bold"), text_color=C_FAINT)
        self.lbl_col_qty.pack(side="left", padx=3)
        self.lbl_col_pattern = ctk.CTkLabel(cols, text=self._t("col_pattern"), anchor="w", font=(FONT, 9, "bold"), text_color=C_FAINT)
        self.lbl_col_pattern.pack(side="left", padx=(5, 2), expand=True, fill="x")
        self.lbl_col_delay = ctk.CTkLabel(cols, text=self._t("col_delay"), width=62, anchor="center", font=(FONT, 9, "bold"), text_color=C_FAINT)
        self.lbl_col_delay.pack(side="right", padx=(2, 92))

        self.slot_container = ctk.CTkScrollableFrame(
            slots_card, height=120, fg_color=C_BG, corner_radius=8,
            border_width=1, border_color=C_DIVIDER,
        )
        self.slot_container.pack(padx=14, pady=(0, 12), fill="both", expand=True)

        # Actionable empty state (shown when 0 slots exist, antislop R-27)
        self._empty_slots_frame = ctk.CTkFrame(self.slot_container, fg_color="transparent")
        self.lbl_empty_title = ctk.CTkLabel(
            self._empty_slots_frame,
            text=self._t("empty_slots_title"),
            font=(FONT, 12, "bold"), text_color=C_MUTED,
        )
        self.lbl_empty_title.pack(pady=(26, 4))
        self.lbl_empty_sub = ctk.CTkLabel(
            self._empty_slots_frame,
            text=self._t("empty_slots_sub"),
            font=(FONT, 11), text_color=C_FAINT,
        )
        self.lbl_empty_sub.pack(pady=(0, 12))
        self.btn_add_first_slot = ctk.CTkButton(
            self._empty_slots_frame, text=self._t("btn_add_first_slot"), width=176, height=32,
            corner_radius=7, fg_color=C_ACC_BG, hover_color=C_SLATE,
            border_width=1, border_color=C_ACCENT, text_color=C_ACCENT,
            font=(FONT, 11, "bold"), command=self.add_new_slot,
        )
        self.btn_add_first_slot.pack(pady=(0, 20))

    def _build_loot_column(self, parent, col, dot_color, label, cfg_key, pad_l=0, pad_r=0):
        cell = ctk.CTkFrame(parent, fg_color="transparent")
        cell.grid(row=0, column=col, sticky="ew", padx=(pad_l, pad_r))

        lbl_row = ctk.CTkFrame(cell, fg_color="transparent")
        lbl_row.pack(fill="x", pady=(0, 4))
        ctk.CTkLabel(lbl_row, text="●", font=(FONT, 8), text_color=dot_color).pack(side="left", padx=(0, 4))
        ctk.CTkLabel(lbl_row, text=label, font=(FONT, 10), text_color=C_MUTED).pack(side="left")

        ent = ctk.CTkEntry(
            cell, height=32, corner_radius=7, justify="left",
            fg_color=C_INNER, border_width=1, border_color=C_BORDER_CTRL,
            text_color=C_TEXT, font=(MONO, 12, "bold"),
        )
        ent.pack(fill="x")
        ent.insert(0, str(self.config["Loot"].get(cfg_key, "0")))
        ent.bind("<KeyRelease>", lambda _, e=ent: self._on_numeric_config_edited(e))
        ent.bind("<FocusOut>", lambda _, e=ent: self._validate_numeric_entry(e))
        return ent

    def _build_recorder_tab(self, parent):
        # Card 1: Rekam Koordinat Baru
        rec = ctk.CTkFrame(
            parent, fg_color=C_CARD, corner_radius=10,
            border_width=1, border_color=C_BORDER,
        )
        rec.pack(fill="both", expand=True, pady=(0, 10))

        rh = ctk.CTkFrame(rec, fg_color="transparent")
        rh.pack(fill="x", padx=16, pady=(14, 10))
        self.lbl_card_recorder = ctk.CTkLabel(
            rh, text=self._t("card_recorder"), font=(FONT, 13, "bold"), text_color=C_TEXT
        )
        self.lbl_card_recorder.pack(side="left")

        self.seg_category = ctk.CTkSegmentedButton(
            rh, values=["Troops", "Hero", "Spells"], height=28, corner_radius=7,
            font=(FONT, 11, "bold"),
            fg_color=C_INNER, selected_color=C_SLATE, selected_hover_color=C_SLATE_H,
            unselected_color=C_INNER, unselected_hover_color=C_BG,
            text_color=C_TEXT, command=self.switch_category,
        )
        self.seg_category.set("Troops")
        self.seg_category.pack(side="right")

        act = ctk.CTkFrame(rec, fg_color="transparent")
        act.pack(fill="x", padx=16, pady=(0, 10))

        self.btn_record_pts = ctk.CTkButton(
            act, text=self._t("btn_record_points"), height=36, corner_radius=8,
            fg_color=C_ACCENT, hover_color=C_ACC_HOV, text_color=C_ACC_TXT,
            font=(FONT, 12, "bold"), command=self.trigger_popup,
        )
        self.btn_record_pts.pack(side="left", fill="x", expand=True)

        self.lbl_pt_count = ctk.CTkLabel(
            act, text=self._t("lbl_pts_count", n=0), font=(MONO, 11, "bold"),
            fg_color=C_INNER, text_color=C_MUTED, corner_radius=6,
            height=30, width=76,
        )
        self.lbl_pt_count.pack(side="left", padx=10)

        self.btn_reset_rec = ctk.CTkButton(
            act, text=self._t("btn_reset"), width=68, height=36, corner_radius=8,
            fg_color="transparent", hover_color=C_SLATE, border_width=1,
            border_color=C_BORDER_CTRL, text_color=C_MUTED, font=(FONT, 11),
            command=self.reset_record,
        )
        self.btn_reset_rec.pack(side="left")

        self.btn_save_pattern = ctk.CTkButton(
            act, text=self._t("btn_save_pattern"), width=128, height=36, corner_radius=8,
            fg_color=C_GREEN, hover_color=C_GREEN_H, text_color="#FFFFFF",
            font=(FONT, 11, "bold"), command=self.save_record,
        )
        self.btn_save_pattern.pack(side="left", padx=(8, 0))

        self.preview_box = ctk.CTkTextbox(
            rec, height=175, font=(MONO, 11), fg_color=C_CONSOLE,
            corner_radius=8, text_color="#A8C0D6",
            border_width=1, border_color=C_DIVIDER, state="disabled",
        )
        self.preview_box.pack(padx=16, pady=(0, 14), fill="both", expand=True)

        # Card 2: Saved Patterns
        saved = ctk.CTkFrame(
            parent, fg_color=C_CARD, corner_radius=10,
            border_width=1, border_color=C_BORDER,
        )
        saved.pack(fill="x")

        svh = ctk.CTkFrame(saved, fg_color="transparent")
        svh.pack(fill="x", padx=16, pady=(12, 8))
        self.lbl_card_saved = ctk.CTkLabel(
            svh, text=self._t("card_saved_patterns"), font=(FONT, 12, "bold"), text_color=C_TEXT
        )
        self.lbl_card_saved.pack(side="left")
        self.lbl_saved_count = ctk.CTkLabel(
            svh, text=self._t("lbl_files_count", n=0), font=(MONO, 10),
            fg_color=C_INNER, text_color=C_MUTED, corner_radius=5, height=20, padx=7,
        )
        self.lbl_saved_count.pack(side="left", padx=(8, 0))

        bar = ctk.CTkFrame(saved, fg_color="transparent")
        bar.pack(fill="x", padx=16, pady=(0, 8))
        self.pattern_menu = ctk.CTkOptionMenu(
            bar, values=["Default"], height=32, corner_radius=7, dynamic_resizing=False,
            fg_color=C_INNER, button_color=C_SLATE, button_hover_color=C_SLATE_H,
            text_color=C_TEXT, font=(FONT, 12), anchor="w",
            command=self.on_pattern_change,
        )
        self.pattern_menu.pack(side="left", fill="x", expand=True)

        self.btn_del_pattern = ctk.CTkButton(
            bar, text=self._t("btn_delete_pattern"), width=116, height=32, corner_radius=7,
            fg_color="transparent", hover_color=C_RED_BG, border_width=1,
            border_color=C_BORDER_CTRL, text_color=C_RED_TXT, text_color_disabled=C_FAINT,
            font=(FONT, 11), state="disabled", command=self.delete_strategy_file,
        )
        self.btn_del_pattern.pack(side="left", padx=(8, 0))

        self.lbl_saved_preview = ctk.CTkLabel(
            saved, text=self._t("saved_preview_hint"),
            font=(MONO, 10), text_color=C_FAINT, anchor="w",
        )
        self.lbl_saved_preview.pack(fill="x", padx=16, pady=(0, 12))

    def _build_ai_tab(self, parent):
        # Card 1: Vision LLM Configuration
        cfg = ctk.CTkFrame(
            parent, fg_color=C_CARD, corner_radius=10,
            border_width=1, border_color=C_BORDER,
        )
        cfg.pack(fill="x", pady=(0, 10))

        ch = ctk.CTkFrame(cfg, fg_color="transparent")
        ch.pack(fill="x", padx=16, pady=(12, 8))
        self.lbl_card_ai_config = ctk.CTkLabel(
            ch, text=self._t("card_ai_config"), font=(FONT, 13, "bold"), text_color=C_TEXT
        )
        self.lbl_card_ai_config.pack(side="left")

        self.lbl_ai_key_badge = ctk.CTkLabel(
            ch, text=self._t("ai_key_empty_badge"), font=(MONO, 10, "bold"),
            fg_color=C_INNER, text_color=C_MUTED, corner_radius=6,
            height=24, padx=9,
        )
        self.lbl_ai_key_badge.pack(side="right")

        # Row 1: Provider | Model | Fallback
        row1 = ctk.CTkFrame(cfg, fg_color="transparent")
        row1.pack(fill="x", padx=16, pady=(0, 8))
        row1.columnconfigure(0, weight=24, uniform="ai_r1")
        row1.columnconfigure(1, weight=42, uniform="ai_r1")
        row1.columnconfigure(2, weight=34, uniform="ai_r1")

        # Col 0: Provider
        p_col = ctk.CTkFrame(row1, fg_color="transparent")
        p_col.grid(row=0, column=0, sticky="ew", padx=(0, 6))
        self.lbl_ai_provider = ctk.CTkLabel(
            p_col, text=self._t("lbl_ai_provider"), font=(FONT, 10), text_color=C_MUTED
        )
        self.lbl_ai_provider.pack(anchor="w", pady=(0, 4))
        provider_vals = [AI_PROVIDER_LABELS.get(p, p.title()) for p in AI_PROVIDERS]
        self.ai_provider_menu = ctk.CTkOptionMenu(
            p_col, values=provider_vals, height=32, corner_radius=7, dynamic_resizing=False,
            fg_color=C_INNER, button_color=C_SLATE, button_hover_color=C_SLATE_H,
            text_color=C_TEXT, font=(FONT, 11, "bold"), anchor="w",
            command=self.on_ai_provider_change,
        )
        self.ai_provider_menu.set(AI_PROVIDER_LABELS.get(self._ai_provider, "Gemini"))
        self.ai_provider_menu.pack(fill="x")

        # Col 1: Model
        m_col = ctk.CTkFrame(row1, fg_color="transparent")
        m_col.grid(row=0, column=1, sticky="ew", padx=3)
        self.lbl_ai_model = ctk.CTkLabel(
            m_col, text=self._t("lbl_ai_model"), font=(FONT, 10), text_color=C_MUTED
        )
        self.lbl_ai_model.pack(anchor="w", pady=(0, 4))
        self.ent_ai_model = ctk.CTkEntry(
            m_col, height=32, corner_radius=7,
            fg_color=C_INNER, border_width=1, border_color=C_BORDER_CTRL,
            text_color=C_TEXT, font=(MONO, 11),
        )
        self.ent_ai_model.insert(0, self._ai_model_init)
        self.ent_ai_model.pack(fill="x")
        self.ent_ai_model.bind("<KeyRelease>", lambda _: self._on_config_edited())
        self.ent_ai_model.bind("<FocusOut>", lambda _: self._on_config_edited())

        # Col 2: Fallback
        fb_col = ctk.CTkFrame(row1, fg_color="transparent")
        fb_col.grid(row=0, column=2, sticky="ew", padx=(6, 0))
        self.lbl_ai_fallback = ctk.CTkLabel(
            fb_col, text=self._t("lbl_ai_fallback"), font=(FONT, 10), text_color=C_MUTED
        )
        self.lbl_ai_fallback.pack(anchor="w", pady=(0, 4))
        funnel_lbl = self._t("ai_fallback_funnel")
        manual_fb_lbl = self._t("ai_fallback_manual")
        self.ai_fallback_switch = ctk.CTkSegmentedButton(
            fb_col,
            values=[funnel_lbl, manual_fb_lbl],
            height=32, corner_radius=7, font=(FONT, 10, "bold"),
            fg_color=C_INNER, selected_color=C_SLATE, selected_hover_color=C_SLATE_H,
            unselected_color=C_INNER, unselected_hover_color=C_BG,
            text_color=C_TEXT,
            command=self._on_ai_fallback_change,
        )
        self.ai_fallback_switch.set(
            manual_fb_lbl if self._ai_fallback == "manual" else funnel_lbl
        )
        self.ai_fallback_switch.pack(fill="x")

        # Row 2: Optional Endpoint URL
        row2 = ctk.CTkFrame(cfg, fg_color="transparent")
        row2.pack(fill="x", padx=16, pady=(0, 8))
        self.lbl_ai_endpoint = ctk.CTkLabel(
            row2, text=self._t("lbl_ai_endpoint"), font=(FONT, 10), text_color=C_MUTED
        )
        self.lbl_ai_endpoint.pack(anchor="w", pady=(0, 4))
        self.ent_ai_endpoint = ctk.CTkEntry(
            row2, height=32, corner_radius=7,
            fg_color=C_INNER, border_width=1, border_color=C_BORDER_CTRL,
            text_color=C_TEXT, font=(MONO, 11),
            placeholder_text="https://openrouter.ai/api/v1/chat/completions",
            placeholder_text_color=C_FAINT,
        )
        if self._ai_endpoint_init:
            self.ent_ai_endpoint.insert(0, self._ai_endpoint_init)
        self.ent_ai_endpoint.pack(fill="x")
        self.ent_ai_endpoint.bind("<KeyRelease>", lambda _: self._on_config_edited())
        self.ent_ai_endpoint.bind("<FocusOut>", lambda _: self._on_config_edited())

        # Row 3: API Key (masked, stored ONLY in git-ignored ai_secrets.json)
        row3 = ctk.CTkFrame(cfg, fg_color="transparent")
        row3.pack(fill="x", padx=16, pady=(0, 12))
        self.lbl_ai_apikey = ctk.CTkLabel(
            row3, text=self._t("lbl_ai_apikey"), font=(FONT, 10), text_color=C_MUTED
        )
        self.lbl_ai_apikey.pack(anchor="w", pady=(0, 4))

        key_bar = ctk.CTkFrame(row3, fg_color="transparent")
        key_bar.pack(fill="x")
        self.ent_ai_apikey = ctk.CTkEntry(
            key_bar, height=32, corner_radius=7, show="•",
            fg_color=C_INNER, border_width=1, border_color=C_BORDER_CTRL,
            text_color=C_TEXT, font=(MONO, 11),
        )
        self.ent_ai_apikey.pack(side="left", fill="x", expand=True)

        self.btn_toggle_key = ctk.CTkButton(
            key_bar, text=self._t("btn_show_key"), width=66, height=32, corner_radius=7,
            fg_color=C_INNER, hover_color=C_SLATE, border_width=1,
            border_color=C_BORDER_CTRL, text_color=C_MUTED, font=(FONT, 11),
            command=self.toggle_ai_key_visibility,
        )
        self.btn_toggle_key.pack(side="left", padx=(6, 0))

        self.btn_save_apikey = ctk.CTkButton(
            key_bar, text=self._t("btn_save_apikey"), width=102, height=32, corner_radius=7,
            fg_color=C_GREEN, hover_color=C_GREEN_H, text_color="#FFFFFF",
            font=(FONT, 11, "bold"), command=self.save_ai_api_key,
        )
        self.btn_save_apikey.pack(side="left", padx=(6, 0))

        self._sync_ai_endpoint_state()
        self._load_ai_api_key_for_provider(self._ai_provider)

        # Card 2: Base Analysis & Battle Timeline Preview
        prev = ctk.CTkFrame(
            parent, fg_color=C_CARD, corner_radius=10,
            border_width=1, border_color=C_BORDER,
        )
        prev.pack(fill="both", expand=True)

        ph = ctk.CTkFrame(prev, fg_color="transparent")
        ph.pack(fill="x", padx=16, pady=(12, 8))
        self.lbl_card_ai_preview = ctk.CTkLabel(
            ph, text=self._t("card_ai_preview"), font=(FONT, 12, "bold"), text_color=C_TEXT
        )
        self.lbl_card_ai_preview.pack(side="left")

        self.btn_test_ai = ctk.CTkButton(
            ph, text=self._t("btn_test_ai"), width=148, height=32, corner_radius=7,
            fg_color=C_ACCENT, hover_color=C_ACC_HOV, text_color=C_ACC_TXT,
            font=(FONT, 11, "bold"), command=self.test_ai_analysis,
        )
        self.btn_test_ai.pack(side="right")

        self.ai_preview_box = ctk.CTkTextbox(
            prev, height=150, font=(MONO, 11), fg_color=C_CONSOLE,
            corner_radius=8, text_color="#A8C0D6",
            border_width=1, border_color=C_DIVIDER, wrap="word", state="disabled",
        )
        self.ai_preview_box.pack(padx=16, pady=(0, 14), fill="both", expand=True)
        self._render_ai_preview_text(self._t("ai_preview_hint"))

    def _resolve_tab_key(self, tab_name: str) -> str:
        low = str(tab_name or "").strip().lower()
        if low in ("recorder", "pattern recorder", "rekam pola"):
            return "recorder"
        if low in ("ai", "ai strategist", "strategist"):
            return "ai"
        return "farming"

    def _select_tab(self, tab_name: str):
        key = self._resolve_tab_key(tab_name)
        label_map = {
            "farming": self._t("tab_farming"),
            "recorder": self._t("tab_recorder"),
            "ai": self._t("tab_ai"),
        }
        self.main_tabs.set(label_map.get(key, self._t("tab_farming")))
        self.switch_main_tab(key)

    def switch_main_tab(self, tab_name: str):
        key = self._resolve_tab_key(tab_name)
        self._active_tab_key = key
        for tkey, frame in (
            ("farming", self.tab_farming),
            ("recorder", self.tab_recorder),
            ("ai", self.tab_ai),
        ):
            if tkey != key:
                frame.pack_forget()
        if key == "recorder":
            self.tab_recorder.pack(fill="both", expand=True)
            self._update_saved_pattern_preview()
        elif key == "ai":
            self.tab_ai.pack(fill="both", expand=True)
            self._refresh_ai_key_badge()
        else:
            self.tab_farming.pack(fill="both", expand=True)

    # ---------- ATTACK MODE & AI STRATEGIST ----------

    def on_attack_mode_change(self, selected_label: str):
        new_mode = _normalize_attack_mode(selected_label)
        changed = new_mode != self._attack_mode
        self._attack_mode = new_mode
        try:
            self.attack_mode_switch.set(
                self._t("mode_auto_ai") if new_mode == "auto_ai" else self._t("mode_manual")
            )
        except (AttributeError, tk.TclError):
            pass
        self._sync_attack_mode_style()
        self._apply_attack_mode_to_slots()
        self._on_config_edited()
        if changed and self._ui_ready:
            mode_disp = self._t("mode_auto_ai") if new_mode == "auto_ai" else self._t("mode_manual")
            self.log(self._t("log_ai_mode_changed", mode=mode_disp))

    def _sync_attack_mode_style(self):
        is_ai = self._attack_mode == "auto_ai"
        try:
            self.attack_mode_wrap.configure(border_color=C_CYAN if is_ai else C_BORDER)
            self.attack_mode_switch.configure(
                selected_color=C_AI_ACTIVE if is_ai else C_SLATE,
                selected_hover_color=C_AI_ACT_H if is_ai else C_SLATE_H,
            )
        except (AttributeError, tk.TclError):
            pass

    def _apply_attack_mode_to_slots(self):
        is_ai = self._attack_mode == "auto_ai"
        try:
            self.lbl_col_pattern.configure(
                text=self._t("col_ai_unit") if is_ai else self._t("col_pattern")
            )
        except (AttributeError, tk.TclError):
            pass
        for f in self.troop_slots:
            if not hasattr(f, "opt_ai_unit"):
                continue
            try:
                if is_ai:
                    f.opt_pat.pack_forget()
                    f.opt_ai_unit.pack(
                        after=f.ent_qty, side="left", padx=3, pady=5, expand=True, fill="x"
                    )
                else:
                    f.opt_ai_unit.pack_forget()
                    f.opt_pat.pack(
                        after=f.ent_qty, side="left", padx=3, pady=5, expand=True, fill="x"
                    )
            except tk.TclError:
                pass
            self._sync_slot_hero_eq_button(f)
            self._validate_slot_pattern_style(f, warn_missing=False)

    def on_ai_provider_change(self, selected_label: str):
        new_provider = _normalize_ai_provider(selected_label)
        cur_model = (self.ent_ai_model.get() or "").strip()
        default_vals = set(DEFAULT_AI_MODELS.values())
        self._ai_provider = new_provider
        if not cur_model or cur_model in default_vals:
            new_default = DEFAULT_AI_MODELS.get(new_provider, "gemini-3.5-flash-lite")
            self.ent_ai_model.delete(0, "end")
            self.ent_ai_model.insert(0, new_default)
        self._sync_ai_endpoint_state()
        self._load_ai_api_key_for_provider(new_provider)
        self._on_config_edited()

    def _on_ai_fallback_change(self, selected_label: str):
        self._ai_fallback = _normalize_ai_fallback(selected_label)
        self._on_config_edited()

    def _sync_ai_endpoint_state(self):
        use_endpoint = self._ai_provider in ("custom", "openrouter")
        try:
            self.ent_ai_endpoint.configure(
                state="normal" if use_endpoint else "disabled",
                text_color=C_TEXT if use_endpoint else C_FAINT,
                border_color=C_BORDER_CTRL if use_endpoint else C_BORDER,
            )
        except (AttributeError, tk.TclError):
            pass

    def _load_ai_api_key_for_provider(self, provider: str):
        try:
            existing = get_api_key(provider) or ""
        except Exception:
            existing = ""
        try:
            self.ent_ai_apikey.delete(0, "end")
            if existing:
                self.ent_ai_apikey.insert(0, existing)
        except (AttributeError, tk.TclError):
            pass
        self._refresh_ai_key_badge()

    def _refresh_ai_key_badge(self):
        try:
            saved = bool((get_api_key(self._ai_provider) or "").strip())
        except Exception:
            saved = False
        try:
            if saved:
                self.lbl_ai_key_badge.configure(
                    text=self._t("ai_key_saved_badge"),
                    fg_color=C_GREEN_BG,
                    text_color=C_GREEN_TXT,
                )
            else:
                self.lbl_ai_key_badge.configure(
                    text=self._t("ai_key_empty_badge"),
                    fg_color=C_INNER,
                    text_color=C_MUTED,
                )
        except (AttributeError, tk.TclError):
            pass

    def toggle_ai_key_visibility(self):
        self._ai_key_visible = not self._ai_key_visible
        try:
            self.ent_ai_apikey.configure(show="" if self._ai_key_visible else "•")
            self.btn_toggle_key.configure(
                text=self._t("btn_hide_key") if self._ai_key_visible else self._t("btn_show_key")
            )
        except (AttributeError, tk.TclError):
            pass

    def save_ai_api_key(self):
        key = (self.ent_ai_apikey.get() or "").strip()
        try:
            set_api_key(self._ai_provider, key)
        except Exception as exc:
            self.log(self._t("log_ai_test_err", err=exc))
            return
        self._refresh_ai_key_badge()
        prov_lbl = AI_PROVIDER_LABELS.get(self._ai_provider, self._ai_provider)
        self.log(self._t("log_ai_key_saved", provider=prov_lbl))

    def _get_ai_model_value(self) -> str:
        try:
            raw = (self.ent_ai_model.get() or "").strip()
            if raw:
                return raw
        except (AttributeError, tk.TclError):
            pass
        return DEFAULT_AI_MODELS.get(self._ai_provider, "gemini-3.5-flash-lite")

    def _get_ai_endpoint_value(self) -> str:
        try:
            return (self.ent_ai_endpoint.get() or "").strip()
        except (AttributeError, tk.TclError):
            return ""

    def _render_ai_preview_text(self, text: str):
        try:
            self.ai_preview_box.configure(state="normal")
            self.ai_preview_box.delete("1.0", "end")
            self.ai_preview_box.insert("end", text)
            self.ai_preview_box.configure(state="disabled")
        except (AttributeError, tk.TclError):
            pass

    def _format_ai_plan_summary(self, plan: dict, elapsed_ms: float) -> str:
        source = plan.get("source", "unknown")
        side = plan.get("attack_side", "?")
        analysis = plan.get("analysis", "")
        sel_pts = ", ".join(plan.get("selected_points", []) or []) or "-"
        timeline = plan.get("timeline", []) or []
        lines = [
            f"Source: {source}  |  Side: {side}  |  Steps: {len(timeline)}  |  {elapsed_ms:.0f}ms",
            f"Selected Points: {sel_pts}",
        ]
        archetype = str(plan.get("archetype") or "").strip()
        if archetype:
            lines.append(f"Archetype: {archetype}")
        tactical_call = str(plan.get("tactical_call") or "").replace("\u2014", "-").strip()
        if tactical_call:
            lines.append(f"The Call: {tactical_call}")
        base_struct = plan.get("base_structure")
        if isinstance(base_struct, dict) and base_struct.get("layout_label"):
            th_pos = str(base_struct.get("th_position", "unknown"))
            th_side = str(base_struct.get("th_side", "?"))
            bomb_lbl = "YES" if base_struct.get("th_bomb_risk") else "NO"
            lines.append(
                f"Base Structure: {base_struct['layout_label']} | TH={th_pos}({th_side}) | GigaBomb={bomb_lbl}"
            )
        scanned_army = plan.get("scanned_army")
        if scanned_army:
            try:
                from army_scanner import format_scanned_army_summary

                scan_line = str(format_scanned_army_summary(scanned_army) or "").strip()
                if scan_line:
                    lines.append(f"Scanned Army: {scan_line}")
            except Exception:
                pass
            if isinstance(scanned_army, (list, tuple)):
                eq_hints = []
                for entry in scanned_army:
                    if not isinstance(entry, dict):
                        continue
                    raw_eq = entry.get("equipment")
                    if isinstance(raw_eq, (list, tuple)):
                        clean_eq = [
                            str(e).replace("\u2014", "-").strip()
                            for e in raw_eq
                            if str(e or "").strip()
                        ][:2]
                        if clean_eq:
                            u_lbl = str(
                                entry.get("unit") or f"S{entry.get('slot', '?')}"
                            ).replace("\u2014", "-").strip()
                            eq_hints.append(f"{u_lbl}[{'+'.join(clean_eq)}]")
                if eq_hints:
                    lines.append("Hero Equipment: " + ", ".join(eq_hints))
        base_map = plan.get("base_map")
        red_stats = base_map.get("red_area_stats") if isinstance(base_map, dict) else None
        if isinstance(red_stats, dict):
            safe_cnt = red_stats.get("safe_outer_count", 0)
            adj_pts = [
                str(p).strip()
                for p in (red_stats.get("adjusted_points") or [])
                if str(p).strip()
            ]
            red_line = f"Red-Area Safe: {safe_cnt}/16 pts"
            if adj_pts:
                red_line += f" (pushed: {','.join(adj_pts)})"
            lines.append(red_line)
        yolo_dets = base_map.get("yolo_detections") if isinstance(base_map, dict) else None
        if yolo_dets:
            try:
                from yolo_detector import format_yolo_gui_summary

                yline = format_yolo_gui_summary(yolo_dets)
                if yline:
                    lines.append(yline)
            except Exception:
                pass
        geo = str(plan.get("geometry_summary") or "").replace("\u2014", "-").strip()
        if geo:
            lines.append(f"Geometry: {geo}")
        threats = plan.get("threats")
        if isinstance(threats, dict) and threats:
            threat_parts = []
            for key, label in (
                ("town_hall", "TH"),
                ("monolith", "Monolith"),
                ("air_defenses", "AD"),
                ("infernos", "Inferno"),
                ("scattershots", "Scatter"),
                ("eagle", "Eagle"),
                ("air_sweepers", "Sweeper"),
            ):
                val = threats.get(key)
                if isinstance(val, (list, tuple)):
                    clean = [str(x).strip() for x in val if str(x).strip()]
                    if clean:
                        threat_parts.append(f"{label}={','.join(clean)}")
                elif val is not None and str(val).strip():
                    threat_parts.append(f"{label}={str(val).strip()}")
            if threat_parts:
                lines.append("Threats: " + " | ".join(threat_parts))
        if analysis:
            lines.append(f"Plan: {analysis}")
        err = plan.get("error", "")
        if err:
            lines.append(f"Note: {err}")
        lines.append("-" * 68)
        for idx, step in enumerate(timeline, start=1):
            t_val = step.get("t", 0.0)
            slot = step.get("slot", "?")
            act = step.get("action", "deploy")
            pts = ",".join(step.get("points", []) or []) or "-"
            qty = step.get("qty", 1)
            note = step.get("note", "")
            lines.append(f" {idx:2d}. t={t_val:4.1f}s | S{slot} | {act:<9} | qty={qty:<2} | pts=[{pts}] | {note}")
        return "\n".join(lines)

    def test_ai_analysis(self):
        """Run AI base analysis in background thread (ADB live screenshot or local temp_screen.png)."""
        if self._testing_ai:
            return
        self._testing_ai = True
        try:
            self.btn_test_ai.configure(state="disabled", text=self._t("btn_testing_ai"))
        except (AttributeError, tk.TclError):
            pass

        settings = self.get_current_settings()
        slots = []
        for f in self.troop_slots:
            s_entry = {
                "type": f.opt_type.get(),
                "qty": f.ent_qty.get(),
                "pattern": f.opt_pat.get(),
                "interval": f.interval_var.get(),
                "ai_unit": f.opt_ai_unit.get() if hasattr(f, "opt_ai_unit") else "Auto",
            }
            eq_vals = list(getattr(f, "hero_equipment", []) or [])
            if eq_vals and s_entry["type"] == "Hero":
                s_entry["equipment"] = eq_vals[:2]
            slots.append(s_entry)
        slot_limit = self._effective_slot_limit()
        raw_slot_coords = getattr(self.logic, "slot_coords", None)
        slot_coords = list(raw_slot_coords) if raw_slot_coords else None

        def _worker():
            t0 = time.perf_counter()
            try:
                img_bgr = None
                if self.adb.device_id:
                    try:
                        img_bgr = self.adb.capture_screen()
                    except Exception:
                        img_bgr = None
                if img_bgr is None:
                    for cand in ("temp_screen.png", "screen.png"):
                        if os.path.isfile(cand):
                            img_bgr = cv2.imread(cand)
                            if img_bgr is not None:
                                break
                if img_bgr is None:
                    msg = self._t("ai_preview_no_image")
                    self._dispatch_ui(lambda m=msg: self._render_ai_preview_text(f"  {m}"))
                    self.log(self._t("log_ai_test_err", err=msg))
                    return

                try:
                    plan = plan_attack(
                        img_bgr,
                        slots,
                        settings,
                        slot_limit=slot_limit,
                        timeout=12.0,
                        slot_coords=slot_coords,
                    )
                except TypeError as te:
                    if "slot_coords" not in str(te):
                        raise
                    plan = plan_attack(
                        img_bgr,
                        slots,
                        settings,
                        slot_limit=slot_limit,
                        timeout=12.0,
                    )
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                base_map = plan.get("base_map") or {}
                annotated_bgr = render_plan_overlay_image(
                    img_bgr,
                    base_map,
                    plan=plan,
                    max_width=960,
                )
                summary = self._format_ai_plan_summary(plan, elapsed_ms)

                def _show():
                    self._ai_has_preview_result = True
                    self._render_ai_preview_text(summary)
                    self._show_ai_preview_window(annotated_bgr, plan)

                self._dispatch_ui(_show)
                self.log(
                    self._t(
                        "log_ai_test_done",
                        source=plan.get("source", "local_funnel"),
                        steps=len(plan.get("timeline", []) or []),
                        side=plan.get("attack_side", "?"),
                        ms=elapsed_ms,
                    )
                )
            except Exception as exc:
                self.log(self._t("log_ai_test_err", err=exc))
                self._dispatch_ui(
                    lambda e=str(exc): self._render_ai_preview_text(f"  Error: {e}")
                )
            finally:
                def _done():
                    self._testing_ai = False
                    if not self._closing:
                        try:
                            self.btn_test_ai.configure(
                                state="normal", text=self._t("btn_test_ai")
                            )
                        except tk.TclError:
                            pass
                self._dispatch_ui(_done)

        threading.Thread(target=_worker, daemon=True).start()

    def _show_ai_preview_window(self, annotated_bgr, plan: dict):
        if self._closing or annotated_bgr is None:
            return
        if self.ai_preview_win is not None:
            try:
                if self.ai_preview_win.winfo_exists():
                    self.ai_preview_win.destroy()
            except Exception:
                pass

        win = ctk.CTkToplevel(self, fg_color=C_BG)
        self.ai_preview_win = win
        win.title(self._t("ai_win_preview_title"))
        win.attributes("-topmost", True)
        win.focus_force()
        win.after(200, lambda: self._apply_window_icon(win))

        top = ctk.CTkFrame(win, fg_color="transparent")
        top.pack(fill="x", padx=14, pady=(12, 6))
        src = plan.get("source", "local_funnel")
        side = plan.get("attack_side", "?")
        steps_n = len(plan.get("timeline", []) or [])
        ctk.CTkLabel(
            top,
            text=f"{self._t('ai_win_preview_title')}  [{src} | {side} | {steps_n} steps]",
            font=(FONT, 13, "bold"),
            text_color=C_TEXT,
        ).pack(side="left")

        rgb = cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(rgb)
        max_w = int(self.winfo_screenwidth() * 0.72)
        max_h = int(self.winfo_screenheight() * 0.62)
        scale = min(1.0, max_w / max(1, pil_img.width), max_h / max(1, pil_img.height))
        if scale < 1.0:
            pil_img = pil_img.resize(
                (int(pil_img.width * scale), int(pil_img.height * scale)),
                Image.LANCZOS,
            )
        tk_img = ImageTk.PhotoImage(pil_img)
        win._tk_img = tk_img

        canvas = tk.Canvas(
            win, width=pil_img.width, height=pil_img.height,
            bg=C_CONSOLE, highlightthickness=1, highlightbackground=C_BORDER,
        )
        canvas.pack(padx=14, pady=4)
        canvas.create_image(0, 0, anchor="nw", image=tk_img)

        foot = ctk.CTkFrame(win, fg_color="transparent")
        foot.pack(fill="x", padx=14, pady=(6, 12))
        ctk.CTkLabel(
            foot, text=self._t("ai_preview_legend"),
            font=(MONO, 10), text_color=C_MUTED,
        ).pack(side="left")
        ctk.CTkButton(
            foot, text=self._t("btn_close"), width=90, height=30, corner_radius=7,
            fg_color=C_SLATE, hover_color=C_SLATE_H, text_color=C_TEXT,
            font=(FONT, 11, "bold"), command=win.destroy,
        ).pack(side="right")
        win.bind("<Escape>", lambda _e: win.destroy())

    def _get_reward_mode_canonical(self) -> str:
        """Return canonical reward mode ('Focus' or 'Random') regardless of active UI language."""
        try:
            raw = self.reward_mode_switch.get()
            if raw:
                return _normalize_reward_mode(raw)
        except (AttributeError, tk.TclError):
            pass
        return self._reward_mode

    def _on_reward_mode_change(self, selected_label: str):
        self._reward_mode = _normalize_reward_mode(selected_label)
        self._on_config_edited()

    def _on_auto_zoom_toggle(self):
        self._on_config_edited()

    def _on_config_edited(self):
        self._refresh_settings_snapshot()
        self._mark_config_dirty()

    def _on_numeric_config_edited(self, entry):
        self._validate_numeric_entry(entry)
        self._on_config_edited()

    def _validate_numeric_entry(self, entry):
        """Inline validation: highlight border red when non-empty input is not a valid number."""
        raw = (entry.get() or "").strip()
        if not raw:
            entry.configure(border_color=C_BORDER_CTRL)
            return True
        parsed = parse_number(raw)
        is_literal_zero = bool(re.fullmatch(r"[0.,_\s]+[kmKM]?", raw))
        valid = (parsed > 0) or is_literal_zero
        entry.configure(border_color=C_BORDER_CTRL if valid else C_RED)
        return valid

    def _mark_config_dirty(self):
        if not self._ui_ready or self._closing:
            return
        self._config_dirty = True
        try:
            self.btn_save_cfg.configure(
                text=self._t("btn_save_cfg_dirty"),
                fg_color=C_ACC_BG,
                border_color=C_ACCENT,
                text_color=C_ACCENT,
            )
        except tk.TclError:
            pass

    def _mark_config_clean(self):
        self._config_dirty = False
        try:
            self.btn_save_cfg.configure(
                text=self._t("btn_save_cfg"),
                fg_color=C_CARD,
                border_color=C_BORDER_CTRL,
                text_color=C_TEXT,
            )
        except tk.TclError:
            pass

    def _sync_action_button_states(self):
        """Keep destructive buttons disabled when nothing valid is selected (antislop R-26)."""
        try:
            prof_sel = self.profile_menu.get()
            prof_active = bool(prof_sel and prof_sel not in ("Pilih Profil...", "Select Profile..."))
            self.btn_del_profile.configure(
                state="normal" if prof_active else "disabled",
                text_color=C_MUTED if prof_active else C_FAINT,
                border_color=C_BORDER_CTRL if prof_active else C_BORDER,
            )
        except (AttributeError, tk.TclError):
            pass
        try:
            pat_sel = self.pattern_menu.get()
            pat_active = bool(pat_sel and pat_sel != "Default")
            self.btn_del_pattern.configure(
                state="normal" if pat_active else "disabled",
                text_color=C_RED_TXT if pat_active else C_FAINT,
                border_color=C_BORDER_CTRL if pat_active else C_BORDER,
            )
        except (AttributeError, tk.TclError):
            pass

    # ---------- UI DISPATCH & LIFECYCLE ----------

    def _dispatch_ui(self, fn):
        """Schedule a callable on the Tk main loop safely from any thread."""
        if self._closing:
            return
        try:
            self.after(0, fn)
        except (tk.TclError, RuntimeError):
            pass

    def _apply_window_icon(self, win=None):
        """Apply custom app icon to window title bar and taskbar safely."""
        if self._closing:
            return
        target = win if win is not None else self
        try:
            if not target.winfo_exists():
                return
        except tk.TclError:
            return
        if os.path.isfile(APP_ICON_ICO):
            try:
                target.iconbitmap(APP_ICON_ICO)
            except tk.TclError:
                pass
        photo_src = HEADER_LOGO_PNG if os.path.isfile(HEADER_LOGO_PNG) else APP_LOGO_PNG
        if os.path.isfile(photo_src):
            try:
                if self._icon_photo is None:
                    self._icon_photo = ImageTk.PhotoImage(Image.open(photo_src).convert("RGBA"))
                target.wm_iconphoto(win is None, self._icon_photo)
            except Exception:
                pass

    def on_close(self):
        self._closing = True
        self.bot_running = False
        self._cleanup_drag_state()
        if self._icon_after_id is not None:
            try:
                self.after_cancel(self._icon_after_id)
            except Exception:
                pass
            self._icon_after_id = None
        if self._timer_after_id is not None:
            try:
                self.after_cancel(self._timer_after_id)
            except Exception:
                pass
            self._timer_after_id = None
        if self._hotkey_handle is not None:
            try:
                keyboard.remove_hotkey(self._hotkey_handle)
            except Exception:
                try:
                    keyboard.unhook_all_hotkeys()
                except Exception:
                    pass
            self._hotkey_handle = None
        for win in (self.picker_win, self.calib_win, self.ai_preview_win):
            if win is not None:
                try:
                    if win.winfo_exists():
                        win.destroy()
                except Exception:
                    pass
        try:
            self.destroy()
        except Exception:
            pass

    # ---------- UI HELPERS ----------

    def _set_menu_values(self, menu, values, keep=None):
        opts = ["Default"] + list(values)
        menu.configure(values=opts)
        sel = keep if keep in opts else "Default"
        menu.set(sel)
        return sel

    def clear_console(self):
        try:
            self.console.configure(state="normal")
            self.console.delete("1.0", "end")
            self.console.configure(state="disabled")
        except tk.TclError:
            pass

    def _prompt_name(self, title: str, prompt: str, default: str = ""):
        """Modal input dialog with pre-filled default text, Enter/Escape support."""
        result = {"value": None}
        dlg = ctk.CTkToplevel(self, fg_color=C_BG)
        dlg.title(title)
        dlg.resizable(False, False)
        dlg.transient(self)
        dlg.grab_set()

        card = ctk.CTkFrame(
            dlg, fg_color=C_CARD, corner_radius=10,
            border_width=1, border_color=C_BORDER,
        )
        card.pack(padx=14, pady=14, fill="both", expand=True)

        ctk.CTkLabel(
            card, text=prompt, font=(FONT, 12), text_color=C_TEXT, justify="left"
        ).pack(padx=16, pady=(14, 8), anchor="w")
        ent = ctk.CTkEntry(
            card, width=320, height=34, corner_radius=7, fg_color=C_INNER,
            border_width=1, border_color=C_BORDER, text_color=C_TEXT, font=(FONT, 12),
        )
        ent.pack(padx=16, pady=(0, 14))
        if default:
            ent.insert(0, default)
            ent.select_range(0, "end")

        def confirm(_=None):
            result["value"] = ent.get()
            dlg.destroy()

        def cancel(_=None):
            result["value"] = None
            dlg.destroy()

        btns = ctk.CTkFrame(card, fg_color="transparent")
        btns.pack(fill="x", padx=16, pady=(0, 14))
        ctk.CTkButton(
            btns, text=self._t("btn_save"), width=96, height=32, corner_radius=7,
            fg_color=C_GREEN, hover_color=C_GREEN_H, text_color="#FFFFFF",
            font=(FONT, 12, "bold"), command=confirm,
        ).pack(side="right")
        ctk.CTkButton(
            btns, text=self._t("btn_cancel"), width=82, height=32, corner_radius=7,
            fg_color=C_INNER, hover_color=C_SLATE, border_width=1,
            border_color=C_BORDER, text_color=C_MUTED, font=(FONT, 11),
            command=cancel,
        ).pack(side="right", padx=(0, 8))

        ent.bind("<Return>", confirm)
        dlg.bind("<Escape>", cancel)
        dlg.protocol("WM_DELETE_WINDOW", cancel)

        dlg.update_idletasks()
        x = self.winfo_rootx() + (self.winfo_width() - dlg.winfo_width()) // 2
        y = self.winfo_rooty() + (self.winfo_height() - dlg.winfo_height()) // 2
        dlg.geometry(f"+{max(20, x)}+{max(20, y)}")
        ent.focus_set()
        self.wait_window(dlg)
        return result["value"]

    # ---------- THREAD-SAFE ENGINE CALLBACKS ----------

    def log(self, m: str):
        """Thread-safe console logger (always marshaled via self.after(0, ...))."""
        line = f"[{time.strftime('%H:%M:%S')}] {m}\n"
        self._dispatch_ui(lambda msg=line: self._append_console(msg))

    def _append_console(self, line: str):
        if self._closing:
            return
        try:
            self.console.configure(state="normal")
            self.console.insert("end", line)
            line_count = int(self.console.index("end-1c").split(".")[0])
            if line_count > MAX_LOG_LINES:
                self.console.delete("1.0", f"{line_count - MAX_LOG_LINES + 100}.0")
                line_count = int(self.console.index("end-1c").split(".")[0])
            # Only scroll down once content overflows the visible console well
            if line_count > 5:
                self.console.see("end-2l")
            self.console.configure(state="disabled")
        except tk.TclError:
            pass

    def set_engine_state(self, state: str):
        """Thread-safe state badge updater called by BotEngine."""
        clean_state = str(state or "IDLE").upper()
        with self._stats_lock:
            self._engine_state = clean_state
        self._dispatch_ui(lambda st=clean_state: self._render_engine_state(st))

    def _render_engine_state(self, state: str):
        if self._closing:
            return
        bg, fg = STATE_COLORS.get(state, (C_INNER, C_TEXT))
        label = state_label(self.lang, state)
        try:
            self.state_pill.configure(text=f" {label} ", fg_color=bg, text_color=fg)
        except tk.TclError:
            pass

    def update_stats(self, attacks=0, skips=0, gold=0, elixir=0, dark=0):
        """Thread-safe incremental session stats updater called by BotEngine."""
        with self._stats_lock:
            self._stats["attacks"] += int(attacks or 0)
            self._stats["skips"] += int(skips or 0)
            self._stats["gold"] += int(gold or 0)
            self._stats["elixir"] += int(elixir or 0)
            self._stats["dark"] += int(dark or 0)
            snap = dict(self._stats)
        self._dispatch_ui(lambda s=snap: self._render_stats(s))

    def _render_stats(self, snap: dict):
        if self._closing:
            return
        try:
            self.lbl_stat_atk.configure(text=self._t("stat_atk", n=snap["attacks"]))
            self.lbl_stat_skip.configure(text=self._t("stat_skip", n=snap["skips"]))
            self.lbl_stat_gold.configure(text=f"G {format_compact_number(snap['gold'])}")
            self.lbl_stat_elixir.configure(text=f"E {format_compact_number(snap['elixir'])}")
            self.lbl_stat_dark.configure(text=f"D {format_compact_number(snap['dark'])}")
        except tk.TclError:
            pass

    def reset_stats(self):
        with self._stats_lock:
            self._stats = {"attacks": 0, "skips": 0, "gold": 0, "elixir": 0, "dark": 0}
            snap = dict(self._stats)
        self._session_elapsed = 0.0
        self._session_started_at = time.time() if self.bot_running else None
        self._render_stats(snap)
        self.lbl_timer.configure(text="00:00:00")
        self.log(self._t("log_stats_reset"))

    def _tick_timer(self):
        if self._closing:
            return
        if self.bot_running and self._session_started_at is not None:
            total = self._session_elapsed + (time.time() - self._session_started_at)
            try:
                self.lbl_timer.configure(text=format_duration(total), text_color=C_TEXT)
            except tk.TclError:
                return
            self._timer_after_id = self.after(1000, self._tick_timer)
        else:
            self._timer_after_id = None

    def on_bot_stopped(self, reason: str = ""):
        """Thread-safe callback invoked when BotEngine stops cleanly or hits max_attacks."""
        self.bot_running = False
        with self._stats_lock:
            self._engine_state = "IDLE"
        self._dispatch_ui(lambda r=reason: self._handle_bot_stopped(r))

    def _handle_bot_stopped(self, reason: str = ""):
        if self._closing:
            return
        if self._session_started_at is not None:
            self._session_elapsed += time.time() - self._session_started_at
            self._session_started_at = None
        if self._timer_after_id is not None:
            try:
                self.after_cancel(self._timer_after_id)
            except Exception:
                pass
            self._timer_after_id = None
        try:
            self.btn_start.configure(
                fg_color=C_GREEN, hover_color=C_GREEN_H, text_color="#FFFFFF",
                text=self._t("btn_start_bot"),
            )
            self.btn_stop.configure(
                state="disabled", fg_color=C_CARD, hover_color=C_CARD,
                border_color=C_BORDER, text_color=C_FAINT,
            )
            self.lbl_timer.configure(text_color=C_MUTED)
            self._render_engine_state("IDLE")
        except tk.TclError:
            pass
        if reason:
            self._append_console(
                f"[{time.strftime('%H:%M:%S')}] {self._t('log_bot_stopped_reason', reason=reason)}\n"
            )

    # ---------- STATUS, DEVICE & TOOLS ----------

    def refresh_status_label(self):
        if self.adb.device_id:
            self.status_pill.configure(fg_color=C_GREEN_BG, border_color="#1F4D37")
            self.lbl_status.configure(text_color=C_GREEN_TXT)
            self.lbl_device.configure(text=self._t("status_connected"), text_color=C_GREEN_TXT)
        else:
            self.status_pill.configure(fg_color=C_INNER, border_color=C_BORDER)
            self.lbl_status.configure(text_color=C_RED_TXT)
            self.lbl_device.configure(text=self._t("status_offline"), text_color=C_MUTED)

    def refresh_devices(self, selected=None):
        devices = ["auto"] + self.adb.list_devices()
        self.device_menu.configure(values=devices)
        pick = (
            selected
            if selected in devices
            else (self.adb.device_id if self.adb.device_id in devices else "auto")
        )
        self.device_menu.set(pick)
        if pick != "auto" and self.adb.preferred and self.adb.preferred != pick:
            self.on_device_change(pick)
        self.refresh_status_label()

    def on_device_change(self, choice):
        dev = self.adb.set_device(choice)
        self.config["Settings"]["adb_device"] = choice
        self._write_config()
        self.refresh_status_label()
        if dev:
            self.log(self._t("log_adb_active", dev=dev))
        else:
            self.log(self._t("log_adb_unavailable", choice=choice))

    def test_vision(self):
        """Capture 1 screenshot in background thread and run detect_screen + read_all_loot."""
        if self._testing_vision:
            return
        if not self.adb.device_id:
            self.log(self._t("log_ocr_no_dev"))
            return
        self._testing_vision = True
        self.btn_test_ocr.configure(state="disabled", text=self._t("btn_testing_ocr"))

        def _worker():
            t0 = time.perf_counter()
            try:
                img = self.adb.capture_screen()
                if img is None:
                    self.log(self._t("log_ocr_cap_fail"))
                    return
                t_cap = (time.perf_counter() - t0) * 1000
                t1 = time.perf_counter()
                state, pos = self.eye.detect_screen(img)
                loot = self.eye.read_all_loot(img)
                t_vis = (time.perf_counter() - t1) * 1000
                g = loot.get("gold", 0)
                e = loot.get("elixir", 0)
                d = loot.get("dark", 0)
                self.log(
                    self._t(
                        "log_ocr_result",
                        state=state_label(self.lang, state),
                        pos=pos, g=g, e=e, d=d, vis=t_vis, cap=t_cap,
                    )
                )
            except Exception as exc:
                self.log(self._t("log_ocr_err", err=exc))
            finally:
                def _done():
                    self._testing_vision = False
                    if not self._closing:
                        try:
                            self.btn_test_ocr.configure(state="normal", text=self._t("btn_test_ocr"))
                        except tk.TclError:
                            pass
                self._dispatch_ui(_done)

        threading.Thread(target=_worker, daemon=True).start()

    def open_calibration_modal(self):
        """Interactive visual coordinate calibration modal on live emulator screenshot."""
        if not self.adb.device_id:
            self.log(self._t("log_calib_no_dev"))
            messagebox.showerror(self._t("dlg_no_device_title"), self._t("dlg_no_device_msg"))
            return
        self.log(self._t("log_calib_capturing"))

        def _capture():
            img_path = self.adb.capture_screen("temp_screen.png")
            if not img_path or not os.path.exists(img_path):
                self.log(self._t("log_calib_cap_fail"))
                return
            self._dispatch_ui(lambda p=img_path: self._show_calibration_window(p))

        threading.Thread(target=_capture, daemon=True).start()

    def _effective_slot_limit(self) -> int:
        """Return active slot cap: calibrated slot count when set, otherwise MAX_SLOTS (30)."""
        calibrated = getattr(self.logic, "slot_coords", None)
        if calibrated:
            return min(MAX_SLOTS, len(calibrated))
        return MAX_SLOTS

    def apply_calibrated_slots(
        self, slot_points, opt_points=None, reward_points=None, persist: bool = True
    ):
        """Apply calibrated slot/button/reward coordinates live to AttackLogic, config.ini, and slot UI."""
        clean_slots = []
        for pt in (slot_points or [])[:MAX_CALIB_SLOTS]:
            try:
                clean_slots.append((int(round(float(pt[0]))), int(round(float(pt[1])))))
            except (ValueError, TypeError, IndexError):
                continue

        clean_rewards = None
        if reward_points is not None:
            clean_rewards = []
            for pt in list(reward_points)[:MAX_REWARD_POINTS]:
                try:
                    clean_rewards.append((int(round(float(pt[0]))), int(round(float(pt[1])))))
                except (ValueError, TypeError, IndexError):
                    continue

        new_coords = dict(self.logic.coords)
        if len(clean_slots) >= 1:
            new_coords["slot_base_x"] = clean_slots[0][0]
            new_coords["slot_y"] = clean_slots[0][1]
        if len(clean_slots) >= 2:
            new_coords["slot_spacing_x"] = max(20, abs(clean_slots[1][0] - clean_slots[0][0]))

        opts = opt_points or {}
        if opts.get("surrender"):
            new_coords["surrender_x"], new_coords["surrender_y"] = opts["surrender"]
        if opts.get("confirm"):
            new_coords["confirm_x"], new_coords["confirm_y"] = opts["confirm"]
        if opts.get("fallback"):
            new_coords["fallback_ok_x"], new_coords["fallback_ok_y"] = opts["fallback"]

        if clean_rewards is not None and len(clean_rewards) >= 1:
            new_coords["reward_x"] = clean_rewards[0][0]
            new_coords["reward_y"] = clean_rewards[0][1]

        if persist:
            if "Coordinates" not in self.config:
                self.config["Coordinates"] = {}
            for k, v in new_coords.items():
                self.config["Coordinates"][k] = str(int(v))
            self.config["Coordinates"]["slot_coords"] = json.dumps(
                [[x, y] for x, y in clean_slots]
            )
            if clean_rewards is not None:
                self.config["Coordinates"]["reward_coords"] = json.dumps(
                    [[x, y] for x, y in clean_rewards]
                )
            self._write_config()

        payload = dict(new_coords)
        payload["slot_coords"] = clean_slots
        if clean_rewards is not None:
            payload["reward_coords"] = clean_rewards
        if hasattr(self.logic, "update_coords"):
            self.logic.update_coords(payload)
            if clean_rewards is not None and getattr(self.logic, "reward_coords", None) is None:
                self.logic.reward_coords = list(clean_rewards)
        else:
            self.logic.coords.update(new_coords)
            self.logic.slot_coords = list(clean_slots)
            if clean_rewards is not None:
                self.logic.reward_coords = list(clean_rewards)

        self._update_slot_count()
        for f in self.troop_slots:
            self._validate_slot_pattern_style(f, warn_missing=True)

        if clean_slots:
            self.log(self._t("log_calib_slots_saved", n=len(clean_slots)))
        else:
            self.log(self._t("log_calib_cleared"))
        return clean_slots

    def _show_calibration_window(self, img_path: str):
        if self._closing:
            return
        if self.calib_win is not None:
            try:
                if self.calib_win.winfo_exists():
                    self.calib_win.destroy()
            except Exception:
                pass

        win = ctk.CTkToplevel(self, fg_color=C_BG)
        self.calib_win = win
        win.title(self._t("calib_win_title", max_slots=MAX_CALIB_SLOTS))
        win.attributes("-topmost", True)
        win.focus_force()
        win.after(200, lambda: self._apply_window_icon(win))

        top = ctk.CTkFrame(win, fg_color="transparent")
        top.pack(fill="x", padx=14, pady=(12, 4))
        ctk.CTkLabel(
            top, text=self._t("calib_header"), font=(FONT, 14, "bold"), text_color=C_TEXT
        ).pack(side="left")
        ctk.CTkLabel(
            top, text=self._t("calib_hint"),
            font=(FONT, 11), text_color=C_MUTED,
        ).pack(side="right")

        mode_labels = {
            "slots": self._t("calib_mode_slots"),
            "surrender": self._t("calib_mode_surrender"),
            "confirm": self._t("calib_mode_confirm"),
            "fallback": self._t("calib_mode_fallback"),
            "reward": self._t("calib_mode_reward"),
        }
        label_to_mode = {v: k for k, v in mode_labels.items()}
        active_mode = {"value": "slots"}

        mode_row = ctk.CTkFrame(win, fg_color="transparent")
        mode_row.pack(fill="x", padx=14, pady=(2, 6))
        mode_switch = ctk.CTkSegmentedButton(
            mode_row,
            values=[
                mode_labels["slots"],
                mode_labels["surrender"],
                mode_labels["confirm"],
                mode_labels["fallback"],
                mode_labels["reward"],
            ],
            height=30, corner_radius=7, font=(FONT, 11, "bold"),
            fg_color=C_INNER, selected_color=C_SLATE, selected_hover_color=C_SLATE_H,
            unselected_color=C_INNER, unselected_hover_color=C_CARD,
            text_color=C_TEXT,
        )
        mode_switch.set(mode_labels["slots"])
        mode_switch.pack(side="left")

        lbl_count_badge = ctk.CTkLabel(
            mode_row, text=f"0 / {MAX_CALIB_SLOTS}", font=(MONO, 11, "bold"),
            fg_color=C_INNER, text_color=C_ACCENT, corner_radius=6,
            height=28, padx=10,
        )
        lbl_count_badge.pack(side="right")

        lbl_step = ctk.CTkLabel(
            win, text="", font=(FONT, 12, "bold"),
            fg_color=C_CARD, text_color=C_ACCENT, corner_radius=7, height=32,
        )
        lbl_step.pack(fill="x", padx=14, pady=(0, 8))

        img = Image.open(img_path)
        img_w, img_h = img.width, img.height
        max_w = int(self.winfo_screenwidth() * 0.72)
        max_h = int(self.winfo_screenheight() * 0.56)
        scale = min(1.0, max_w / img_w, max_h / img_h)
        disp_w, disp_h = int(img_w * scale), int(img_h * scale)
        disp_img = img.resize((disp_w, disp_h), Image.LANCZOS) if scale < 1.0 else img

        tk_img = ImageTk.PhotoImage(disp_img)
        win._tk_img = tk_img

        canvas = tk.Canvas(
            win, width=disp_w, height=disp_h, cursor="crosshair",
            bg=C_CONSOLE, highlightthickness=1, highlightbackground=C_BORDER,
        )
        canvas.pack(padx=14, pady=4)
        canvas.create_image(0, 0, anchor="nw", image=tk_img)

        lbl_preview = ctk.CTkLabel(win, text="", font=(MONO, 11), text_color="#A8C0D6")
        lbl_preview.pack(padx=14, pady=(4, 4))

        slot_points = list(getattr(self.logic, "slot_coords", [])[:MAX_CALIB_SLOTS])
        reward_points = list(getattr(self.logic, "reward_coords", [])[:MAX_REWARD_POINTS])
        opt_points = {}

        def redraw():
            canvas.delete("calib_marker")
            # Draw calibrated slots S1..SN
            for idx, pt in enumerate(slot_points):
                px = pt[0] * (img_w / CANON_W) * scale
                py = pt[1] * (img_h / CANON_H) * scale
                r = 7
                canvas.create_oval(
                    px - r, py - r, px + r, py + r,
                    fill=C_GREEN, outline=C_ACCENT, width=2, tags="calib_marker",
                )
                label_y = py - 18 if (idx % 2 == 0) else py - 34
                tag_str = f"S{idx + 1}"
                pad_x = 12 if idx < 9 else 15
                canvas.create_rectangle(
                    px - pad_x, label_y - 8, px + pad_x, label_y + 8,
                    fill="#0D0F13", outline=C_ACCENT, width=1, tags="calib_marker",
                )
                canvas.create_text(
                    px, label_y, text=tag_str,
                    fill=C_ACCENT, font=(MONO, 9, "bold"), tags="calib_marker",
                )

            # Draw calibrated reward card points R1..R3
            for idx, pt in enumerate(reward_points):
                px = pt[0] * (img_w / CANON_W) * scale
                py = pt[1] * (img_h / CANON_H) * scale
                r = 8
                canvas.create_oval(
                    px - r, py - r, px + r, py + r,
                    fill=C_CYAN, outline="#FFFFFF", width=2, tags="calib_marker",
                )
                label_y = py - 20
                tag_str = f"R{idx + 1}"
                pad_x = 13
                canvas.create_rectangle(
                    px - pad_x, label_y - 8, px + pad_x, label_y + 8,
                    fill="#0D0F13", outline=C_CYAN, width=1, tags="calib_marker",
                )
                canvas.create_text(
                    px, label_y, text=tag_str,
                    fill=C_CYAN_TXT, font=(MONO, 9, "bold"), tags="calib_marker",
                )

            # Draw optional button markers
            opt_labels = {
                "surrender": ("SUR", C_RED),
                "confirm": ("OKAY", "#3B82F6"),
                "fallback": ("HOME", "#A855F7"),
            }
            for k, pt in opt_points.items():
                if pt is None:
                    continue
                px = pt[0] * (img_w / CANON_W) * scale
                py = pt[1] * (img_h / CANON_H) * scale
                tag_txt, fill_c = opt_labels.get(k, (k.upper(), C_ACCENT))
                r = 8
                canvas.create_oval(
                    px - r, py - r, px + r, py + r,
                    fill=fill_c, outline="#FFFFFF", width=2, tags="calib_marker",
                )
                canvas.create_text(
                    px, py - 15, text=tag_txt,
                    fill="#FFFFFF", font=(FONT, 10, "bold"), tags="calib_marker",
                )

            n = len(slot_points)
            rn = len(reward_points)
            mode = active_mode["value"]
            if mode == "reward":
                lbl_count_badge.configure(
                    text=f"R: {rn} / {MAX_REWARD_POINTS}",
                    text_color=C_CYAN_TXT if rn > 0 else C_MUTED,
                )
            else:
                lbl_count_badge.configure(
                    text=f"{n} / {MAX_CALIB_SLOTS}",
                    text_color=C_GREEN_TXT if n > 0 else C_MUTED,
                )

            if mode == "slots":
                if n >= MAX_CALIB_SLOTS:
                    lbl_step.configure(
                        text=self._t("calib_prompt_slots_full", max_slots=MAX_CALIB_SLOTS),
                        text_color=C_GREEN_TXT,
                    )
                else:
                    lbl_step.configure(
                        text=self._t(
                            "calib_prompt_slots",
                            n=n, max_slots=MAX_CALIB_SLOTS, next_n=n + 1,
                        ),
                        text_color=C_ACCENT,
                    )
            elif mode == "surrender":
                lbl_step.configure(text=self._t("calib_prompt_surrender"), text_color=C_RED_TXT)
            elif mode == "confirm":
                lbl_step.configure(text=self._t("calib_prompt_confirm"), text_color="#93C5FD")
            elif mode == "reward":
                if rn >= MAX_REWARD_POINTS:
                    lbl_step.configure(
                        text=self._t("calib_prompt_reward_full"),
                        text_color=C_GREEN_TXT,
                    )
                else:
                    lbl_step.configure(
                        text=self._t("calib_prompt_reward", n=rn),
                        text_color=C_CYAN_TXT,
                    )
            else:
                lbl_step.configure(text=self._t("calib_prompt_fallback"), text_color="#D8B4FE")

            if n > 0:
                sample = ", ".join(f"S{i + 1}({x},{y})" for i, (x, y) in enumerate(slot_points[:3]))
                more = f" +{n - 3}" if n > 3 else ""
                preview_txt = self._t(
                    "calib_preview_slots",
                    n=n, max_slots=MAX_CALIB_SLOTS, sample=sample, more=more,
                )
            else:
                preview_txt = self._t("calib_preview_none", max_slots=MAX_CALIB_SLOTS)
            if rn > 0:
                preview_txt += self._t("calib_preview_reward_suffix", n=rn)
            lbl_preview.configure(text=preview_txt)

            btn_reset.configure(
                state="normal" if n > 0 else "disabled",
                text_color=C_RED_TXT if n > 0 else C_FAINT,
            )

        def on_mode_change(selected_label):
            active_mode["value"] = label_to_mode.get(selected_label, "slots")
            redraw()

        mode_switch.configure(command=on_mode_change)

        def on_click(event):
            cx = max(0, min(CANON_W, int(round((event.x / scale) * (CANON_W / img_w)))))
            cy = max(0, min(CANON_H, int(round((event.y / scale) * (CANON_H / img_h)))))
            mode = active_mode["value"]
            if mode == "slots":
                if len(slot_points) >= MAX_CALIB_SLOTS:
                    return
                slot_points.append((cx, cy))
            elif mode == "reward":
                if len(reward_points) >= MAX_REWARD_POINTS:
                    return
                reward_points.append((cx, cy))
            else:
                opt_points[mode] = (cx, cy)
            redraw()

        def on_undo(_=None):
            mode = active_mode["value"]
            if mode == "slots":
                if not slot_points:
                    return
                slot_points.pop()
            elif mode == "reward":
                if not reward_points:
                    return
                reward_points.pop()
            else:
                opt_points.pop(mode, None)
            redraw()

        def on_reset():
            slot_points.clear()
            redraw()

        def on_save():
            self.apply_calibrated_slots(
                slot_points,
                opt_points=opt_points,
                reward_points=reward_points,
                persist=True,
            )
            win.destroy()

        canvas.bind("<ButtonRelease-1>", on_click)
        canvas.bind("<Button-3>", on_undo)
        win.bind("<Escape>", lambda _e: win.destroy())

        footer = ctk.CTkFrame(win, fg_color="transparent")
        footer.pack(fill="x", padx=14, pady=(6, 14))
        btn_reset = ctk.CTkButton(
            footer, text=self._t("calib_btn_reset"), width=102, height=34, corner_radius=7,
            fg_color=C_INNER, hover_color=C_RED_BG, border_width=1,
            border_color=C_BORDER, text_color=C_RED_TXT, font=(FONT, 11), command=on_reset,
        )
        btn_reset.pack(side="left")
        ctk.CTkButton(
            footer, text=self._t("calib_btn_undo"), width=74, height=34, corner_radius=7,
            fg_color=C_INNER, hover_color=C_SLATE, border_width=1,
            border_color=C_BORDER, text_color=C_MUTED, font=(FONT, 11), command=on_undo,
        ).pack(side="left", padx=(8, 0))
        ctk.CTkButton(
            footer, text=self._t("calib_btn_save"), width=182, height=34, corner_radius=7,
            fg_color=C_GREEN, hover_color=C_GREEN_H, text_color="#FFFFFF",
            font=(FONT, 12, "bold"), command=on_save,
        ).pack(side="right")
        ctk.CTkButton(
            footer, text=self._t("btn_cancel"), width=76, height=34, corner_radius=7,
            fg_color="transparent", hover_color=C_RED_BG, border_width=1,
            border_color=C_BORDER, text_color=C_MUTED, font=(FONT, 11), command=win.destroy,
        ).pack(side="right", padx=(0, 8))

        redraw()

    def save_settings(self):
        self.config["Loot"]["min_gold"] = str(parse_number(self.ent_gold.get()))
        self.config["Loot"]["min_elixir"] = str(parse_number(self.ent_elixir.get()))
        self.config["Loot"]["min_dark"] = str(parse_number(self.ent_dark.get()))
        self.config["Settings"]["loot_mode"] = self.loot_mode_val.get()
        self.config["Settings"]["surrender"] = self.surrender_val.get()
        self.config["Settings"]["ability_delay"] = self.ability_val.get()
        self.config["Settings"]["max_attacks"] = str(parse_number(self.ent_max_atk.get()))
        self.config["Settings"]["event_reward_mode"] = self._get_reward_mode_canonical()
        self.config["Settings"]["auto_zoom_out"] = "true" if bool(self.auto_zoom_out_var.get()) else "false"
        self.config["Settings"]["reload_delay"] = self.reload_val.get()
        self.config["Settings"]["language"] = self.lang.lower()
        self.config["Settings"]["attack_mode"] = self._attack_mode
        self.config["Settings"]["ai_provider"] = self._ai_provider
        self.config["Settings"]["ai_model"] = self._get_ai_model_value()
        self.config["Settings"]["ai_endpoint"] = self._get_ai_endpoint_value()
        self.config["Settings"]["ai_fallback"] = self._ai_fallback
        self._persist_last_slots(write=False)
        self._write_config()
        self._refresh_settings_snapshot()
        self._mark_config_clean()
        self.log(self._t("log_settings_saved"))

    def _serialize_current_slots(self):
        out = []
        for f in self.troop_slots:
            item = {
                "type": f.opt_type.get(),
                "qty": f.ent_qty.get(),
                "pattern": f.opt_pat.get(),
                "interval": f.interval_var.get(),
                "ai_unit": f.opt_ai_unit.get() if hasattr(f, "opt_ai_unit") else "Auto",
            }
            eq_vals = list(getattr(f, "hero_equipment", []) or [])
            if eq_vals and item["type"] == "Hero":
                item["equipment"] = eq_vals[:2]
            out.append(item)
        return out

    def _persist_last_slots(self, write: bool = True):
        if "Settings" not in self.config:
            self.config["Settings"] = {}
        profile_name = ""
        if self._selected_profile and self._selected_profile not in ("Pilih Profil...", "Select Profile..."):
            if os.path.isfile(os.path.join("profiles", f"{self._selected_profile}.json")):
                profile_name = self._selected_profile
        self.config["Settings"]["last_profile"] = profile_name
        self.config["Settings"]["last_slots"] = json.dumps(
            self._serialize_current_slots(), ensure_ascii=False
        )
        if write:
            self._write_config()

    def _restore_last_slots_on_startup(self) -> bool:
        """Restore last_slots or last_profile from config.ini on startup. Returns True if restored."""
        settings = self.config["Settings"]
        last_profile = (settings.get("last_profile", "") or "").strip()
        raw_last_slots = (settings.get("last_slots", "") or "").strip()
        menu_vals = list(self.profile_menu.cget("values"))

        if raw_last_slots:
            try:
                parsed = json.loads(raw_last_slots)
                if isinstance(parsed, list):
                    valid_items = [item for item in parsed[:MAX_SLOTS] if isinstance(item, dict)]
                    if valid_items:
                        for s_data in valid_items:
                            self.add_new_slot(init_data=s_data, warn_missing=False)
                        if (
                            last_profile
                            and last_profile not in ("Pilih Profil...", "Select Profile...")
                            and last_profile in menu_vals
                        ):
                            self._selected_profile = last_profile
                            self.profile_menu.set(last_profile)
                        return True
            except (ValueError, TypeError, json.JSONDecodeError):
                pass

        if last_profile and last_profile not in ("Pilih Profil...", "Select Profile..."):
            profile_path = os.path.join("profiles", f"{last_profile}.json")
            if os.path.isfile(profile_path):
                try:
                    with open(profile_path, "r", encoding="utf-8") as fh:
                        slots_data = json.load(fh)
                    if isinstance(slots_data, list):
                        valid_items = [
                            item for item in slots_data[:MAX_SLOTS] if isinstance(item, dict)
                        ]
                        if valid_items:
                            for s_data in valid_items:
                                self.add_new_slot(init_data=s_data, warn_missing=False)
                            if last_profile in menu_vals:
                                self._selected_profile = last_profile
                                self.profile_menu.set(last_profile)
                            return True
                except (OSError, ValueError, TypeError, json.JSONDecodeError):
                    pass

        return False

    def _maybe_warmup_yolo(self):
        try:
            from yolo_detector import warmup_local_yolo_async

            warmup_local_yolo_async()
        except Exception:
            pass

    def _summarize_active_slots(self, slots):
        slot_coords = getattr(self.logic, "slot_coords", None) or []
        items = list(slots or [])
        if slot_coords:
            items = items[:len(slot_coords)]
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
        return active_count, total_units, len(slot_coords)

    def _write_config(self):
        with open("config.ini", "w", encoding="utf-8") as f:
            self.config.write(f)

    # ---------- UNIT SLOTS ----------

    def add_new_slot(self, init_data=None, warn_missing=False):
        if init_data is None:
            limit = self._effective_slot_limit()
            if len(self.troop_slots) >= limit:
                msg = (
                    self._t("dlg_calib_limit_msg", limit=limit)
                    if limit < MAX_SLOTS
                    else self._t("dlg_limit_msg", max_slots=MAX_SLOTS)
                )
                messagebox.showwarning(self._t("dlg_limit_title"), msg)
                return None
        elif len(self.troop_slots) >= MAX_SLOTS:
            return None

        f = ctk.CTkFrame(
            self.slot_container, fg_color=C_INNER, corner_radius=8,
            border_width=1, border_color=C_DIVIDER, height=40,
        )
        f.pack(fill="x", pady=3, padx=4)
        try:
            f.configure(cursor="fleur")
            f._canvas.configure(cursor="fleur")
        except (AttributeError, tk.TclError):
            pass

        f.interval_var = ctk.StringVar(value="Default")
        slot_idx = len(self.troop_slots) + 1

        # 6-dot drag grip handle on far left (clear Hold & Move affordance)
        f.grip_canvas = tk.Canvas(
            f, width=14, height=26, bg=C_INNER, highlightthickness=0, bd=0, cursor="fleur",
        )
        for gx in (3, 9):
            for gy in (6, 12, 18):
                f.grip_canvas.create_oval(
                    gx, gy, gx + 2, gy + 2, fill=C_FAINT, outline=C_FAINT, tags="dot"
                )
        f.grip_canvas.pack(side="left", padx=(8, 4), pady=5)
        f.grip_canvas.bind(
            "<Enter>", lambda _e, frame=f: self._set_grip_color(frame, C_ACCENT), add="+"
        )
        f.grip_canvas.bind(
            "<Leave>",
            lambda _e, frame=f: self._set_grip_color(
                frame, C_ACCENT if self._drag_slot is frame else C_FAINT
            ),
            add="+",
        )
        f._tip_grip = _Tooltip(f.grip_canvas, self._t("tip_grip"))

        # Slot index (also acts as drag-and-drop handle)
        f.lbl_num = ctk.CTkLabel(
            f, text=f"S{slot_idx}", width=32, height=28, corner_radius=6,
            fg_color=C_CARD, font=(MONO, 11, "bold"), text_color=C_ACCENT,
            cursor="fleur",
        )
        try:
            f.lbl_num._canvas.configure(cursor="fleur")
        except (AttributeError, tk.TclError):
            pass
        f.lbl_num.pack(side="left", padx=(0, 6), pady=5)
        f._tip_num = _Tooltip(f.lbl_num, self._t("tip_grip"))

        # Unit type
        f.opt_type = ctk.CTkOptionMenu(
            f, values=SLOT_TYPES, width=96, height=30, corner_radius=6,
            dynamic_resizing=False,
            command=lambda _, frame=f: self._on_slot_type_change(frame),
            fg_color=C_CARD, button_color=C_SLATE, button_hover_color=C_SLATE_H,
            text_color=C_TEXT, font=(FONT, 11),
        )
        f.opt_type.set("Troops")
        f.opt_type.pack(side="left", padx=2, pady=5)

        # Quantity
        f.ent_qty = ctk.CTkEntry(
            f, width=48, height=30, corner_radius=6, justify="center",
            fg_color=C_CARD, border_width=1, border_color=C_BORDER_CTRL,
            text_color=C_TEXT, font=(MONO, 12, "bold"),
        )
        f.ent_qty.insert(0, "1")
        f.ent_qty.pack(side="left", padx=3, pady=5)
        f.ent_qty.bind("<KeyRelease>", lambda _: self._refresh_settings_snapshot())
        f.ent_qty.bind("<FocusOut>", lambda _: self._refresh_settings_snapshot())

        # Pattern dropdown (Manual mode) & AI Unit dropdown (Auto AI mode)
        f.opt_pat = ctk.CTkOptionMenu(
            f, values=["Default"], height=30, corner_radius=6, dynamic_resizing=False,
            command=lambda _, frame=f: self._on_slot_pattern_change(frame),
            fg_color=C_CARD, button_color=C_SLATE, button_hover_color=C_SLATE_H,
            text_color=C_TEXT, font=(FONT, 11), anchor="w",
        )
        ai_units = list(AI_UNIT_PRESETS) if AI_UNIT_PRESETS else ["Auto"]
        if "Auto" not in ai_units:
            ai_units.insert(0, "Auto")
        f.opt_ai_unit = ctk.CTkOptionMenu(
            f, values=ai_units, height=30, corner_radius=6, dynamic_resizing=False,
            command=lambda _, frame=f: self._on_slot_ai_unit_change(frame),
            fg_color=C_CARD, button_color=C_SLATE, button_hover_color=C_SLATE_H,
            text_color=C_TEXT, font=(FONT, 11), anchor="w",
        )
        f.opt_ai_unit.set("Auto")
        f.hero_equipment = []
        f.btn_hero_eq = ctk.CTkButton(
            f, text="EQ", width=44, height=30, corner_radius=6,
            fg_color=C_CARD, border_width=1, border_color=C_BORDER_CTRL,
            hover_color=C_SLATE, text_color=C_MUTED, font=(MONO, 10, "bold"),
            command=lambda frame=f: self.edit_hero_equipment(frame),
        )
        f._tip_hero_eq = _Tooltip(f.btn_hero_eq, self._t("tip_hero_eq"))
        if self._attack_mode == "auto_ai":
            f.opt_ai_unit.pack(side="left", padx=3, pady=5, expand=True, fill="x")
        else:
            f.opt_pat.pack(side="left", padx=3, pady=5, expand=True, fill="x")

        # Right-side row actions: [Delay] [▲] [▼] [✕]
        f.btn_delete = ctk.CTkButton(
            f, text="✕", width=28, height=30, corner_radius=6,
            fg_color="transparent", border_width=0, hover_color=C_RED_BG,
            text_color=C_FAINT, font=(FONT, 11),
            command=lambda frame=f: self.delete_slot(frame),
        )
        f.btn_delete.pack(side="right", padx=(4, 6), pady=5)
        f._tip_del = _Tooltip(f.btn_delete, self._t("tip_del_slot"))

        f.btn_down = ctk.CTkButton(
            f, text="▼", width=24, height=28, corner_radius=6,
            fg_color="transparent", hover_color=C_SLATE,
            border_width=1, border_color=C_BORDER_CTRL,
            text_color=C_MUTED, text_color_disabled=C_FAINT,
            font=(FONT, 9),
            command=lambda frame=f: self.move_slot(frame, +1),
        )
        f.btn_down.pack(side="right", padx=(1, 2), pady=5)
        f._tip_down = _Tooltip(f.btn_down, self._t("tip_move_down"))

        f.btn_up = ctk.CTkButton(
            f, text="▲", width=24, height=28, corner_radius=6,
            fg_color="transparent", hover_color=C_SLATE,
            border_width=1, border_color=C_BORDER_CTRL,
            text_color=C_MUTED, text_color_disabled=C_FAINT,
            font=(FONT, 9),
            command=lambda frame=f: self.move_slot(frame, -1),
        )
        f.btn_up.pack(side="right", padx=(4, 1), pady=5)
        f._tip_up = _Tooltip(f.btn_up, self._t("tip_move_up"))

        # Clear readable Delay pill ("Otomatis" / "Auto" or "0.15s")
        f.btn_interval = ctk.CTkButton(
            f, text=self._t("delay_auto"), width=64, height=30, corner_radius=6,
            fg_color=C_CARD, border_width=1, border_color=C_BORDER_CTRL,
            hover_color=C_SLATE, text_color=C_MUTED, font=(MONO, 10),
            command=lambda frame=f: self.set_interval(frame),
        )
        f.btn_interval.pack(side="right", padx=2, pady=5)
        f._tip_delay = _Tooltip(f.btn_interval, self._t("tip_slot_delay"))

        # Bind Hold & Move on grip, slot badge, AND row frame background
        self._bind_slot_drag_handle(f.grip_canvas, f)
        self._bind_slot_drag_handle(f.lbl_num, f)
        self._bind_slot_drag_handle(f, f)

        self.troop_slots.append(f)
        self._update_slot_count()
        self._sync_slot_move_buttons()

        if init_data:
            utype = normalize_unit_type(init_data.get("type", "Empty"))
            f.opt_type.set(utype)
            f.ent_qty.delete(0, "end")
            f.ent_qty.insert(0, str(init_data.get("qty", "1")))
            f.interval_var.set(str(init_data.get("interval", "Default")))
            saved_ai_unit = str(init_data.get("ai_unit", "Auto") or "Auto").strip() or "Auto"
            cur_ai_vals = list(f.opt_ai_unit.cget("values"))
            if saved_ai_unit not in cur_ai_vals:
                f.opt_ai_unit.configure(values=cur_ai_vals + [saved_ai_unit])
            f.opt_ai_unit.set(saved_ai_unit)
            raw_eq = init_data.get("equipment")
            if isinstance(raw_eq, (list, tuple)):
                f.hero_equipment = [str(e).strip() for e in raw_eq if str(e or "").strip()][:2]
            else:
                f.hero_equipment = []
            self._update_interval_button_style(f)
            self._populate_slot_pattern_menu(
                f, desired=init_data.get("pattern", "Default"), warn_missing=warn_missing
            )
        else:
            self._populate_slot_pattern_menu(f, desired="Default", warn_missing=False)

        self._sync_slot_hero_eq_button(f)
        self._refresh_settings_snapshot()
        return f

    def _sync_slot_hero_eq_button(self, frame):
        """Show compact Hero Equipment button only for Hero slots in Auto AI mode."""
        if not hasattr(frame, "btn_hero_eq"):
            return
        try:
            is_hero_ai = (
                self._attack_mode == "auto_ai"
                and str(frame.opt_type.get()).strip() == "Hero"
            )
            eq_list = list(getattr(frame, "hero_equipment", []) or [])[:2]
            if is_hero_ai:
                if eq_list:
                    frame.btn_hero_eq.configure(
                        text=f"{len(eq_list)} EQ",
                        border_color=C_GOLD,
                        text_color=C_GOLD,
                        fg_color=C_INNER,
                    )
                else:
                    frame.btn_hero_eq.configure(
                        text="EQ",
                        border_color=C_BORDER_CTRL,
                        text_color=C_MUTED,
                        fg_color=C_CARD,
                    )
                if not frame.btn_hero_eq.winfo_ismapped():
                    frame.btn_hero_eq.pack(after=frame.opt_ai_unit, side="left", padx=(2, 3), pady=5)
            else:
                if frame.btn_hero_eq.winfo_ismapped():
                    frame.btn_hero_eq.pack_forget()
        except tk.TclError:
            pass

    def edit_hero_equipment(self, frame):
        """Open a compact modal allowing the user to pick up to 2 Hero Equipments (no Supercell API)."""
        hero_name = str(frame.opt_ai_unit.get() if hasattr(frame, "opt_ai_unit") else "Hero").strip() or "Hero"
        hero_low = hero_name.lower()

        hero_key = None
        if "queen" in hero_low or hero_low == "aq":
            hero_key = "archer queen"
        elif "king" in hero_low or hero_low == "bk":
            hero_key = "barbarian king"
        elif "warden" in hero_low or hero_low == "gw":
            hero_key = "grand warden"
        elif "champion" in hero_low or hero_low == "rc":
            hero_key = "royal champion"
        elif "minion" in hero_low or "prince" in hero_low or hero_low == "mp":
            hero_key = "minion prince"

        options = []
        for _k, info in (HERO_EQUIPMENT_DB or {}).items():
            if not isinstance(info, dict):
                continue
            eq_hero = str(info.get("hero", "")).strip().lower()
            eq_name = str(info.get("name", "")).strip()
            if not eq_name:
                continue
            if hero_key is None or eq_hero == hero_key:
                options.append((eq_name, str(info.get("hero", "")).strip()))
        options.sort(key=lambda pair: (pair[1], pair[0]))
        if not options:
            return

        dlg = ctk.CTkToplevel(self)
        dlg.title(self._t("dlg_hero_eq_title", hero=hero_name))
        dlg.geometry("380x420")
        dlg.resizable(False, False)
        dlg.configure(fg_color=C_BG)
        dlg.transient(self)
        dlg.grab_set()

        ctk.CTkLabel(
            dlg, text=self._t("dlg_hero_eq_sub"), font=(FONT, 11),
            text_color=C_MUTED, wraplength=340, justify="left",
        ).pack(anchor="w", padx=16, pady=(14, 8))

        scroll = ctk.CTkScrollableFrame(dlg, fg_color=C_CARD, corner_radius=8)
        scroll.pack(fill="both", expand=True, padx=16, pady=(0, 10))

        current_set = {e.lower() for e in (getattr(frame, "hero_equipment", []) or [])}
        vars_list = []

        def _on_toggle(var_ref):
            selected_now = [v for _, v in vars_list if v.get()]
            if len(selected_now) > 2:
                var_ref.set(False)
                messagebox.showinfo(self._t("dlg_info_title"), self._t("dlg_hero_eq_max"), parent=dlg)

        for eq_name, eq_hero_lbl in options:
            v = tk.BooleanVar(value=(eq_name.lower() in current_set))
            lbl = eq_name if hero_key is not None else f"{eq_name} ({eq_hero_lbl})"
            cb = ctk.CTkCheckBox(
                scroll, text=lbl, variable=v, font=(FONT, 11),
                text_color=C_TEXT, fg_color=C_GOLD, hover_color=C_GOLD_H,
                command=lambda vr=v: _on_toggle(vr),
            )
            cb.pack(anchor="w", padx=8, pady=4)
            vars_list.append((eq_name, v))

        btn_row = ctk.CTkFrame(dlg, fg_color="transparent")
        btn_row.pack(fill="x", padx=16, pady=(0, 14))

        def _clear_eq():
            frame.hero_equipment = []
            self._sync_slot_hero_eq_button(frame)
            self._refresh_settings_snapshot()
            self._persist_last_slots(write=True)
            dlg.destroy()

        def _save_eq():
            chosen = [nm for nm, vr in vars_list if vr.get()][:2]
            frame.hero_equipment = chosen
            self._sync_slot_hero_eq_button(frame)
            self._refresh_settings_snapshot()
            self._persist_last_slots(write=True)
            dlg.destroy()

        ctk.CTkButton(
            btn_row, text=self._t("btn_hero_eq_clear"), width=100, height=30,
            fg_color=C_SLATE, hover_color=C_SLATE_H, text_color=C_TEXT,
            font=(FONT, 11), command=_clear_eq,
        ).pack(side="left")
        ctk.CTkButton(
            btn_row, text=self._t("btn_save"), width=90, height=30,
            fg_color=C_GREEN, hover_color=C_GREEN_H, text_color="#FFFFFF",
            font=(FONT, 11, "bold"), command=_save_eq,
        ).pack(side="right")
        ctk.CTkButton(
            btn_row, text=self._t("btn_cancel"), width=80, height=30,
            fg_color="transparent", border_width=1, border_color=C_BORDER_CTRL,
            hover_color=C_SLATE, text_color=C_MUTED, font=(FONT, 11),
            command=dlg.destroy,
        ).pack(side="right", padx=(0, 6))

    def _on_slot_type_change(self, frame):
        cur_pat = frame.opt_pat.get()
        unit_type = frame.opt_type.get()
        files = list_patterns_for_type(unit_type)
        keep = cur_pat if cur_pat in files else "Default"
        self._populate_slot_pattern_menu(frame, desired=keep, warn_missing=False)
        self._sync_slot_hero_eq_button(frame)
        self._refresh_settings_snapshot()

    def _on_slot_pattern_change(self, frame):
        self._validate_slot_pattern_style(frame, warn_missing=False)
        self._refresh_settings_snapshot()

    def _on_slot_ai_unit_change(self, frame):
        self._sync_slot_hero_eq_button(frame)
        self._refresh_settings_snapshot()

    def _populate_slot_pattern_menu(self, frame, desired=None, warn_missing=False):
        unit_type = frame.opt_type.get()
        files = list_patterns_for_type(unit_type)
        opts = ["Default"] + files
        target_pat = desired if desired is not None else frame.opt_pat.get()
        if target_pat and target_pat != "Default" and target_pat not in opts:
            opts.append(target_pat)
        frame.opt_pat.configure(values=opts)
        frame.opt_pat.set(target_pat if target_pat in opts else "Default")
        self._validate_slot_pattern_style(frame, warn_missing=warn_missing)

    def _validate_slot_pattern_style(self, frame, warn_missing=False):
        unit_type = frame.opt_type.get()
        pat = frame.opt_pat.get()
        missing = (self._attack_mode != "auto_ai") and (not pattern_exists(unit_type, pat))
        slot_idx = self.troop_slots.index(frame) if frame in self.troop_slots else -1
        calibrated = getattr(self.logic, "slot_coords", None) or []
        uncalibrated = bool(calibrated) and slot_idx >= len(calibrated)

        if missing or uncalibrated:
            frame.configure(border_width=1, border_color=C_RED)
        else:
            frame.configure(border_width=1, border_color=C_DIVIDER)

        if missing:
            frame.opt_pat.configure(fg_color=C_RED_BG, text_color=C_RED_TXT)
            if warn_missing:
                idx = slot_idx + 1 if slot_idx >= 0 else "?"
                self.log(self._t("log_slot_missing_pat", idx=idx, pat=pat))
        else:
            frame.opt_pat.configure(fg_color=C_CARD, text_color=C_TEXT)

        try:
            frame.lbl_num.configure(text_color=C_RED_TXT if uncalibrated else C_ACCENT)
        except (AttributeError, tk.TclError):
            pass
        if uncalibrated and warn_missing:
            self.log(
                self._t("log_slot_uncalibrated", idx=slot_idx + 1, limit=len(calibrated))
            )

    def _update_interval_button_style(self, frame):
        raw = frame.interval_var.get()
        is_custom = raw != "Default"
        if is_custom:
            label = f"{raw}s"
            frame.btn_interval.configure(
                text=label, fg_color=C_ACC_BG, border_color=C_ACCENT, text_color=C_ACCENT,
            )
        else:
            frame.btn_interval.configure(
                text=self._t("delay_auto"), fg_color=C_CARD,
                border_color=C_BORDER_CTRL, text_color=C_MUTED,
            )

    def _update_slot_count(self):
        self.lbl_slot_count.configure(
            text=f"{len(self.troop_slots)} / {self._effective_slot_limit()}"
        )
        self._sync_empty_slots_state()

    def _sync_empty_slots_state(self):
        try:
            if len(self.troop_slots) == 0:
                if not self._empty_slots_frame.winfo_ismapped():
                    self._empty_slots_frame.pack(fill="both", expand=True, padx=12, pady=8)
            else:
                if self._empty_slots_frame.winfo_ismapped():
                    self._empty_slots_frame.pack_forget()
        except (AttributeError, tk.TclError):
            pass

    def set_interval(self, frame):
        var = frame.interval_var
        current = var.get()
        cur_disp = self._t("delay_auto") if current == "Default" else f"{current}s"
        val = self._prompt_name(
            title=self._t("dlg_delay_title"),
            prompt=self._t("dlg_delay_prompt", current=cur_disp),
            default="" if current == "Default" else current,
        )
        if val is not None:
            cleaned = val.strip()
            if cleaned == "":
                var.set("Default")
                self._update_interval_button_style(frame)
                self._refresh_settings_snapshot()
                self.log(self._t("log_interval_auto"))
            else:
                try:
                    num = float(cleaned.replace(",", "."))
                    if num < 0 or not math.isfinite(num):
                        raise ValueError
                    formatted = f"{num:g}"
                    var.set(formatted)
                    self._update_interval_button_style(frame)
                    self._refresh_settings_snapshot()
                    self.log(self._t("log_interval_custom", val=formatted))
                except ValueError:
                    messagebox.showerror(self._t("dlg_error_title"), self._t("dlg_delay_invalid"))

    def _sync_slot_move_buttons(self):
        """Disable up on first slot and down on last slot (proper disabled semantics)."""
        total = len(self.troop_slots)
        for i, f in enumerate(self.troop_slots):
            can_up = i > 0
            can_down = i < total - 1
            try:
                f.btn_up.configure(
                    state="normal" if can_up else "disabled",
                    text_color=C_MUTED if can_up else C_FAINT,
                    border_color=C_BORDER_CTRL if can_up else C_BORDER,
                )
                f.btn_down.configure(
                    state="normal" if can_down else "disabled",
                    text_color=C_MUTED if can_down else C_FAINT,
                    border_color=C_BORDER_CTRL if can_down else C_BORDER,
                )
            except (AttributeError, tk.TclError):
                pass

    def move_slot(self, frame, delta: int) -> bool:
        """Move a slot up (delta < 0) or down (delta > 0) by delta positions."""
        if frame not in self.troop_slots:
            return False
        old_idx = self.troop_slots.index(frame)
        return self.move_slot_to(frame, old_idx + int(delta))

    def move_slot_to(self, frame, target_idx: int) -> bool:
        """Atomically move a slot frame to target_idx without unmapping it (preserves drag grab)."""
        if frame not in self.troop_slots:
            return False
        total = len(self.troop_slots)
        target_idx = int(target_idx)
        old_idx = self.troop_slots.index(frame)
        if not (0 <= target_idx < total) or target_idx == old_idx:
            return False

        self.troop_slots.pop(old_idx)
        self.troop_slots.insert(target_idx, frame)

        # Atomic in-place Tk pack reorder (no pack_forget -> zero flicker, never drops <B1-Motion>)
        if target_idx == 0 and len(self.troop_slots) > 1:
            frame.pack(before=self.troop_slots[1], fill="x", pady=3, padx=4)
        elif target_idx > 0:
            frame.pack(after=self.troop_slots[target_idx - 1], fill="x", pady=3, padx=4)

        for i, f in enumerate(self.troop_slots):
            f.lbl_num.configure(text=f"S{i + 1}")
            if f is not self._drag_slot:
                self._validate_slot_pattern_style(f, warn_missing=False)

        self._sync_slot_move_buttons()
        self._refresh_settings_snapshot()
        if self._drag_slot is frame:
            self._update_drag_ghost_text(frame)
        return True

    def _bind_slot_drag_handle(self, widget, frame):
        widget.bind("<ButtonPress-1>", lambda e, f=frame: self._on_slot_drag_start(f, e), add="+")
        widget.bind("<B1-Motion>", lambda e, f=frame: self._on_slot_drag_motion(f, e), add="+")
        widget.bind("<ButtonRelease-1>", lambda e, f=frame: self._on_slot_drag_end(f, e), add="+")

    def _set_grip_color(self, frame, color: str):
        try:
            frame.grip_canvas.itemconfigure("dot", fill=color, outline=color)
        except (AttributeError, tk.TclError):
            pass

    def _format_drag_ghost_text(self, frame) -> str:
        idx = self.troop_slots.index(frame) + 1 if frame in self.troop_slots else 1
        utype = frame.opt_type.get()
        qty = frame.ent_qty.get() or "1"
        pat = (
            frame.opt_ai_unit.get()
            if (self._attack_mode == "auto_ai" and hasattr(frame, "opt_ai_unit"))
            else frame.opt_pat.get()
        )
        raw_int = frame.interval_var.get()
        delay_lbl = self._t("delay_auto") if raw_int == "Default" else f"{raw_int}s"
        return f"⋮⋮   S{idx}   |   {utype} x{qty}   |   {pat}   ({delay_lbl})"

    def _update_drag_ghost_text(self, frame):
        if self._drag_ghost_label is not None:
            try:
                self._drag_ghost_label.configure(text=self._format_drag_ghost_text(frame))
            except tk.TclError:
                pass

    def _show_drag_ghost(self, frame, y_root: int):
        self._destroy_drag_ghost()
        try:
            win = tk.Toplevel(self)
            win.wm_overrideredirect(True)
            win.wm_attributes("-topmost", True)
            try:
                win.wm_attributes("-alpha", 0.92)
            except tk.TclError:
                pass
            win.configure(bg=C_ACCENT)

            inner = tk.Frame(win, bg=C_SLATE)
            inner.pack(padx=2, pady=2, fill="both", expand=True)

            lbl = tk.Label(
                inner,
                text=self._format_drag_ghost_text(frame),
                bg=C_SLATE,
                fg=C_TEXT,
                font=(FONT, 10, "bold"),
                anchor="w",
                padx=12,
                pady=8,
            )
            lbl.pack(fill="both", expand=True)

            w = max(320, frame.winfo_width())
            x = frame.winfo_rootx()
            y = int(y_root) - 18
            win.wm_geometry(f"{w}x36+{x}+{y}")
            self._drag_ghost = win
            self._drag_ghost_label = lbl
        except tk.TclError:
            self._drag_ghost = None
            self._drag_ghost_label = None

    def _move_drag_ghost(self, frame, y_root: int):
        if self._drag_ghost is None:
            return
        try:
            if not self._drag_ghost.winfo_exists():
                self._drag_ghost = None
                self._drag_ghost_label = None
                return
            w = max(320, frame.winfo_width())
            x = frame.winfo_rootx()
            min_y = self.slot_container.winfo_rooty() - 6
            max_y = self.slot_container.winfo_rooty() + self.slot_container.winfo_height() - 30
            y = max(min_y, min(max_y, int(y_root) - 18))
            self._drag_ghost.wm_geometry(f"{w}x36+{x}+{y}")
        except tk.TclError:
            pass

    def _destroy_drag_ghost(self):
        if self._drag_ghost is not None:
            try:
                if self._drag_ghost.winfo_exists():
                    self._drag_ghost.destroy()
            except tk.TclError:
                pass
            self._drag_ghost = None
            self._drag_ghost_label = None

    def _cleanup_drag_state(self):
        if self._drag_hold_after_id is not None:
            try:
                self.after_cancel(self._drag_hold_after_id)
            except tk.TclError:
                pass
            self._drag_hold_after_id = None
        if self._drag_scroll_after_id is not None:
            try:
                self.after_cancel(self._drag_scroll_after_id)
            except tk.TclError:
                pass
            self._drag_scroll_after_id = None
        self._destroy_drag_ghost()
        active = self._drag_slot
        self._drag_slot = None
        self._drag_pending = None
        if active is not None and active in self.troop_slots:
            try:
                active.configure(fg_color=C_INNER)
                active.grip_canvas.configure(bg=C_INNER)
            except (AttributeError, tk.TclError):
                pass
            self._set_grip_color(active, C_FAINT)
            self._validate_slot_pattern_style(active, warn_missing=False)

    def _on_slot_drag_start(self, frame, event=None):
        if frame not in self.troop_slots or len(self.troop_slots) < 2:
            self._cleanup_drag_state()
            return
        self._cleanup_drag_state()
        start_x = getattr(event, "x_root", 0)
        start_y = getattr(event, "y_root", 0)
        self._drag_pending = {
            "frame": frame,
            "start_x": start_x,
            "start_y": start_y,
            "origin_idx": self.troop_slots.index(frame),
        }
        self._drag_last_y = start_y
        try:
            self._drag_hold_after_id = self.after(140, lambda f=frame: self._activate_slot_drag(f))
        except tk.TclError:
            self._drag_hold_after_id = None

    def _activate_slot_drag(self, frame):
        if self._drag_hold_after_id is not None:
            try:
                self.after_cancel(self._drag_hold_after_id)
            except tk.TclError:
                pass
            self._drag_hold_after_id = None
        if self._closing or not self._drag_pending or self._drag_pending.get("frame") is not frame:
            return
        if frame not in self.troop_slots:
            self._cleanup_drag_state()
            return
        self._drag_slot = frame
        try:
            frame.configure(fg_color=C_ACC_BG, border_width=2, border_color=C_ACCENT)
            frame.grip_canvas.configure(bg=C_ACC_BG)
        except (AttributeError, tk.TclError):
            pass
        self._set_grip_color(frame, C_ACCENT)
        self._show_drag_ghost(frame, self._drag_last_y)
        self._drag_auto_scroll_tick()

    def _reorder_dragged_slot_for_y(self, y_root: int):
        frame = self._drag_slot
        if frame is None or frame not in self.troop_slots or len(self.troop_slots) < 2:
            return
        target_idx = 0
        for i, slot_f in enumerate(self.troop_slots):
            try:
                mid_y = slot_f.winfo_rooty() + (slot_f.winfo_height() / 2.0)
            except tk.TclError:
                return
            if y_root > mid_y:
                target_idx = i + 1
        old_idx = self.troop_slots.index(frame)
        if target_idx > old_idx:
            target_idx -= 1
        target_idx = max(0, min(len(self.troop_slots) - 1, target_idx))
        if target_idx != old_idx:
            if self.move_slot_to(frame, target_idx):
                try:
                    self.slot_container.update_idletasks()
                except tk.TclError:
                    pass

    def _drag_auto_scroll_tick(self):
        self._drag_scroll_after_id = None
        if self._drag_slot is None or self._closing:
            return
        try:
            top = self.slot_container.winfo_rooty()
            height = self.slot_container.winfo_height()
            bottom = top + height
            canvas = getattr(self.slot_container, "_parent_canvas", None)
            if canvas is not None and height > 60:
                if self._drag_last_y < top + 28:
                    canvas.yview_scroll(-1, "units")
                    self._reorder_dragged_slot_for_y(self._drag_last_y)
                elif self._drag_last_y > bottom - 28:
                    canvas.yview_scroll(1, "units")
                    self._reorder_dragged_slot_for_y(self._drag_last_y)
            self._drag_scroll_after_id = self.after(60, self._drag_auto_scroll_tick)
        except tk.TclError:
            self._drag_scroll_after_id = None

    def _on_slot_drag_motion(self, frame, event):
        y_root = getattr(event, "y_root", self._drag_last_y)
        self._drag_last_y = y_root
        if self._drag_slot is None:
            if (
                self._drag_pending
                and self._drag_pending.get("frame") is frame
                and abs(y_root - self._drag_pending.get("start_y", y_root)) >= 4
            ):
                self._activate_slot_drag(frame)
            else:
                return
        if self._drag_slot is not frame:
            return
        self._move_drag_ghost(frame, y_root)
        self._reorder_dragged_slot_for_y(y_root)

    def _on_slot_drag_end(self, frame, _event=None):
        if self._drag_slot is frame or (self._drag_pending and self._drag_pending.get("frame") is frame):
            self._cleanup_drag_state()

    def _cancel_slot_drag(self, _event=None):
        if self._drag_slot is None and self._drag_pending is None:
            return
        frame = self._drag_slot or (self._drag_pending.get("frame") if self._drag_pending else None)
        origin_idx = self._drag_pending.get("origin_idx") if self._drag_pending else None
        self._cleanup_drag_state()
        if frame is not None and origin_idx is not None and frame in self.troop_slots:
            self.move_slot_to(frame, origin_idx)

    def delete_slot(self, frame):
        if self._drag_slot is frame or (self._drag_pending and self._drag_pending.get("frame") is frame):
            self._cleanup_drag_state()
        frame.destroy()
        if frame in self.troop_slots:
            self.troop_slots.remove(frame)
        for i, f in enumerate(self.troop_slots):
            f.lbl_num.configure(text=f"S{i + 1}")
            self._validate_slot_pattern_style(f, warn_missing=False)
        self._update_slot_count()
        self._sync_slot_move_buttons()
        self._refresh_settings_snapshot()

    def refresh_all_slot_menus(self):
        for f in self.troop_slots:
            self._populate_slot_pattern_menu(f, desired=f.opt_pat.get(), warn_missing=False)

    # ---------- PROFIL ----------

    def refresh_profiles(self):
        files = sorted(
            f[:-5] for f in os.listdir("profiles") if f.lower().endswith(".json")
        )
        placeholder = self._profile_placeholder()
        self.profile_menu.configure(values=[placeholder] + files)
        if self._selected_profile and self._selected_profile in files:
            self.profile_menu.set(self._selected_profile)
        else:
            self._selected_profile = None
            self.profile_menu.set(placeholder)
        self._sync_action_button_states()

    def save_profile(self):
        cur = self._selected_profile or ""
        raw_name = self._prompt_name(
            title=self._t("dlg_save_profile_title"),
            prompt=self._t("dlg_save_profile_prompt"),
            default=cur,
        )
        if raw_name is None:
            return
        name = sanitize_filename(raw_name)
        if not name:
            messagebox.showerror(
                self._t("dlg_invalid_name_title"),
                self._t("dlg_invalid_profile_msg"),
            )
            return
        slots_data = self._serialize_current_slots()
        with open(os.path.join("profiles", f"{name}.json"), "w", encoding="utf-8") as f:
            json.dump(slots_data, f, indent=4)
        self._selected_profile = name
        self.refresh_profiles()
        self._persist_last_slots(write=True)
        self.log(self._t("log_profile_saved", name=name))

    def delete_profile(self):
        sel = self.profile_menu.get()
        if not sel or sel in ("Pilih Profil...", "Select Profile..."):
            messagebox.showinfo(self._t("dlg_info_title"), self._t("dlg_pick_profile_del"))
            return
        if not messagebox.askyesno(
            self._t("dlg_del_profile_title"),
            self._t("dlg_del_profile_confirm", name=sel),
        ):
            return
        path = os.path.join("profiles", f"{sel}.json")
        if os.path.exists(path):
            try:
                os.remove(path)
                self._selected_profile = None
                self.refresh_profiles()
                if self.config["Settings"].get("last_profile", "") == sel:
                    self._persist_last_slots(write=True)
                self.log(self._t("log_profile_deleted", name=sel))
            except OSError as exc:
                self.log(self._t("log_profile_del_fail", name=sel, err=exc))

    def load_profile(self, name):
        if not name or name in ("Pilih Profil...", "Select Profile..."):
            self._selected_profile = None
            self._sync_action_button_states()
            return
        path = os.path.join("profiles", f"{name}.json")
        if not os.path.exists(path):
            self.log(self._t("log_profile_missing", name=name))
            return
        try:
            with open(path, "r", encoding="utf-8") as f:
                slots_data = json.load(f)
            if not isinstance(slots_data, list):
                raise ValueError("Invalid profile slot list.")
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            self.log(self._t("log_profile_load_fail", name=name, err=exc))
            messagebox.showerror(
                self._t("dlg_profile_broken_title"),
                self._t("dlg_profile_broken_msg", name=name, err=exc),
            )
            return

        for frame in list(self.troop_slots):
            self.delete_slot(frame)

        missing_count = 0
        for s_data in slots_data[:MAX_SLOTS]:
            if not isinstance(s_data, dict):
                continue
            frame = self.add_new_slot(init_data=s_data, warn_missing=True)
            if frame and not pattern_exists(frame.opt_type.get(), frame.opt_pat.get()):
                missing_count += 1

        self._refresh_settings_snapshot()
        self._selected_profile = name
        if name in self.profile_menu.cget("values"):
            self.profile_menu.set(name)
        self._persist_last_slots(write=True)
        self._sync_action_button_states()
        if missing_count:
            self.log(self._t("log_profile_loaded_missing", name=name, count=missing_count))
        else:
            self.log(self._t("log_profile_loaded", name=name))

    # ---------- PATTERN RECORDER ----------

    def on_pattern_change(self, choice):
        self._pattern_sel[self.active_record_category] = choice
        self._update_saved_pattern_preview()
        self._sync_action_button_states()

    def switch_category(self, cat):
        """Ganti kategori aktif; pattern menu & preview mengikuti."""
        if cat == "Spell":
            cat = "Spells"
        self.active_record_category = cat
        files = list_patterns_for_type(cat)
        sel = self._set_menu_values(self.pattern_menu, files, keep=self._pattern_sel.get(cat))
        self._pattern_sel[cat] = sel
        self.lbl_saved_count.configure(text=self._t("lbl_files_count", n=len(files)))
        self._refresh_preview()
        self._update_saved_pattern_preview()
        self._sync_action_button_states()

    def _update_saved_pattern_preview(self):
        cat = self.active_record_category
        sel = self.pattern_menu.get()
        if not sel or sel == "Default":
            self.lbl_saved_preview.configure(
                text=self._t("saved_preview_hint"),
                text_color=C_FAINT,
            )
            return
        folder = resolve_strategy_folder(cat)
        path = os.path.join(folder, f"{sel}.json") if folder else ""
        if not os.path.isfile(path):
            self.lbl_saved_preview.configure(
                text=self._t("saved_preview_missing", sel=sel),
                text_color=C_RED_TXT,
            )
            return
        try:
            with open(path, "r", encoding="utf-8") as f:
                pts = json.load(f)
            if isinstance(pts, list) and pts:
                sample = "  ".join(f"({p.get('x', 0)},{p.get('y', 0)})" for p in pts[:4])
                more = self._t("saved_preview_more", n=len(pts) - 4) if len(pts) > 4 else ""
                self.lbl_saved_preview.configure(
                    text=self._t("saved_preview_summary", sel=sel, n=len(pts), sample=sample, more=more),
                    text_color=C_MUTED,
                )
            else:
                self.lbl_saved_preview.configure(
                    text=self._t("saved_preview_empty", sel=sel),
                    text_color=C_FAINT,
                )
        except (OSError, json.JSONDecodeError):
            self.lbl_saved_preview.configure(
                text=self._t("saved_preview_error", sel=sel),
                text_color=C_RED_TXT,
            )

    def _refresh_preview(self):
        cat = self.active_record_category
        pts = self.temp_records[cat]
        self.preview_box.configure(state="normal")
        self.preview_box.delete("1.0", "end")
        if not pts:
            self.preview_box.insert("end", self._t("preview_empty", cat=cat))
            self.lbl_pt_count.configure(text=self._t("lbl_pts_count", n=0), text_color=C_MUTED)
        else:
            for i, p in enumerate(pts, 1):
                self.preview_box.insert("end", f"  {i:2d}.   X = {p['x']:<5}  Y = {p['y']}\n")
            self.lbl_pt_count.configure(text=self._t("lbl_pts_count", n=len(pts)), text_color=C_ACCENT)
        self.preview_box.configure(state="disabled")

    def trigger_popup(self):
        self._dispatch_ui(lambda: self.open_visual_picker(self.active_record_category))

    def open_visual_picker(self, category):
        if self._capturing_picker:
            return
        if not self.adb.device_id:
            self.log(self._t("log_picker_no_dev"))
            return
        self._capturing_picker = True
        self.log(self._t("log_picker_capturing", cat=category))

        def _capture():
            try:
                img_path = self.adb.capture_screen("temp_screen.png")
                if not img_path or not os.path.exists(img_path):
                    self.log(self._t("log_picker_cap_fail"))
                    return
                self._dispatch_ui(lambda c=category, p=img_path: self._show_picker_window(c, p))
            finally:
                self._capturing_picker = False

        threading.Thread(target=_capture, daemon=True).start()

    def _show_picker_window(self, category: str, img_path: str):
        if self._closing:
            return
        if self.picker_win is not None:
            try:
                if self.picker_win.winfo_exists():
                    self.picker_win.destroy()
            except Exception:
                pass

        self.picker_win = ctk.CTkToplevel(self, fg_color=C_BG)
        self.picker_win.title(self._t("picker_title", cat=category))
        self.picker_win.attributes("-topmost", True)
        self.picker_win.focus_force()

        top = ctk.CTkFrame(self.picker_win, fg_color="transparent")
        top.pack(fill="x", padx=14, pady=(12, 4))
        ctk.CTkLabel(
            top, text=self._t("picker_title", cat=category), font=(FONT, 14, "bold"), text_color=C_TEXT
        ).pack(side="left")
        ctk.CTkLabel(
            top, text=self._t("picker_hint"),
            font=(FONT, 11), text_color=C_MUTED,
        ).pack(side="right")

        img = Image.open(img_path)
        self._picker_img_size = (img.width, img.height)
        max_w = int(self.winfo_screenwidth() * 0.72)
        max_h = int(self.winfo_screenheight() * 0.62)
        scale = min(1.0, max_w / img.width, max_h / img.height)
        self._picker_scale = scale
        disp_w, disp_h = int(img.width * scale), int(img.height * scale)
        if scale < 1.0:
            img = img.resize((disp_w, disp_h), Image.LANCZOS)

        self.tk_img = ImageTk.PhotoImage(img)
        self.canvas = tk.Canvas(
            self.picker_win, width=disp_w, height=disp_h,
            cursor="crosshair", bg=C_CONSOLE, highlightthickness=1,
            highlightbackground=C_BORDER,
        )
        self.canvas.pack(padx=14, pady=6)
        self.canvas.create_image(0, 0, anchor="nw", image=self.tk_img)
        self.canvas.bind("<ButtonRelease-1>", self.on_canvas_click)
        self.canvas.bind("<Button-3>", self.on_canvas_undo)

        self._redraw_picker_markers()

        foot = ctk.CTkFrame(self.picker_win, fg_color="transparent")
        foot.pack(pady=(6, 14))
        ctk.CTkButton(
            foot, text=self._t("picker_btn_undo"), fg_color=C_INNER, hover_color=C_SLATE,
            border_width=1, border_color=C_BORDER, text_color=C_MUTED,
            font=(FONT, 11), height=34, width=142, corner_radius=7,
            command=self.on_canvas_undo,
        ).pack(side="left", padx=(0, 8))
        ctk.CTkButton(
            foot, text=self._t("picker_btn_done"), fg_color=C_GREEN, hover_color=C_GREEN_H,
            text_color="#FFFFFF", font=(FONT, 12, "bold"), height=34, width=136,
            corner_radius=7, command=self.picker_win.destroy,
        ).pack(side="left")

    def _redraw_picker_markers(self):
        if self.picker_win is None:
            return
        try:
            if not self.picker_win.winfo_exists():
                return
        except tk.TclError:
            return

        self.canvas.delete("marker")
        cat = self.active_record_category
        scale = self._picker_scale
        img_w, img_h = self._picker_img_size
        r = 9
        for num, pt in enumerate(self.temp_records[cat], 1):
            px = pt["x"] * (img_w / CANON_W) * scale
            py = pt["y"] * (img_h / CANON_H) * scale
            self.canvas.create_oval(
                px - r, py - r, px + r, py + r,
                fill=C_RED, outline=C_ACCENT, width=2, tags="marker",
            )
            self.canvas.create_text(
                px, py - 16, text=str(num),
                fill=C_ACCENT, font=(FONT, 10, "bold"), tags="marker",
            )

    def on_canvas_click(self, event):
        cat = self.active_record_category
        scale = self._picker_scale
        img_w, img_h = self._picker_img_size
        dx = (event.x / scale) * (CANON_W / img_w)
        dy = (event.y / scale) * (CANON_H / img_h)
        cx = max(0, min(CANON_W, int(round(dx))))
        cy = max(0, min(CANON_H, int(round(dy))))
        self.temp_records[cat].append({"x": cx, "y": cy})
        self._redraw_picker_markers()
        self._refresh_preview()

    def on_canvas_undo(self, _event=None):
        cat = self.active_record_category
        if self.temp_records[cat]:
            self.temp_records[cat].pop()
            self._redraw_picker_markers()
            self._refresh_preview()

    def reset_record(self):
        cat = self.active_record_category
        self.temp_records[cat] = []
        self._redraw_picker_markers()
        self.log(self._t("log_record_reset", cat=cat))
        self._refresh_preview()

    def save_record(self):
        cat = self.active_record_category
        if not self.temp_records[cat]:
            messagebox.showinfo(self._t("dlg_empty_record_title"), self._t("dlg_empty_record_msg"))
            return
        default_name = f"{cat}_{time.strftime('%m%d_%H%M%S')}"
        raw_name = self._prompt_name(
            title=self._t("dlg_save_pattern_title", cat=cat),
            prompt=self._t("dlg_save_pattern_prompt", cat=cat, n=len(self.temp_records[cat])),
            default=default_name,
        )
        if raw_name is None:
            return
        name = sanitize_filename(raw_name)
        if not name:
            messagebox.showerror(
                self._t("dlg_invalid_name_title"),
                self._t("dlg_invalid_pattern_msg"),
            )
            return

        folder = resolve_strategy_folder(cat) or os.path.join("strategies", cat)
        os.makedirs(folder, exist_ok=True)
        out_path = os.path.join(folder, f"{name}.json")
        if os.path.exists(out_path):
            if not messagebox.askyesno(
                self._t("dlg_overwrite_pattern_title"),
                self._t("dlg_overwrite_pattern_confirm", name=name),
            ):
                return
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(self.temp_records[cat], f, indent=4)
        self.log(self._t("log_pattern_saved", cat=cat, name=name, n=len(self.temp_records[cat])))
        self.temp_records[cat] = []
        self._redraw_picker_markers()
        self._refresh_preview()
        self.refresh_all_slot_menus()
        files = list_patterns_for_type(cat)
        sel = self._set_menu_values(self.pattern_menu, files, keep=name)
        self._pattern_sel[cat] = sel
        self.lbl_saved_count.configure(text=self._t("lbl_files_count", n=len(files)))
        self._update_saved_pattern_preview()
        self._sync_action_button_states()

    def delete_strategy_file(self):
        cat = self.active_record_category
        sel = self.pattern_menu.get()
        if sel == "Default":
            return
        if not messagebox.askyesno(
            self._t("dlg_del_pattern_title"),
            self._t("dlg_del_pattern_confirm", name=sel, cat=cat),
        ):
            return
        folder = resolve_strategy_folder(cat)
        path = os.path.join(folder, f"{sel}.json") if folder else ""
        if os.path.exists(path):
            os.remove(path)
            self.log(self._t("log_pattern_deleted", name=sel))
            self._pattern_sel.pop(cat, None)
            files = list_patterns_for_type(cat)
            new_sel = self._set_menu_values(self.pattern_menu, files)
            self._pattern_sel[cat] = new_sel
            self.lbl_saved_count.configure(text=self._t("lbl_files_count", n=len(files)))
            self._update_saved_pattern_preview()
            self._sync_action_button_states()
            self.refresh_all_slot_menus()

    # ---------- BOT CONTROL & THREAD-SAFE SETTINGS ----------

    def start_bot(self):
        if not self.adb.device_id:
            self.log(self._t("log_start_no_dev"))
            messagebox.showerror(
                self._t("dlg_no_device_title"),
                self._t("dlg_no_device_msg"),
            )
            return
        if not self.bot_running:
            self._refresh_settings_snapshot()
            self._persist_last_slots(write=True)
            active_slots_count, total_units, calib_count = self._summarize_active_slots(
                self.get_current_settings().get("slots", [])
            )
            mode_label = "Auto AI" if self._attack_mode == "auto_ai" else "Manual"
            self.log(
                self._t(
                    "log_active_army_summary",
                    mode=mode_label,
                    slots=active_slots_count,
                    units=total_units,
                )
            )
            if active_slots_count == 1 and total_units == 1 and calib_count >= 3:
                self.log(self._t("log_single_slot_warning", calib=calib_count))
            self.bot_running = True
            self._session_started_at = time.time()
            self.btn_start.configure(
                fg_color=C_SLATE, hover_color=C_SLATE_H, text_color=C_TEXT,
                text=self._t("btn_bot_running"),
            )
            self.btn_stop.configure(
                state="normal", fg_color=C_RED_BG, hover_color=C_RED,
                border_color=C_RED, text_color=C_RED_TXT,
            )
            if self._attack_mode == "auto_ai":
                self._maybe_warmup_yolo()
            self.set_engine_state("DETECT_SCREEN")
            if self._timer_after_id is None:
                self._tick_timer()
            threading.Thread(target=self._run_engine, daemon=True).start()

    def _run_engine(self):
        try:
            BotEngine(self).run()
        except Exception as exc:
            self.log(self._t("log_engine_crash", err=exc))
        finally:
            if self.bot_running:
                self.on_bot_stopped()

    def stop_bot(self):
        if not self.bot_running:
            return
        self.bot_running = False
        self._handle_bot_stopped()
        self.log(self._t("log_bot_stopped"))

    def _refresh_settings_snapshot(self):
        """Read all widgets on the main thread and update the lock-protected snapshot."""
        if not self._ui_ready or self._closing:
            return
        attack_mode = self._attack_mode
        active_slots = []
        for f in self.troop_slots:
            slot_item = {
                "type": f.opt_type.get(),
                "qty": f.ent_qty.get(),
                "pattern": f.opt_pat.get(),
                "interval": f.interval_var.get(),
            }
            ai_unit = f.opt_ai_unit.get() if hasattr(f, "opt_ai_unit") else "Auto"
            if attack_mode == "auto_ai" or (ai_unit and ai_unit != "Auto"):
                slot_item["ai_unit"] = ai_unit
            eq_vals = list(getattr(f, "hero_equipment", []) or [])
            if eq_vals and slot_item["type"] == "Hero":
                slot_item["equipment"] = eq_vals[:2]
            active_slots.append(slot_item)

        snap = {
            "min_gold": parse_number(self.ent_gold.get()),
            "min_elixir": parse_number(self.ent_elixir.get()),
            "min_dark": parse_number(self.ent_dark.get()),
            "loot_mode": self.loot_mode_val.get(),
            "slots": active_slots,
            "surrender": self.surrender_val.get(),
            "ability_delay": self.ability_val.get(),
            "max_attacks": parse_number(self.ent_max_atk.get()),
            "reward_mode": self._get_reward_mode_canonical(),
            "auto_zoom_out": bool(self.auto_zoom_out_var.get()),
            "reload_delay": self.reload_val.get(),
            "attack_mode": attack_mode,
            "ai_provider": self._ai_provider,
            "ai_model": self._get_ai_model_value(),
            "ai_endpoint": self._get_ai_endpoint_value(),
            "ai_fallback": self._ai_fallback,
        }
        with self._settings_lock:
            self._settings_snapshot = snap

    def get_current_settings(self) -> dict:
        """Thread-safe settings getter. Never touches Tk widgets from background threads."""
        if threading.current_thread() is threading.main_thread() and self._ui_ready:
            self._refresh_settings_snapshot()
        with self._settings_lock:
            return copy.deepcopy(self._settings_snapshot)


if __name__ == "__main__":
    app = CoCMasterUI()
    app.mainloop()
