<div align="center">

<img src="assets/app_logo.png" alt="COC Auto Farm Logo" width="112" height="112" />

# COC Auto Farm v3

**High-speed Clash of Clans farming automation built with Python, ADB, OpenCV, Tesseract OCR, and a modern dark-mode CustomTkinter desktop UI.**

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![OpenCV](https://img.shields.io/badge/OpenCV-Vision-5C3EE8?logo=opencv&logoColor=white)](https://opencv.org/)
[![Tesseract OCR](https://img.shields.io/badge/Tesseract-OCR-4285F4?logo=google&logoColor=white)](https://github.com/UB-Mannheim/tesseract/wiki)
[![UI](https://img.shields.io/badge/UI-CustomTkinter%20%7C%20ID%20%2F%20EN-167E52)](#bilingual-desktop-ui)
[![Tests](https://img.shields.io/badge/Tests-51%20Passed-4ADE80)](#testing)

</div>

---

## Overview

**COC Auto Farm v3** automates the full Clash of Clans multiplayer farming loop over ADB without stealing your desktop mouse or keyboard focus. It combines resolution-adaptive ROI template matching, multi-pass outlined-digit OCR, humanized phased troop deployment, mid-battle event popup recovery, and center-anchored multi-touch pinch zoom-out in a clean, responsive desktop interface.

---

## Key Features

### Self-Healing 7-Step Farming Engine
- Automatically detects and navigates every screen in the modern Clash of Clans attack flow:
  `HOME` -> `MENU_ATTACK (Find a Match)` -> `CONFIRM_ATTACK (Attack!)` -> `SCOUTING` -> `ATTACKING` -> `SURRENDER_MODAL` -> `BATTLE_END (Return Home)`.
- Supports both **`Surrender`** (0-star) and **`End Battle`** (1+ star) buttons automatically, plus cloud-safe guards so blank loading screens never trigger false clicks.
- **Connection Lost Auto-Reload (`CONNECTION_LOST`)**: Detects both **`RELOAD`** (*Another device is connecting*) and **`TRY AGAIN`** (*Lost connection with the server*) dialogs and clicks automatically with configurable delay (**`Auto`**, **`1m`–`10m`**, or **`Off`**).
- Instant-stop interruptible timers across every phase and sleep loop.

### Smart Event & Reward Automation
- **Event Chest (`EVENT_CHEST` -> `EVENT_CONTINUE`)**: Detects post-battle event chests, taps 4x automatically to open, and clicks **Continue** to return to base.
- **Star Bonus (`STAR_BONUS`)**: Detects the **Star Bonus received!** modal with higher priority than `HOME` and clicks **Claim** before starting the next attack.
- **Mid-Battle & 3-Star `Pick a Reward!` Guard (`PICK_REWARD`)**:
  - Configurable **Focus** (Card 1 or custom calibrated coordinate) or **Random** (Cards 1-3 or calibrated reward points) selection mode.
  - **Smart Pre/Post Action Recovery**: Checks for `Pick a Reward!` before and after Hero Ability activation, during mid-battle slot placement, and during Surrender/End Battle. If a popup blocks a Troop/Siege/Spell placement, Hero Ability, or Surrender click, the bot closes the popup and immediately re-executes the blocked action so nothing is skipped.

### Center-Anchored Auto Zoom Out
- Discovers the emulator/device Android touchscreen input node via `adb shell getevent -p` (supporting both Multi-Touch **Protocol B** and **Protocol A**, cached per device).
- Executes a symmetric 2-finger pinch-in anchored at the exact center of the screen in a single batched ADB shell command on the first scouted base of each search cycle (toggleable via **Auto Zoom Out** in the UI).

### High-Precision Multi-Pass Loot OCR
- Parallel 3-thread OCR (`Gold`, `Elixir`, `Dark Elixir`) with **black-outline verification** to reject un-outlined background glare (snow, clouds, bright buildings).
- Tight-crops and normalizes digit height to `40px` (Tesseract 5 LSTM's optimal zone) across 480p, 720p, 1080p, and 21:9 screens, using 3-pass threshold/morphological consensus.
- Supports human-friendly loot input (`300k`, `1.5m`, `1,5m`, `300.000`, `300,000`) with `AND`, `OR`, and `TOTAL` filter modes.

### Flexible 30-Slot Calibration & Army Builder
- **Per-Slot Visual Calibration (Up to 30 Slots)**: Mark only the slots you actually use (e.g. 7 or 10 out of 30) and click **OK / Save Calibration** immediately. Coordinates auto-apply live to the engine, and autofarm strictly clicks only calibrated slots (`S1..SN`), safely skipping any uncalibrated overflow slots.
- **Optional Button & Reward Calibration**: Dedicated tabs inside the calibration modal for `Slots (Max 30)`, `Surrender`, `Okay`, `Home`, and `Reward (1-3)`.
- **Hold & Move Slot Reordering**: Drag any slot row via its 6-dot grip handle (with floating ghost preview, edge auto-scroll, and `Esc` cancel) or use `▲`/`▼` buttons.
- **Clean Unit Categories & Profiles**: Supports `Troops`, `Siege`, `CC`, `Hero`, `Spells`, and `Empty` (with automatic normalization for legacy profiles), custom per-tap delays, and reusable JSON profiles.

### Bilingual Desktop UI (`ID` / `EN`)
- Live **`ID | EN`** language switcher in the header persisted to `config.ini` with 100% translation key parity.
- Two-tab layout (**Farming** & **Pattern Recorder**), live telemetry bar (state badge, attack/skip counters, total loot farmed, session timer), read-only console log, and one-click **Test OCR**.

---

## Bot Flow Architecture

```mermaid
flowchart LR
    HOME["HOME\n(Battle)"] --> MENU["MENU_ATTACK\n(Find a Match)"]
    MENU --> CONFIRM["CONFIRM_ATTACK\n(Attack!)"]
    CONFIRM --> SCOUT["SCOUTING\n(Auto Zoom Out + OCR)"]
    SCOUT -- "Loot < Target (Next)" --> SCOUT
    SCOUT -- "Loot Match" --> ATK["ATTACKING\n(Phased Deploy + Hero Ult\n+ Pick a Reward Guard)"]
    ATK --> RET["RETURNING\n(Return Home / Surrender)"]
    RET --> EVT["EVENT_CHEST (4x)\nEVENT_CONTINUE\nPICK_REWARD / STAR_BONUS"]
    EVT --> HOME
    RET --> HOME
```

---

## Requirements

- **OS**: Windows 10 / 11
- **Python**: 3.10 or newer
- **Android Emulator / Device**: LDPlayer, BlueStacks, MEmu, MuMu, Nox, or physical Android phone with **ADB Debugging** enabled (landscape orientation)
- **ADB**: Android Platform Tools (`adb` available in system `PATH`)
- **Tesseract OCR**: [UB Mannheim Tesseract OCR](https://github.com/UB-Mannheim/tesseract/wiki) installed in `PATH` or default Windows path (`C:\Program Files\Tesseract-OCR\tesseract.exe`)

---

## Installation & Quick Start

1. **Clone the repository**
   ```bash
   git clone https://github.com/ErsyadRamadhan/COC-AutoFarm.git
   cd COC-AutoFarm
   ```

2. **Install Python dependencies**
   ```bash
   pip install -r requirements.txt
   ```

3. **Launch the application**
   ```bash
   python gui.py
   ```

---

## Usage Guide

1. **Connect Emulator**: Start your emulator in landscape mode, open Clash of Clans, and click the refresh button (`⟳` or `F5`) in the header. Click **Test OCR** to verify live screen detection and loot reading.
2. **Calibrate Slots & Reward (Recommended)**:
   - Open a battle/scouting screen in the emulator and click **Calibrate**.
   - Left-click each troop/hero/spell card you want to use (`S1..SN`, up to 30; right-click to Undo).
   - Optionally switch to the **Reward (1-3)** tab to calibrate custom `Pick a Reward!` card coordinates, or adjust **Surrender / Okay / Home**.
   - Click **OK / Save Calibration** — changes apply immediately without restarting.
3. **Record Attack Patterns**:
   - Switch to the **Pattern Recorder** tab, select `Troops`, `Hero`, or `Spells`, press **`F3`** (or click **Record Points**), mark your deploy coordinates on the emulator screenshot, and save the pattern.
4. **Configure Loot & Battle Rules**:
   - Set minimum `Gold`, `Elixir`, `Dark`, and filter `Mode` (`AND` / `OR` / `TOTAL`).
   - Set `Surrender`, `Ability` delay (counted after Heroes finish deploying), `Max Atk` (`0` = unlimited), `Event Reward` (`Focus` / `Random`), and `Auto Zoom Out`.
   - Press **`Ctrl+S`** (or click **Save Config**).
5. **Arrange Army Slots & Start**:
   - Add slots, assign unit type, quantity, pattern, and optional per-tap delay, drag rows to reorder, and save as a **Profile**.
   - Click **Start Bot** to begin farming, or **Stop** at any time for an immediate halt.

---

## Keyboard Shortcuts

| Shortcut | Action |
| :--- | :--- |
| `F3` | Open Visual Pattern Recorder for the active unit category |
| `F5` | Refresh connected ADB devices |
| `Ctrl+S` | Save Target Loot & Battle Rules to `config.ini` |
| `Ctrl+1` / `Ctrl+2` | Switch between **Farming** and **Pattern Recorder** tabs |
| `Esc` | Cancel active slot drag or close open dialogs |
| `Left-Click` (Picker / Calibration) | Add coordinate point |
| `Right-Click` (Picker / Calibration) | Undo last coordinate point |

---

## Configuration (`config.ini`)

| Section | Key | Default | Description |
| :--- | :--- | :--- | :--- |
| `[Settings]` | `adb_device` | `auto` | Target ADB serial (`auto` selects first connected device) |
| `[Settings]` | `match_threshold` | `0.7` | Base OpenCV template matching confidence threshold |
| `[Settings]` | `surrender` | `60s` | Auto-surrender timer (`Off`, `40s`–`90s`) |
| `[Settings]` | `ability_delay` | `20s` | Hero Ability activation delay after Hero deploy (`Off`, `10s`–`25s`) |
| `[Settings]` | `loot_mode` | `AND` | Loot filter evaluation mode (`AND`, `OR`, `TOTAL`) |
| `[Settings]` | `max_attacks` | `0` | Stop automatically after `N` attacks (`0` = unlimited) |
| `[Settings]` | `language` | `id` | Interface language (`id` or `en`) |
| `[Settings]` | `event_reward_mode` | `Focus` | `Pick a Reward!` selection strategy (`Focus` or `Random`) |
| `[Settings]` | `auto_zoom_out` | `true` | Enable automatic center pinch zoom-out on first scout |
| `[Settings]` | `reload_delay` | `Auto` | Auto-reload delay on Connection lost (`Auto`, `1m`–`10m`, `Off`) |
| `[Loot]` | `min_gold`, `min_elixir`, `min_dark` | `300000`, `300000`, `2000` | Minimum resource thresholds (`0` ignores resource) |
| `[Coordinates]` | `slot_coords` | `[]` | JSON list of calibrated `[x, y]` canonical coordinates (`1280x720`, max 30) |
| `[Coordinates]` | `reward_coords` | `[]` | Optional JSON list of calibrated `Pick a Reward!` card coordinates (max 3) |

---

## Project Structure

```text
COC-AutoFarm/
├── gui.py               # CustomTkinter desktop UI, 30-slot calibration, drag-and-drop & recorder
├── main.py              # Self-healing BotEngine state machine & event flow coordinator
├── attack_logic.py      # Phased deployment, Hero Ability timer, Pick a Reward guards & Surrender
├── vision.py            # Resolution-adaptive ROI template matching & multi-pass outlined-digit OCR
├── adb_controller.py    # Fast ADB wrapper, batched taps & center-anchored multi-touch zoom-out
├── i18n.py              # Bilingual localization dictionary (ID / EN)
├── config.ini           # Persistent user settings, loot thresholds & calibrated coordinates
├── requirements.txt     # Python dependencies
├── assets/              # Application icon & header logo assets
├── templates/           # Cropped HUD, loot icon & event modal templates
├── profiles/            # Saved army slot JSON profiles
├── strategies/          # Recorded canonical deploy patterns (Troops / Hero / Spell)
└── tests/
    └── test_suite.py    # 49 automated unit & end-to-end tests
```

---

## Testing

Run the full automated verification suite (Vision/OCR, ADB multi-touch zoom-out, AttackLogic guards, BotEngine E2E flows, and GUI/i18n checks):

```bash
python -m pytest tests/test_suite.py -v
```

---

## Disclaimer

This project is provided for educational and personal automation research purposes only. Using third-party automation tools with online games may violate the game's Terms of Service. Use responsibly and at your own risk.
