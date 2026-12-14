"""Vision LLM Tactical Strategist & Secret Manager for COC Auto Farm v3.

Uses Python standard library (`urllib.request`, `json`, `base64`) + OpenCV so zero
heavy third-party SDK dependencies are required. Supports:
  - Google Gemini Vision (`gemini-2.5-flash`, etc.)
  - OpenRouter Vision models (`google/gemini-2.0-flash-exp:free`, etc.)
  - Custom OpenAI-compatible vision endpoints (e.g. Ollama `qwen2.5vl`, LM Studio, vLLM)
  - Strict JSON schema validation & normalization with automatic offline fallback
    to `local_funnel` or `manual_fallback`.
"""
import base64
import json
import math
import os
import re
import socket
import time
import urllib.error
import urllib.parse
import urllib.request

import cv2

from base_analyzer import (
    ALL_POINT_IDS,
    OUTER_POINT_IDS,
    SIDE_POINTS,
    _spell_path_for_side,
    analyze_base,
    build_local_funnel_plan,
    render_annotated_image,
)
from coc_knowledge import (
    build_army_tactical_brief,
    classify_spell_behavior,
    detect_army_archetype,
    get_item_knowledge,
    get_siege_pop_policy,
)

AI_PROVIDERS = ("gemini", "openrouter", "custom")

DEFAULT_AI_MODELS = {
    "gemini": "gemini-3.5-flash-lite",
    "openrouter": "google/gemini-2.0-flash-exp:free",
    "custom": "qwen2.5vl",
}

AI_FALLBACK_MODES = ("local_funnel", "manual")

AI_UNIT_PRESETS = [
    "Auto",
    "Dragon",
    "Balloon",
    "Electro Dragon",
    "Dragon Rider",
    "Lava Hound",
    "Baby Dragon",
    "Sneaky Goblin",
    "Yeti",
    "Root Rider",
    "Golem",
    "Ice Golem",
    "Wizard",
    "P.E.K.K.A",
    "Wall Breaker",
    "Super Wall Breaker",
    "Hog Rider",
    "Miner",
    "Bowler",
    "Witch",
    "Valkyrie",
    "Electro Titan",
    "Healer",
    "Super Dragon",
    "Super Yeti",
    "Super Archer",
    "Super Wizard",
    "Super Bowler",
    "Super Minion",
    "Super Witch",
    "Battle Blimp",
    "Wall Wrecker",
    "Log Launcher",
    "Stone Slammer",
    "Flame Flinger",
    "Siege Barracks",
    "Battle Drill",
    "Troop Launcher",
    "Archer Queen",
    "Barbarian King",
    "Grand Warden",
    "Royal Champion",
    "Minion Prince",
    "Rage",
    "Freeze",
    "Invisibility",
    "Overgrowth",
    "Lightning",
    "Haste",
    "Heal",
    "Clone",
    "Poison",
    "Skeleton",
    "Earthquake",
    "Jump",
    "Bat",
    "Recall",
    "Revive",
    "Ice Block",
    "Totem",
]

SECRETS_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ai_secrets.json")

GEMINI_API_BASE = "https://generativelanguage.googleapis.com/v1beta/models"
OPENROUTER_ENDPOINT = "https://openrouter.ai/api/v1/chat/completions"

_VALID_ACTIONS = ("deploy", "ability", "siege_pop")
_VALID_DEPLOY_STYLES = ("corners", "line", "point")
_ENV_KEY_VARS = {
    "gemini": ("GEMINI_API_KEY",),
    "openrouter": ("OPENROUTER_API_KEY",),
    "custom": ("OPENAI_API_KEY",),
}
_POINT_TO_SIDE = {
    pid: side for side, pids in SIDE_POINTS.items() for pid in pids
}
_OUTER_INDEX = {pid: idx for idx, pid in enumerate(OUTER_POINT_IDS)}
_SIDE_CORNER_PAIRS = frozenset(
    frozenset((pts[0], pts[-1])) for pts in SIDE_POINTS.values() if len(pts) >= 2
)


def load_ai_secrets(path=SECRETS_PATH) -> dict:
    """Load local API secrets from git-ignored `ai_secrets.json`."""
    if not path or not os.path.isfile(path):
        return {}
    try:
        with open(path, "r", encoding="utf-8") as fh:
            data = json.load(fh)
        if isinstance(data, dict):
            return {
                str(k).strip().lower(): str(v).strip()
                for k, v in data.items()
                if isinstance(k, str) and v is not None
            }
    except (OSError, ValueError, TypeError):
        pass
    return {}


def save_ai_secrets(secrets: dict, path=SECRETS_PATH) -> None:
    """Persist local API secrets strictly to `ai_secrets.json` (never `config.ini`)."""
    clean = {}
    if isinstance(secrets, dict):
        for k, v in secrets.items():
            key_name = str(k).strip().lower()
            val = str(v).strip() if v is not None else ""
            if key_name and val:
                clean[key_name] = val
    parent = os.path.dirname(os.path.abspath(path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(clean, fh, indent=2)


def get_api_key(provider: str, path=SECRETS_PATH) -> str:
    """Return API key for `provider` from `ai_secrets.json`, falling back to env vars."""
    prov = str(provider or "gemini").strip().lower()
    secrets = load_ai_secrets(path=path)
    key = secrets.get(prov, "").strip()
    if key:
        return key
    for env_var in _ENV_KEY_VARS.get(prov, ()):
        env_val = os.environ.get(env_var, "").strip()
        if env_val:
            return env_val
    return ""


def set_api_key(provider: str, api_key: str, path=SECRETS_PATH) -> None:
    """Store or clear API key for `provider` inside `ai_secrets.json`."""
    prov = str(provider or "gemini").strip().lower()
    if not prov:
        return
    secrets = load_ai_secrets(path=path)
    cleaned = str(api_key or "").strip()
    if cleaned:
        secrets[prov] = cleaned
    else:
        secrets.pop(prov, None)
    save_ai_secrets(secrets, path=path)


def _encode_annotated_jpeg(screen_bgr, base_map, max_width=960, quality=82) -> str:
    """Render Set-of-Mark grid onto screenshot and encode as base64 JPEG."""
    annotated = render_annotated_image(screen_bgr, base_map, max_width=max_width)
    ok, buf = cv2.imencode(
        ".jpg", annotated, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)]
    )
    if not ok or buf is None:
        raise ValueError("Failed to encode annotated screenshot as JPEG")
    return base64.b64encode(buf.tobytes()).decode("ascii")


def _format_red_area_telemetry(base_map) -> str:
    """Format compact 2-line OpenCV Red-Area & side-density telemetry for the prompt."""
    if not isinstance(base_map, dict):
        return ""
    stats = base_map.get("red_area_stats")
    if not isinstance(stats, dict):
        return ""

    density = stats.get("side_density") if isinstance(stats.get("side_density"), dict) else {}
    dens_parts = []
    for side in ("NW", "NE", "SE", "SW"):
        if side in density:
            try:
                dens_parts.append(f"{side}={float(density[side]):.2f}")
            except (ValueError, TypeError):
                pass
    dens_str = " ".join(dens_parts) if dens_parts else "n/a"

    point_safety = stats.get("point_safety") if isinstance(stats.get("point_safety"), dict) else {}
    avoid_pts = [
        f"{pid}({st})"
        for pid in OUTER_POINT_IDS
        if (st := str(point_safety.get(pid, "")).lower()) in ("tight", "blocked")
    ]
    safe_cnt = stats.get("safe_outer_count")
    safe_str = f"{int(safe_cnt)}/16 safe" if isinstance(safe_cnt, (int, float)) else ""
    avoid_str = ", ".join(avoid_pts) if avoid_pts else "none"

    line1 = (
        f"OPENCV RED-AREA & DENSITY TELEMETRY: side_density[{dens_str}]"
        + (f" | outer_spawns={safe_str}" if safe_str else "")
        + f" | avoid_tight_or_blocked=[{avoid_str}]"
    )
    line2 = (
        "The subtle crimson contour marks the non-deployable Red Area; "
        "green P1..P16 markers are positioned outside it (prefer safe markers, avoid tight/blocked)."
    )
    return f"{line1}\n{line2}\n\n"


def _build_tactical_prompt(
    slots,
    slot_limit=None,
    base_map=None,
    has_army_bar_image: bool = False,
) -> str:
    """Construct a crisp tactical Clash of Clans prompt for Vision LLMs."""
    limit = len(slots) if slot_limit is None else min(len(slots), max(0, int(slot_limit)))
    army_lines = []
    for idx, s in enumerate(slots[:limit], start=1):
        stype = str(s.get("type", "Empty")).strip()
        if not stype or stype.lower() == "empty":
            continue
        ai_unit = str(s.get("ai_unit", "Auto")).strip() or "Auto"
        try:
            qty = max(1, int(s.get("qty", 1)))
        except (ValueError, TypeError):
            qty = 1
        army_lines.append(
            f"  - Slot {idx}: type={stype}, unit={ai_unit}, qty={qty}"
        )

    army_block = "\n".join(army_lines) if army_lines else "  (No active slots)"
    tactical_brief = build_army_tactical_brief(slots, slot_limit=slot_limit)
    telemetry_block = _format_red_area_telemetry(base_map)
    yolo_block = ""
    if isinstance(base_map, dict) and base_map.get("yolo_detections"):
        try:
            from yolo_detector import format_yolo_prompt_context

            yb = format_yolo_prompt_context(base_map["yolo_detections"])
            if yb:
                yolo_block = f"{yb}\n\n"
        except Exception:
            yolo_block = ""

    geometry_block = ""
    if isinstance(base_map, dict):
        try:
            from tactical_planner import format_geometry_advisor_prompt

            gb = format_geometry_advisor_prompt(base_map, slots=slots, slot_limit=slot_limit)
            if gb:
                geometry_block = f"{gb}\n\n"
        except Exception:
            geometry_block = ""

    if has_army_bar_image:
        dual_image_block = (
            "IMAGE 1 is the enemy base with Set-of-Mark markers (`P1..P16`, `Z1..Z9`, YOLO `D1..Dn`). "
            "IMAGE 2 is a zoomed high-res crop of the player's ACTUAL bottom deployment bar: "
            "`S1..Sn` badges are in the dark footer strip BELOW the cards, while Hero Equipment icons sit ABOVE Hero cards! "
            "CRITICAL: Match EACH card strictly to the exact `S<n>` footer badge pointing UP at that card "
            "(badges may NOT be in numerical left-to-right order, e.g. `S8` can sit between `S1` and `S2`!). "
            "Also ensure each identified unit matches its slot's listed `type` (Troops/Siege/Hero/Spells). "
            "Carefully distinguish pink `Haste` (speed streaks) from purple `Rage`, "
            "icy cyan `Freeze`, green `Jump`, orange skull `Poison`, brown `Earthquake`, green roots `Overgrowth`, "
            "cosmic rock `Totem` (Tank/Blocker), and frozen shield `Ice Block`. "
            "Record every slot in `scanned_army`, optionally recording detected `\"equipment\"` "
            "(e.g. `[\"Giant Arrow\", \"Healer Puppet\"]` or `[\"Eternal Tome\", \"Healing Tome\"]`) on Hero entries, "
            "choose the matching pro `archetype`, and tailor spell timing, equipment-aware hero abilities, and deploy `style` "
            "(`corners` for funnel, `line` for smooth multi-troop sweep, `point` for heroes/spells) accordingly!\n\n"
        )
        auto_slot_note = (
            "IMPORTANT: Read each card in IMAGE 2 strictly by the `S<n>` badge pointing directly UP at it "
            "(do NOT assume sequential left-to-right numbering when badges are out of order; Hero Equipment icons sit ABOVE Hero cards), "
            "verify it matches the slot's `type`, and list all active slots in `scanned_army` (with `\"equipment\"` on Hero entries).\n\n"
        )
    else:
        dual_image_block = ""
        auto_slot_note = (
            "IMPORTANT: If a slot has unit=Auto, inspect the bottom deployment bar in the "
            "screenshot left-to-right to identify the exact troop, siege, hero, or spell icon "
            "and record every active slot in `scanned_army`.\n\n"
        )

    return (
        "You are an expert Clash of Clans war tactician. Carefully inspect this scouting "
        "screenshot with Set-of-Mark coordinate markers, locate the REAL defenses on THIS "
        "specific base, and return ONLY a valid JSON Battle Timeline.\n\n"
        f"{dual_image_block}"
        "MARKER GUIDE:\n"
        "- Outer GREEN spawn points (P1..P16) ONLY for Troops, Siege Machines, CC, and Heroes (NEVER Z1..Z9):\n"
        "  NW: P1, P2, P3, P4 | NE: P5, P6, P7, P8 | SE: P9, P10, P11, P12 | SW: P13, P14, P15, P16\n"
        "- Inner AMBER target zones (Z1..Z9) ONLY for Spells and threat locations:\n"
        "  Z1=North, Z2=NE, Z3=East, Z4=NW, Z5=Core/Center, Z6=SE, Z7=West, Z8=SW, Z9=South\n\n"
        f"{telemetry_block}"
        f"{yolo_block}"
        f"{geometry_block}"
        "AVAILABLE ARMY SLOTS (1-based):\n"
        f"{army_block}\n"
        f"{auto_slot_note}"
        f"{tactical_brief}\n\n"
        "EXECUTION RULES (STRICT 5-PHASE COC BATTLE CHOREOGRAPHY):\n"
        "1. ARMY SCAN & DEFENSE DETECTION (REQUIRED): Identify every active slot in `scanned_army`, "
        "select the matching pro `archetype`, and record in `threats` the exact closest zone (Z1..Z9) "
        "of Town Hall, Monolith, Air Defenses, Inferno Towers, Scattershots, Eagle Artillery, and Air Sweeper directions. "
        "Commit to ONE coherent `attack_side` (NW: P1..P4, NE: P5..P8, SE: P9..P12, SW: P13..P16) that reaches TH and heavy defenses fastest.\n"
        "2. PHASE 1 & 2 - FUNNEL THEN CORE (SINGLE SIDE LOCK): Only Lightning/Earthquake (Zap/EQ) may "
        "drop at t=0.0 before troops. Drop 2-4 funnel troops on the two outer corners of `attack_side` "
        'at t=0.0 with `"style": "corners"` (e.g. P5+P8 for NE), then deploy 100% of remaining MAIN CORE troops '
        '(Dragon, E-Drag, Balloon, Root Rider, Yeti, PEKKA, Hog, Miner, etc.) across the middle points of the SAME side '
        'at t=2.5 with `"style": "line"` for a smooth multi-troop sweep (e.g. P6+P7). NEVER hold back main core troops '
        'for late battle (only light cleanup troops like Minion/Archer/Wizard/Baby Dragon/Sneaky Goblin may deploy late), '
        "and NEVER scatter troops across opposite sides of the base.\n"
        "3. PHASE 3, 4 & 5 - SIEGE, HEROES, SPELLS & ABILITIES: Deploy Siege & Heroes (`style='point'`) on outer P1..P16: "
        "BK/AQ on flank corners, Grand Warden & Minion Prince directly behind core line at t=3.5..5.0 (except Flame Flinger/"
        "Siege Barracks), and Royal Champion delayed on backend flank (t=7.0..10.0 unless Rocket Spear). "
        "BUFF SPELL CORRIDOR LOCK: Drop Haste, Rage, and Heal (`style='point'`) ONLY along the forward troop flight/march "
        "corridor (Entry -> Core Z5 -> TH) at t=6.5+ as troops advance, NEVER on empty opposite corners of the map. "
        "Pin Freeze/Overgrowth/Lightning on YOLO D1..Dn defense markers (Monolith/Inferno/Scattershot/TH/AD). "
        "TOTEM & TANK-BLOCKER (TB) SPELL RULE: Drop `Totem` (and `Skeleton`) STRICTLY INSIDE on heavy defenses "
        "(`D1..Dn`: Air Defense, Monolith, Inferno, Scattershot, Town Hall, Eagle) or core `Z5` to soak aggro "
        "starting when troops engage (`t >= main_troop_t + 2.0s`, stagger waves 4.5s apart) - NEVER outside on "
        "`P1..P16` or empty off-corridor corners! Drop `Ice Block` ON TOP of advancing troops/heroes in core "
        "(`Z5`/forward corridor) to absorb heavy burst, NEVER outside. "
        "Drop Poison only >= 8.0s (after CC emerges) and Revive only >= 16.0s (after a Hero can fall). "
        "ALL HERO ABILITIES & GRAND WARDEN IMMUNITY RULE: Schedule an `ability` step for EVERY deployed Hero "
        "(do NOT ignore BK, AQ, RC, or MP!). Eternal Tome grants TEAM IMMUNITY - NEVER pop it first or at the outer wall! "
        "Hold GW Eternal Tome `ability` until t=11.0..14.0s when the main army engages TH/Monolith/Scattershot burst "
        "(GW Fireball allowed at deploy_t + 2.5s), AQ Giant Arrow at deploy_t + 0.8s (else >= deploy_t + 9.0s), "
        "BK Earthquake Boots at deploy_t + 2.5s (else >= deploy_t + 8.5s), RC Rocket Spear at deploy_t + 1.0s "
        "(else >= deploy_t + 8.0s), MP >= deploy_t + 8.5s, and `siege_pop` >= deploy_t + 3.0s.\n"
        "4. FULL ARMY DEPLOYMENT (MANDATORY): You MUST schedule deploy steps for EVERY listed "
        "active slot and use 100% of each slot's configured qty (do NOT leave any Troop, Siege/CC, "
        "Hero, or Spell slot undeployed or partially deployed, e.g. if a Spell slot has qty=8, "
        "schedule waves summing to 8). Never exceed a slot's configured qty. Use ONLY listed slot "
        "numbers and valid marker IDs (P1..P16 for Troops/Siege/CC/Heroes, Z1..Z9 or YOLO D1..Dn "
        "for Spells).\n\n"
        "OUTPUT STRICT JSON ONLY (no markdown fences, no extra prose):\n"
        "{\n"
        '  "archetype": "Hydra Air Push",\n'
        '  "scanned_army": [\n'
        '    {"slot": 1, "unit": "Dragon", "role": "air_core", "qty": 17},\n'
        '    {"slot": 2, "unit": "Battle Blimp", "role": "siege", "qty": 1},\n'
        '    {"slot": 3, "unit": "Grand Warden", "role": "hero_support", "qty": 1, "equipment": ["Eternal Tome", "Healing Tome"]},\n'
        '    {"slot": 4, "unit": "Haste", "role": "spell_speed", "qty": 8}\n'
        "  ],\n"
        '  "threats": {\n'
        '    "town_hall": "Z5",\n'
        '    "monolith": "Z6 or none",\n'
        '    "air_defenses": ["Z1", "Z3", "Z7", "Z9"],\n'
        '    "infernos": ["Z4", "Z6"],\n'
        '    "scattershots": ["Z2", "Z8"],\n'
        '    "eagle": "Z1 or none",\n'
        '    "air_sweepers": "pointing SW and SE"\n'
        "  },\n"
        '  "analysis": "2 sentences naming where key threats sit and how this archetype + side + spell/hero timing beats them",\n'
        '  "attack_side": "NW" | "NE" | "SE" | "SW",\n'
        '  "selected_points": ["P5", "P6", "P7", "P8", "Z2", "Z5", "Z6"],\n'
        '  "timeline": [\n'
        '    {"t": 0.0, "slot": 1, "action": "deploy", "style": "corners", "points": ["P5", "P8"], "qty": 4, "note": "Funnel NE corners"},\n'
        '    {"t": 2.5, "slot": 1, "action": "deploy", "style": "line", "points": ["P6", "P7"], "qty": 13, "note": "Core Dragon line push"},\n'
        '    {"t": 3.5, "slot": 2, "action": "deploy", "style": "point", "points": ["P6"], "qty": 1, "note": "Siege behind core"},\n'
        '    {"t": 4.2, "slot": 3, "action": "deploy", "style": "point", "points": ["P7"], "qty": 1, "note": "Grand Warden behind core"},\n'
        '    {"t": 6.5, "slot": 4, "action": "deploy", "style": "point", "points": ["Z2", "Z1"], "qty": 2, "note": "Haste wave 1 into NE"},\n'
        '    {"t": 9.5, "slot": 4, "action": "deploy", "style": "point", "points": ["Z5", "Z8"], "qty": 2, "note": "Haste wave 2 through core"},\n'
        '    {"t": 12.0, "slot": 3, "action": "ability", "points": [], "qty": 1, "note": "Warden Eternal Tome in core"}\n'
        "  ]\n"
        "}"
    )


def _call_gemini(
    image_b64: str,
    prompt: str,
    api_key: str,
    model: str,
    timeout: float = 12.0,
    extra_images_b64=None,
) -> str:
    """Call Google Gemini generateContent REST API with 1 or more inline JPEG images."""
    safe_model = urllib.parse.quote(str(model).strip(), safe="/-_.")
    safe_key = urllib.parse.quote(str(api_key).strip(), safe="")
    url = f"{GEMINI_API_BASE}/{safe_model}:generateContent?key={safe_key}"
    gen_cfg = {
        "responseMimeType": "application/json",
        "temperature": 0.25,
        "maxOutputTokens": 2600,
    }
    low_m = str(model or "").strip().lower()
    if "gemini-3" in low_m:
        gen_cfg["thinkingConfig"] = {"thinkingLevel": "MINIMAL"}
    elif "gemini-2.5" in low_m:
        gen_cfg["thinkingConfig"] = {"thinkingBudget": 0}

    parts_list = [
        {"text": prompt},
        {
            "inline_data": {
                "mime_type": "image/jpeg",
                "data": image_b64,
            }
        },
    ]
    if extra_images_b64:
        extras = [extra_images_b64] if isinstance(extra_images_b64, str) else list(extra_images_b64)
        for extra_b64 in extras:
            clean_extra = str(extra_b64 or "").strip()
            if clean_extra:
                parts_list.append(
                    {
                        "inline_data": {
                            "mime_type": "image/jpeg",
                            "data": clean_extra,
                        }
                    }
                )

    payload = {
        "contents": [
            {
                "role": "user",
                "parts": parts_list,
            }
        ],
        "generationConfig": gen_cfg,
    }
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=float(timeout)) as resp:
        raw_bytes = resp.read()
    parsed = json.loads(raw_bytes.decode("utf-8"))
    candidates = parsed.get("candidates") or []
    if not candidates:
        raise ValueError("Gemini response contained no candidates")
    parts = (candidates[0].get("content") or {}).get("parts") or []
    texts = [str(p.get("text", "")) for p in parts if isinstance(p, dict) and p.get("text")]
    combined = "\n".join(texts).strip()
    if not combined:
        raise ValueError("Gemini response contained empty text")
    return combined


def _call_openai_compat(
    image_b64: str,
    prompt: str,
    api_key: str,
    model: str,
    endpoint: str,
    timeout: float = 8.0,
    extra_images_b64=None,
) -> str:
    """Call an OpenAI-compatible Vision Chat Completions API (OpenRouter / Ollama / vLLM)."""
    url = str(endpoint or "").strip() or OPENROUTER_ENDPOINT
    headers = {"Content-Type": "application/json"}
    clean_key = str(api_key or "").strip()
    if clean_key:
        headers["Authorization"] = f"Bearer {clean_key}"
    if "openrouter.ai" in url.lower():
        headers["HTTP-Referer"] = "https://localhost/coc-auto-farm"
        headers["X-Title"] = "COC Auto Farm AI Strategist"

    content_parts = [
        {"type": "text", "text": prompt},
        {
            "type": "image_url",
            "image_url": {
                "url": f"data:image/jpeg;base64,{image_b64}",
            },
        },
    ]
    if extra_images_b64:
        extras = [extra_images_b64] if isinstance(extra_images_b64, str) else list(extra_images_b64)
        for extra_b64 in extras:
            clean_extra = str(extra_b64 or "").strip()
            if clean_extra:
                content_parts.append(
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:image/jpeg;base64,{clean_extra}",
                        },
                    }
                )

    payload = {
        "model": str(model).strip(),
        "temperature": 0.2,
        "messages": [
            {
                "role": "user",
                "content": content_parts,
            }
        ],
    }
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=body, headers=headers, method="POST")
    with urllib.request.urlopen(req, timeout=float(timeout)) as resp:
        raw_bytes = resp.read()
    parsed = json.loads(raw_bytes.decode("utf-8"))
    choices = parsed.get("choices") or []
    if not choices:
        raise ValueError("OpenAI-compatible response contained no choices")
    message = choices[0].get("message") or {}
    content = message.get("content", "")
    if isinstance(content, list):
        chunks = [
            str(item.get("text", ""))
            for item in content
            if isinstance(item, dict) and item.get("text")
        ]
        content = "\n".join(chunks)
    text = str(content).strip()
    if not text:
        raise ValueError("OpenAI-compatible response contained empty content")
    return text


def _strip_json_fences(raw_text: str) -> str:
    """Remove optional markdown code fences and isolate JSON object text."""
    text = str(raw_text or "").strip()
    if not text:
        return ""
    fenced = re.match(r"^```(?:json)?\s*\n?(.*?)\n?\s*```$", text, flags=re.IGNORECASE | re.DOTALL)
    if fenced:
        return fenced.group(1).strip()
    # Handle fences embedded inside surrounding text
    inner = re.search(r"```(?:json)?\s*\n?(.*?)\n?\s*```", text, flags=re.IGNORECASE | re.DOTALL)
    if inner:
        return inner.group(1).strip()
    return text


def _parse_json_object(raw_data) -> dict:
    """Parse raw JSON string or dict into a validated dict."""
    if isinstance(raw_data, dict):
        return raw_data
    if not isinstance(raw_data, str):
        raise ValueError("AI plan must be a JSON string or dict")
    cleaned = _strip_json_fences(raw_data)
    if not cleaned:
        raise ValueError("Empty AI response")
    try:
        parsed = json.loads(cleaned)
    except json.JSONDecodeError:
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start == -1 or end == -1 or end <= start:
            raise ValueError("No valid JSON object found in AI response")
        try:
            parsed = json.loads(cleaned[start : end + 1])
        except json.JSONDecodeError as exc:
            raise ValueError(f"Malformed JSON in AI response: {exc}") from exc
    if not isinstance(parsed, dict):
        raise ValueError("AI plan root must be a JSON object")
    return parsed


_OUTER_POINT_SET = frozenset(OUTER_POINT_IDS)


def _remap_to_nearest_outer_point(pid: str, base_map: dict, preferred_side: str = "", point_safety=None):
    """Deterministically remap an inner zone (Z1..Z9) to the nearest outer P1..P16 point.

    Uses Euclidean distance in `base_map["points"]`, preferring outer points on
    `preferred_side` and marked `"safe"` in `point_safety` when available.
    """
    points = base_map.get("points") if isinstance(base_map, dict) else None
    if not isinstance(points, dict):
        return None
    outer_candidates = [p for p in OUTER_POINT_IDS if p in points]
    if not outer_candidates:
        outer_candidates = [p for p in points if str(p).upper().startswith("P")]
    if not outer_candidates:
        return None

    target_xy = points.get(pid)
    if not (isinstance(target_xy, (list, tuple)) and len(target_xy) >= 2):
        # Fallback to first preferred/safe outer point if target coords missing
        if preferred_side in SIDE_POINTS:
            for p in SIDE_POINTS[preferred_side]:
                if p in outer_candidates:
                    return p
        return outer_candidates[0]

    tx, ty = float(target_xy[0]), float(target_xy[1])
    safety_map = point_safety if isinstance(point_safety, dict) else {}
    side_set = set(SIDE_POINTS.get(preferred_side, ())) if preferred_side in SIDE_POINTS else set()

    def _safety(cp: str) -> str:
        return str(safety_map.get(cp, "")).strip().lower()

    tiers = []
    if side_set:
        if safety_map:
            tiers.append([p for p in outer_candidates if p in side_set and _safety(p) == "safe"])
            tiers.append([p for p in outer_candidates if p in side_set and _safety(p) != "blocked"])
        tiers.append([p for p in outer_candidates if p in side_set])
    if safety_map:
        tiers.append([p for p in outer_candidates if _safety(p) == "safe"])
        tiers.append([p for p in outer_candidates if _safety(p) != "blocked"])
    tiers.append(outer_candidates)

    for pool in tiers:
        if pool:
            return min(
                pool,
                key=lambda cp: (
                    math.hypot(float(points[cp][0]) - tx, float(points[cp][1]) - ty),
                    cp,
                ),
            )
    return outer_candidates[0]


def _pick_side_outer_points(attack_side: str, base_map: dict):
    """Return `(flank_pts, core_pts)` safe outer P1..P16 points for `attack_side`."""
    points = base_map.get("points") if isinstance(base_map, dict) else {}
    red_stats = base_map.get("red_area_stats") if isinstance(base_map.get("red_area_stats"), dict) else {}
    safety_map = red_stats.get("point_safety") if isinstance(red_stats.get("point_safety"), dict) else {}

    side = attack_side if attack_side in SIDE_POINTS else "NW"
    side_pts = [p for p in SIDE_POINTS[side] if p in points]
    if not side_pts:
        side_pts = [p for p in OUTER_POINT_IDS if p in points]
    if not side_pts:
        side_pts = list(SIDE_POINTS[side])

    def _safety(pid: str) -> str:
        return str(safety_map.get(pid, "")).strip().lower()

    def _safety_rank(pid: str) -> int:
        st = _safety(pid)
        if st == "safe":
            return 0
        if st == "blocked":
            return 2
        return 1

    non_blocked = [p for p in side_pts if _safety(p) != "blocked"]
    usable = non_blocked if non_blocked else side_pts

    raw_flank = [side_pts[0], side_pts[-1]] if len(side_pts) >= 2 else list(usable)
    raw_core = side_pts[1:-1] if len(side_pts) >= 4 else list(usable)

    flank_pts = [p for p in raw_flank if p in usable] or list(usable[:2])
    core_pts = [p for p in raw_core if p in usable] or list(usable[:2])
    flank_pts = sorted(flank_pts, key=lambda p: (_safety_rank(p), raw_flank.index(p) if p in raw_flank else 99))
    core_pts = sorted(core_pts, key=lambda p: (_safety_rank(p), raw_core.index(p) if p in raw_core else 99))
    return flank_pts, core_pts


def _is_troop_slot_type(stype: str) -> bool:
    """Return True when slot type represents a regular Troop (not Spell/Hero/Siege/CC)."""
    return str(stype or "").strip().lower() not in ("spell", "spells", "hero", "siege", "cc", "empty", "")


def _is_warden_unit(ai_unit: str) -> bool:
    low = str(ai_unit or "").strip().lower()
    return ("warden" in low and "apprentice" not in low) or low == "gw"


_CLEANUP_OR_SUPPORT_TROOP_KEYS = (
    "minion",
    "archer",
    "barbarian",
    "wizard",
    "goblin",
    "baby dragon",
    "wall breaker",
    "healer",
    "headhunter",
    "druid",
    "apprentice warden",
)

_BUFF_CORRIDOR_SPELL_KEYS = ("haste", "rage", "heal")
_TOTEM_TB_SPELL_KEYS = (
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


def _is_cleanup_only_troop(ai_unit: str) -> bool:
    """Return True only for light cleanup/utility troops allowed to deploy late.
    Main core troops (Dragon, E-Drag, Balloon, Root Rider, Yeti, PEKKA, Hog, Miner,
    Auto/generic Troops) return False so they are NEVER held back late in battle.
    """
    low = str(ai_unit or "").strip().lower()
    if not low or low in ("auto", "troops", "troop", "naga"):
        return False
    if "super archer" in low or "super wizard" in low:
        return False
    return any(key in low for key in _CLEANUP_OR_SUPPORT_TROOP_KEYS)


def _is_buff_corridor_spell(ai_unit: str) -> bool:
    """Return True for army-buff spells (Haste, Rage, Heal) that MUST follow the troop push corridor."""
    low = str(ai_unit or "").strip().lower()
    return any(key in low for key in _BUFF_CORRIDOR_SPELL_KEYS)


def _is_poison_spell(ai_unit: str) -> bool:
    return "poison" in str(ai_unit or "").strip().lower()


def _is_revive_spell(ai_unit: str) -> bool:
    return "revive" in str(ai_unit or "").strip().lower()


def _is_totem_or_tb_spell(ai_unit: str) -> bool:
    """Return True for Tank-Blocker (TB) spells (Totem, Ice Block, Skeleton) that MUST drop inside core/defenses."""
    low = str(ai_unit or "").strip().lower()
    return any(key in low for key in _TOTEM_TB_SPELL_KEYS)


def _effective_spell_behavior(ai_unit: str) -> str:
    """Return spell behavior defensively, guaranteeing Totem/TB spells stagger single waves."""
    if _is_totem_or_tb_spell(ai_unit):
        return "stagger_single"
    return classify_spell_behavior(ai_unit)


def _core_first_zones(corridor: list, valid_points: set) -> list:
    """Return core-first inner Z* zones (Z5 first, then forward defense corridor), never outer P1..P16."""
    inner = [
        z for z in (corridor or [])
        if z in valid_points and str(z).upper().startswith("Z")
    ]
    ordered = []
    if "Z5" in valid_points:
        ordered.append("Z5")
    for z in inner:
        if z not in ordered:
            ordered.append(z)
    if not ordered:
        for z in ("Z5", "Z2", "Z4", "Z6", "Z8", "Z1", "Z3", "Z7", "Z9"):
            if z in valid_points:
                ordered.append(z)
                break
    return ordered or ["Z5"]


def _buff_spell_corridor_for_side(attack_side: str, base_map: dict, valid_points: set) -> list:
    """Return the 4-zone forward troop push corridor for `attack_side` (Entry -> Forward Flank -> Core -> Deep Core).
    Prevents Haste/Rage/Heal from ever landing on opposite empty corners of the map.
    """
    side = attack_side if attack_side in SIDE_POINTS else "NW"
    full_path = [z for z in _spell_path_for_side(side) if z in valid_points]
    corridor = full_path[:4]
    if corridor:
        return corridor
    if "Z5" in valid_points:
        return ["Z5"]
    return [next(iter(valid_points))] if valid_points else ["Z5"]


def _are_adjacent_outer_points(points) -> bool:
    """Return True if `points` contains >=2 distinct outer P1..P16 points that are adjacent."""
    if not isinstance(points, (list, tuple)) or len(points) < 2:
        return False
    indices = []
    for p in points:
        idx = _OUTER_INDEX.get(p)
        if idx is None:
            return False
        indices.append(idx)
    uniq = sorted(set(indices))
    if len(uniq) < 2:
        return False
    if all(b - a == 1 for a, b in zip(uniq, uniq[1:])):
        return True
    if len(uniq) == 2 and uniq == [0, len(OUTER_POINT_IDS) - 1]:
        return True
    return False


def _infer_deploy_style(raw_style, points, qty: int, stype_low: str) -> str:
    """Resolve deploy style (`corners`, `line`, or `point`) for a normalized deploy step.

    - Spells always use `"point"`.
    - Explicit valid `"style"` on non-spell deploy steps is preserved.
    - Otherwise infers `"corners"` for the 2 side endpoints (`[P1,P4]`, `[P5,P8]`, `[P9,P12]`, `[P13,P16]`),
      `"line"` for outer Troop steps with `qty >= 3` across `>= 2` adjacent points, else `"point"`.
    """
    is_spell = stype_low in ("spell", "spells")
    if is_spell:
        return "point"
    explicit = str(raw_style or "").strip().lower()
    if explicit in _VALID_DEPLOY_STYLES:
        return explicit
    pts = list(points or [])
    if len(pts) == 2 and frozenset(pts) in _SIDE_CORNER_PAIRS:
        return "corners"
    if _is_troop_slot_type(stype_low) and int(qty) >= 3 and _are_adjacent_outer_points(pts):
        return "line"
    return "point"


def _parse_slot_number(raw_slot):
    """Parse integer slot number from int or `'S1'`-style string."""
    if isinstance(raw_slot, bool):
        return None
    if isinstance(raw_slot, int):
        return raw_slot
    s = str(raw_slot or "").strip()
    if not s:
        return None
    if s[0] in ("s", "S") and s[1:].isdigit():
        return int(s[1:])
    try:
        return int(s)
    except (ValueError, TypeError):
        return None


def _normalize_equipment_list(raw_eq) -> list:
    """Normalize optional Hero equipment list into up to 2 clean short strings."""
    if isinstance(raw_eq, str):
        raw_items = [tok.strip() for tok in raw_eq.split(",")]
    elif isinstance(raw_eq, (list, tuple)):
        raw_items = list(raw_eq)
    else:
        return []
    result = []
    seen_low = set()
    for eq in raw_items:
        clean = str(eq or "").replace("\u2014", "-").strip()[:32]
        low = clean.lower()
        if not clean or low in ("none", "unknown", "n/a", "na", "auto", "empty", "-"):
            continue
        if low in seen_low:
            continue
        seen_low.add(low)
        result.append(clean)
        if len(result) >= 2:
            break
    return result


def _is_unit_compatible_with_slot_type(unit_name: str, slot_type: str) -> bool:
    """Reject obvious category mismatches (e.g. 'Royal Champion' scanned into a 'Spells' slot)."""
    u = str(unit_name or "").strip()
    st = str(slot_type or "").strip().lower()
    if not u or not st:
        return False
    info = get_item_knowledge(u)
    if not isinstance(info, dict):
        # Unknown/custom unit name: allow unless it clearly contains a contradicting keyword
        u_low = u.lower()
        if st in ("spell", "spells"):
            return not any(k in u_low for k in ("king", "queen", "warden", "champion", "prince", "blimp", "dragon"))
        if st == "hero":
            return "spell" not in u_low
        return True
    cat = str(info.get("category", "")).strip().lower()
    if st in ("spell", "spells"):
        return cat == "spell"
    if st == "hero":
        return cat == "hero"
    if st in ("siege", "cc"):
        return cat in ("siege", "troop")
    # Troops / Naga / Balloon
    return cat in ("troop", "siege")


def _normalize_scanned_army(raw_scanned, slot_meta: dict) -> list:
    """Parse and validate LLM-reported `scanned_army` entries against active `slot_meta`."""
    if not isinstance(raw_scanned, list):
        return []
    seen = {}
    for entry in raw_scanned:
        if not isinstance(entry, dict):
            continue
        slot_num = _parse_slot_number(entry.get("slot"))
        if slot_num is None or slot_num not in slot_meta or slot_num in seen:
            continue
        unit = str(entry.get("unit", "") or "").strip()[:48]
        if not unit or unit.lower() in ("auto", "unknown", "none", "empty", "n/a"):
            continue
        slot_type = slot_meta[slot_num].get("type", "")
        if not _is_unit_compatible_with_slot_type(unit, slot_type):
            continue
        role = str(entry.get("role", "") or "").strip()[:32]
        raw_qty = entry.get("qty", slot_meta[slot_num]["qty"])
        qty_val = slot_meta[slot_num]["qty"]
        if isinstance(raw_qty, str):
            digits = re.sub(r"[^0-9]", "", raw_qty)
            if digits:
                qty_val = max(1, int(digits))
        else:
            try:
                qty_val = max(1, int(raw_qty))
            except (ValueError, TypeError):
                qty_val = slot_meta[slot_num]["qty"]
        norm_entry = {
            "slot": slot_num,
            "unit": unit,
            "role": role,
            "qty": qty_val,
        }
        eq_list = _normalize_equipment_list(entry.get("equipment"))
        if eq_list and str(slot_type).strip().lower() == "hero":
            norm_entry["equipment"] = eq_list
        seen[slot_num] = norm_entry
    return [seen[k] for k in sorted(seen.keys())]


def _hydrate_slot_meta(slot_meta: dict, scanned_army) -> None:
    """Upgrade `Auto`/empty `slot_meta[slot]["ai_unit"]` and optional `equipment` from `scanned_army` in place.

    NEVER overwrites an explicit user-configured unit and NEVER hydrates category-mismatched units.
    """
    if not isinstance(slot_meta, dict) or not isinstance(scanned_army, list):
        return
    for entry in scanned_army:
        if not isinstance(entry, dict):
            continue
        slot_num = _parse_slot_number(entry.get("slot"))
        if slot_num is None or slot_num not in slot_meta:
            continue
        slot_type = slot_meta[slot_num].get("type", "")
        unit = str(entry.get("unit", "") or "").strip()
        if (
            unit
            and unit.lower() not in ("auto", "unknown", "none", "empty", "n/a")
            and _is_unit_compatible_with_slot_type(unit, slot_type)
        ):
            current = str(slot_meta[slot_num].get("ai_unit", "") or "").strip()
            if not current or current.lower() == "auto":
                slot_meta[slot_num]["ai_unit"] = unit
        eq_list = _normalize_equipment_list(entry.get("equipment"))
        if eq_list and str(slot_type).strip().lower() == "hero" and not slot_meta[slot_num].get("equipment"):
            slot_meta[slot_num]["equipment"] = eq_list


def _build_hydrated_slots_copy(slots_list: list, scanned_army: list, slot_limit=None) -> list:
    """Return a non-mutating copy of `slots_list` with `Auto`/empty slots hydrated from `scanned_army`."""
    hydrated = [dict(s) if isinstance(s, dict) else s for s in slots_list]
    if not scanned_army:
        return hydrated
    limit = len(hydrated) if slot_limit is None else min(len(hydrated), max(0, int(slot_limit)))
    by_slot = {}
    for entry in scanned_army:
        if not isinstance(entry, dict):
            continue
        s_num = _parse_slot_number(entry.get("slot"))
        unit = str(entry.get("unit", "") or "").strip()
        eq_list = _normalize_equipment_list(entry.get("equipment"))
        if s_num is not None and (
            (unit and unit.lower() not in ("auto", "unknown", "none", "empty", "n/a"))
            or eq_list
        ):
            by_slot[s_num] = (unit, str(entry.get("role", "") or "").strip(), eq_list)
    for idx in range(limit):
        slot_cfg = hydrated[idx]
        if not isinstance(slot_cfg, dict):
            continue
        info = by_slot.get(idx + 1)
        if not info:
            continue
        unit, role, eq_list = info
        slot_type = slot_cfg.get("type", "")
        current = str(slot_cfg.get("ai_unit", "") or "").strip()
        if (
            unit
            and unit.lower() not in ("auto", "unknown", "none", "empty", "n/a")
            and _is_unit_compatible_with_slot_type(unit, slot_type)
            and (not current or current.lower() == "auto")
        ):
            slot_cfg["ai_unit"] = unit
        if role and not slot_cfg.get("scanned_role"):
            slot_cfg["scanned_role"] = role
        if eq_list and str(slot_type).strip().lower() == "hero" and not slot_cfg.get("equipment"):
            slot_cfg["equipment"] = list(eq_list)
    return hydrated


_FREEZE_DEFENSE_PRIORITY = {
    "monolith": 100,
    "inferno": 95,
    "town_hall": 92,
    "scattershot": 90,
    "eagle": 86,
    "firespitter": 84,
    "spell_tower": 80,
    "air_defense": 75,
    "multi_archer_tower": 70,
    "ricochet_cannon": 70,
    "multi_gear_tower": 70,
    "xbow": 65,
    "air_sweeper": 60,
}

_OVERGROWTH_DEFENSE_PRIORITY = {
    "monolith": 100,
    "spell_tower": 94,
    "firespitter": 92,
    "scattershot": 90,
    "inferno": 88,
    "eagle": 85,
    "multi_archer_tower": 76,
    "ricochet_cannon": 76,
    "multi_gear_tower": 74,
    "xbow": 70,
    "air_defense": 65,
    "town_hall": 50,
}

_ZAP_DEFENSE_PRIORITY = {
    "air_defense": 96,
    "monolith": 94,
    "eagle": 90,
    "scattershot": 86,
    "inferno": 84,
    "air_sweeper": 82,
    "spell_tower": 78,
}

_TOTEM_DEFENSE_PRIORITY = {
    "monolith": 100,
    "air_defense": 98,
    "inferno": 96,
    "scattershot": 94,
    "town_hall": 92,
    "eagle": 90,
    "firespitter": 86,
    "multi_archer_tower": 80,
    "ricochet_cannon": 78,
    "multi_gear_tower": 76,
    "xbow": 72,
    "spell_tower": 68,
    "air_sweeper": 62,
}


def _select_pinpoint_spell_targets(
    unit_name: str,
    attack_side: str,
    base_map: dict,
    valid_points: set,
    path_zones: list,
):
    """Select prioritized pinned YOLO `D1..Dn` targets for Lightning / Freeze / Overgrowth / Totem TB spells,
    falling back cleanly to `path_zones` (or core-first inner zones for TB spells) when no pinned markers exist.

    Returns `(ordered_targets, has_pinned_targets)`.
    """
    low_u = str(unit_name or "").strip().lower()
    is_zap = "lightning" in low_u or "zap" in low_u
    is_freeze = "freeze" in low_u
    is_og = "overgrowth" in low_u or low_u == "og"
    is_tb = _is_totem_or_tb_spell(low_u)
    if not (is_zap or is_freeze or is_og or is_tb):
        return list(path_zones), False

    fallback_zones = _core_first_zones(path_zones, valid_points) if is_tb else list(path_zones)

    pinned_in_map = sorted(
        (p for p in valid_points if isinstance(p, str) and p.startswith("D") and p[1:].isdigit()),
        key=lambda m: int(m[1:]),
    )
    if not pinned_in_map:
        # Even without D markers, check zap_clusters nearest_zone for Lightning if available
        if is_zap and isinstance(base_map, dict) and base_map.get("yolo_detections"):
            try:
                from tactical_planner import find_zap_clusters

                clusters = find_zap_clusters(base_map)
                z_hits = []
                for cl in clusters:
                    nz = str(cl.get("nearest_zone", "") or "").strip().upper()
                    if nz in valid_points and nz not in z_hits:
                        z_hits.append(nz)
                if z_hits:
                    return z_hits + [z for z in fallback_zones if z not in z_hits], True
            except Exception:
                pass
        return fallback_zones, False

    pinned_set = set(pinned_in_map)
    d_targets = []

    # 1. For Lightning, prefer multi-value Zap clusters first
    if is_zap and isinstance(base_map, dict):
        try:
            from tactical_planner import find_zap_clusters

            for cl in find_zap_clusters(base_map):
                for mk in cl.get("markers") or ():
                    m_up = str(mk or "").strip().upper()
                    if m_up in pinned_set and m_up not in d_targets:
                        d_targets.append(m_up)
        except Exception:
            pass

    # 2. Rank pinned YOLO defenses by tactical priority + arrival ETA along `attack_side`
    eta_by_marker = {}
    if isinstance(base_map, dict):
        try:
            from tactical_planner import estimate_defense_arrival_times

            for item in estimate_defense_arrival_times(base_map, attack_side):
                mk = str(item.get("marker", "") or "").strip().upper()
                if mk:
                    eta_by_marker[mk] = float(item.get("est_arrival_t", 999.0))
        except Exception:
            pass

    prio_table = (
        _ZAP_DEFENSE_PRIORITY
        if is_zap
        else (
            _TOTEM_DEFENSE_PRIORITY
            if is_tb
            else (_FREEZE_DEFENSE_PRIORITY if is_freeze else _OVERGROWTH_DEFENSE_PRIORITY)
        )
    )
    yolo_dets = base_map.get("yolo_detections") if isinstance(base_map, dict) else None
    if isinstance(yolo_dets, list) and yolo_dets:
        ranked = []
        for det in yolo_dets:
            if not isinstance(det, dict):
                continue
            mk = str(det.get("marker", "") or "").strip().upper()
            if mk not in pinned_set or mk in d_targets:
                continue
            cls_name = str(det.get("class", "") or "").strip().lower()
            try:
                det_prio = int(det.get("priority", 10))
            except (ValueError, TypeError):
                det_prio = 10
            tactical_prio = prio_table.get(cls_name, det_prio)
            eta = eta_by_marker.get(mk, 999.0)
            ranked.append((-tactical_prio, eta, int(mk[1:]), mk))
        ranked.sort()
        for _, _, _, mk in ranked:
            if mk not in d_targets:
                d_targets.append(mk)

    # 3. Append any remaining pinned D markers present in `base_map["points"]`
    for mk in pinned_in_map:
        if mk not in d_targets:
            d_targets.append(mk)

    combined = d_targets + [z for z in fallback_zones if z not in d_targets]
    return combined, bool(d_targets)


def _build_geometry_summary(base_map, slots=None, slot_limit=None) -> str:
    """Build a compact 1-line Pro Geometry summary (zero em-dashes) from tactical_planner."""
    if not isinstance(base_map, dict):
        return ""
    try:
        from tactical_planner import build_pro_geometry_report

        report = build_pro_geometry_report(base_map, slots=slots, slot_limit=slot_limit)
    except Exception:
        return ""
    if not isinstance(report, dict):
        return ""

    parts = []
    best_side = str(report.get("best_side") or "").strip()
    if best_side:
        parts.append(f"Best: {best_side}")

    siege = report.get("siege_entry")
    if isinstance(siege, dict) and siege.get("entry_point") and siege.get("target_marker"):
        entry_pt = str(siege["entry_point"]).strip()
        target_m = str(siege["target_marker"]).strip()
        try:
            pop_t = float(siege.get("est_pop_t", 0.0))
            parts.append(f"Siege: {entry_pt}->{target_m} ({pop_t:.1f}s)")
        except (ValueError, TypeError):
            parts.append(f"Siege: {entry_pt}->{target_m}")

    zaps = report.get("zap_clusters")
    if isinstance(zaps, list) and zaps:
        top_zap = zaps[0]
        if isinstance(top_zap, dict) and top_zap.get("markers"):
            markers_str = "+".join(
                str(m).strip() for m in top_zap["markers"] if str(m).strip()
            )
            if markers_str:
                parts.append(f"Zap: {markers_str}")

    ga = report.get("giant_arrow")
    if isinstance(ga, dict) and ga.get("spawn_point"):
        sp = str(ga["spawn_point"]).strip()
        try:
            cnt = int(ga.get("hit_count", len(ga.get("hits") or [])))
        except (ValueError, TypeError):
            cnt = 0
        if cnt > 0:
            parts.append(f"GiantArrow: {sp} ({cnt} hits)")
        else:
            parts.append(f"GiantArrow: {sp}")

    return " | ".join(parts).replace("\u2014", "-")


def _compute_troop_phase_anchors(timeline, slot_meta, attack_side: str):
    """Return `(has_troops, first_troop_t, main_troop_t)` from deploy steps in `timeline`."""
    side = attack_side if attack_side in SIDE_POINTS else "NW"
    side_pts = SIDE_POINTS[side]
    middle_set = set(side_pts[1:3]) if len(side_pts) >= 4 else set(side_pts)

    troop_steps = []
    for st in timeline:
        if str(st.get("action", "deploy")).strip().lower() != "deploy":
            continue
        try:
            s_num = int(st.get("slot", 0))
            t_val = float(st.get("t", 0.0))
        except (ValueError, TypeError):
            continue
        meta = slot_meta.get(s_num)
        if not meta or not _is_troop_slot_type(meta["type"]):
            continue
        troop_steps.append((t_val, st.get("points") or []))

    if not troop_steps:
        return False, 0.0, 0.0

    first_troop_t = min(t for t, _ in troop_steps)
    core_times = [t for t, pts in troop_steps if any(p in middle_set for p in pts)]
    if not core_times:
        core_times = [t for t, _ in troop_steps if t > first_troop_t]
    main_troop_t = min(core_times) if core_times else first_troop_t
    return True, first_troop_t, main_troop_t


def ensure_army_completeness(plan: dict, base_map: dict, slots, slot_limit=None) -> dict:
    """Guarantee that EVERY active calibrated non-Empty slot has 100% of its configured qty
    scheduled in `plan["timeline"]`, following the 5-Phase CoC Battle Choreography.

    LLMs occasionally omit later slots (e.g. Heroes, secondary Troops, or Spells) or deploy
    only qty=1 of a multi-unit Spell slot. This deterministic post-pass supplements any
    undeployed/under-deployed active slots on the chosen `attack_side`, respecting Red-Area
    legality (P1..P16 for Troops/Siege/CC/Heroes), Spell behavior (stackable / stagger_single
    / spread_wave), no-spell-before-troops timing, and Grand Warden Eternal Tome scheduling.
    """
    if not isinstance(plan, dict) or not isinstance(base_map, dict):
        return plan

    valid_points = set((base_map.get("points") or {}).keys()) or set(ALL_POINT_IDS)
    slots_list = list(slots or [])
    limit = len(slots_list) if slot_limit is None else min(len(slots_list), max(0, int(slot_limit)))

    slot_meta = {}
    for idx, slot_cfg in enumerate(slots_list[:limit], start=1):
        if not isinstance(slot_cfg, dict):
            continue
        stype = str(slot_cfg.get("type", "")).strip()
        if not stype or stype.lower() == "empty":
            continue
        try:
            configured_qty = max(1, int(slot_cfg.get("qty", 1)))
        except (ValueError, TypeError):
            configured_qty = 1
        slot_meta[idx] = {
            "type": stype,
            "ai_unit": str(slot_cfg.get("ai_unit", "Auto")).strip() or "Auto",
            "qty": configured_qty,
            "equipment": _normalize_equipment_list(slot_cfg.get("equipment")),
        }

    if not slot_meta:
        return plan

    _hydrate_slot_meta(slot_meta, plan.get("scanned_army"))

    timeline = [dict(st) for st in (plan.get("timeline") or []) if isinstance(st, dict)]
    selected_points = list(plan.get("selected_points") or [])
    attack_side = str(plan.get("attack_side", "")).strip().upper()
    if attack_side not in SIDE_POINTS:
        attack_side = "NW"

    used_deploy_qty = {}
    troop_times = []
    hero_times = []
    spell_times = []
    slot_last_deploy_t = {}
    slot_first_deploy_t = {}
    hero_ability_slots = set()
    for st in timeline:
        act = str(st.get("action", "deploy")).strip().lower()
        try:
            s_num = int(st.get("slot", 0))
            t_val = float(st.get("t", 0.0))
        except (ValueError, TypeError):
            continue
        if act == "ability":
            hero_ability_slots.add(s_num)
            continue
        if act != "deploy":
            continue
        try:
            qty = max(1, int(st.get("qty", 1)))
        except (ValueError, TypeError):
            continue
        used_deploy_qty[s_num] = used_deploy_qty.get(s_num, 0) + qty
        if s_num not in slot_first_deploy_t or t_val < slot_first_deploy_t[s_num]:
            slot_first_deploy_t[s_num] = t_val
        if s_num not in slot_last_deploy_t or t_val > slot_last_deploy_t[s_num]:
            slot_last_deploy_t[s_num] = t_val
        meta = slot_meta.get(s_num)
        if not meta:
            continue
        stype_low = meta["type"].lower()
        if stype_low in ("spell", "spells"):
            spell_times.append(t_val)
        elif stype_low == "hero":
            hero_times.append(t_val)
        else:
            troop_times.append(t_val)

    flank_pts, core_pts = _pick_side_outer_points(attack_side, base_map)
    path_zones = [z for z in _spell_path_for_side(attack_side) if z in valid_points]
    if not path_zones:
        path_zones = ["Z5"] if "Z5" in valid_points else [next(iter(valid_points))]
    buff_corridor = _buff_spell_corridor_for_side(attack_side, base_map, valid_points)

    last_troop_t = max(troop_times) if troop_times else 0.0
    last_hero_t = max(hero_times) if hero_times else max(last_troop_t + 0.8, 3.0)
    last_spell_t = max(spell_times) if spell_times else max(last_hero_t + 1.0, 5.2)

    added_any = False
    hero_cursor = 0
    spell_cursor = 0

    def _add_step(t_val, slot_num, pts, qty, note, action="deploy", style=None):
        nonlocal added_any
        clamped_t = round(max(0.0, min(90.0, float(t_val))), 2)
        step_dict = {
            "t": clamped_t,
            "slot": slot_num,
            "action": action,
            "points": list(pts),
            "qty": int(qty),
            "note": note,
        }
        if action == "deploy":
            stype_l = slot_meta.get(slot_num, {}).get("type", "").lower()
            step_dict["style"] = _infer_deploy_style(style, pts, int(qty), stype_l)
        timeline.append(step_dict)
        if action == "deploy":
            if slot_num not in slot_first_deploy_t or clamped_t < slot_first_deploy_t[slot_num]:
                slot_first_deploy_t[slot_num] = clamped_t
            if slot_num not in slot_last_deploy_t or clamped_t > slot_last_deploy_t[slot_num]:
                slot_last_deploy_t[slot_num] = clamped_t
        elif action == "ability":
            hero_ability_slots.add(slot_num)
        for p in pts:
            if p not in selected_points:
                selected_points.append(p)
        added_any = True
        return clamped_t

    # Process missing slots in CoC phase order: Troops -> Siege/CC -> Heroes -> Spells
    def _phase_key(s_num):
        st_low = slot_meta[s_num]["type"].lower()
        if st_low in ("spell", "spells"):
            return (3, s_num)
        if st_low == "hero":
            return (2, s_num)
        if st_low in ("siege", "cc"):
            return (1, s_num)
        return (0, s_num)

    for slot_num in sorted(slot_meta.keys(), key=_phase_key):
        meta = slot_meta[slot_num]
        already_used = used_deploy_qty.get(slot_num, 0)
        remaining = meta["qty"] - already_used
        if remaining <= 0:
            continue

        stype_low = meta["type"].lower()
        unit_lbl = meta["ai_unit"] if meta["ai_unit"].lower() != "auto" else meta["type"]

        if stype_low in ("spell", "spells"):
            _has_tr, first_troop_t, main_troop_t = _compute_troop_phase_anchors(
                timeline, slot_meta, attack_side
            )
            spell_min_t = max(first_troop_t + 3.5, main_troop_t + 2.5)
            if _is_poison_spell(meta["ai_unit"]):
                spell_min_t = max(spell_min_t, main_troop_t + 5.5)
            elif _is_revive_spell(meta["ai_unit"]):
                spell_min_t = max(spell_min_t, 16.0)
            behavior = _effective_spell_behavior(meta["ai_unit"])
            is_tb_spell = _is_totem_or_tb_spell(meta["ai_unit"])
            tb_fallback = _core_first_zones(buff_corridor, valid_points) if is_tb_spell else path_zones
            pin_targets, has_pinned = _select_pinpoint_spell_targets(
                meta["ai_unit"], attack_side, base_map, valid_points, tb_fallback
            )
            if behavior == "stackable":
                if has_pinned and pin_targets:
                    z_pt = pin_targets[0]
                else:
                    z_pt = path_zones[spell_cursor % len(path_zones)]
                t_w = 0.0 if (already_used == 0 and not spell_times) else (last_spell_t + 1.0)
                t_added = _add_step(t_w, slot_num, [z_pt], remaining, f"Auto-complete {unit_lbl} on {z_pt}")
                last_spell_t = max(last_spell_t, t_added)
                spell_cursor += 1
            elif behavior == "stagger_single":
                slot_prev = slot_last_deploy_t.get(slot_num)
                t_base = max(last_spell_t + 2.0, spell_min_t, 6.0)
                if slot_prev is not None:
                    t_base = max(t_base, slot_prev + 4.5)
                for wave in range(remaining):
                    if has_pinned and pin_targets:
                        z_pt = pin_targets[wave % len(pin_targets)]
                    elif is_tb_spell and tb_fallback:
                        z_pt = tb_fallback[wave % len(tb_fallback)]
                    else:
                        z_pt = path_zones[(spell_cursor + wave) % len(path_zones)]
                    t_w = t_base + wave * 4.5
                    _add_step(t_w, slot_num, [z_pt], 1, f"Auto-complete {unit_lbl} wave {wave + 1}")
                last_spell_t = max(last_spell_t, t_base + 1.5)
                spell_cursor += 1
            else:
                low_u = meta["ai_unit"].lower()
                is_buff_corr = _is_buff_corridor_spell(meta["ai_unit"])
                target_zones = buff_corridor if is_buff_corr else path_zones
                per_wave = 2 if ("haste" in low_u or remaining >= 6) else 1
                wave_gap = 2.8 if is_buff_corr else 2.5
                slot_prev = slot_last_deploy_t.get(slot_num)
                t_base = max(last_spell_t + 1.8, spell_min_t, 5.2)
                if slot_prev is not None:
                    t_base = max(t_base, slot_prev + wave_gap)
                rem_w = remaining
                wave = 0
                while rem_w > 0:
                    wq = min(per_wave, rem_w)
                    if is_buff_corr:
                        # Forward-only progression: never cycle back to already-cleared entry zones late!
                        if wq >= 2 and len(target_zones) >= 2:
                            if wave == 0:
                                z_a, z_b = target_zones[0], target_zones[1]
                            else:
                                # Wave 1+ stays in core & deep core (Z5 + deepest corridor zone)
                                idx_a = min(len(target_zones) - 2, 2)
                                idx_b = len(target_zones) - 1
                                z_a, z_b = target_zones[idx_a], target_zones[idx_b]
                            wpts = [z_a, z_b] if z_a != z_b else [z_a]
                        else:
                            idx_f = min(wave, len(target_zones) - 1)
                            wpts = [target_zones[idx_f]]
                    else:
                        if wq >= 2 and len(target_zones) >= 2:
                            z_a = target_zones[(spell_cursor + wave * 2) % len(target_zones)]
                            z_b = target_zones[(spell_cursor + wave * 2 + 1) % len(target_zones)]
                            wpts = [z_a, z_b] if z_a != z_b else [z_a]
                        else:
                            wpts = [target_zones[(spell_cursor + wave) % len(target_zones)]]
                    t_w = t_base + wave * wave_gap
                    _add_step(t_w, slot_num, wpts, wq, f"Auto-complete {unit_lbl} wave {wave + 1}")
                    rem_w -= wq
                    wave += 1
                last_spell_t = max(last_spell_t, t_base + 1.4)
                spell_cursor += 1
        elif stype_low == "hero":
            _has_tr, first_troop_t, main_troop_t = _compute_troop_phase_anchors(
                timeline, slot_meta, attack_side
            )
            u_low = meta["ai_unit"].lower()
            eq_blob = " ".join(str(e or "").lower() for e in (meta.get("equipment") or ()))
            is_rc = ("royal champion" in u_low or "champion" in u_low or u_low == "rc")
            is_flank_hero = (
                "king" in u_low or u_low == "bk" or "queen" in u_low or u_low == "aq"
            )
            if is_rc and "rocket spear" not in eq_blob:
                pt = flank_pts[-1]
                t_w = max(last_hero_t + 0.6, main_troop_t + 4.5)
                note = f"Auto-complete {unit_lbl} backend flank"
            elif is_flank_hero or is_rc:
                pt = flank_pts[hero_cursor % len(flank_pts)]
                t_w = max(last_hero_t + 0.5, first_troop_t + 1.5)
                note = f"Auto-complete {unit_lbl} on flank"
            else:
                pt = core_pts[hero_cursor % len(core_pts)]
                t_w = max(last_hero_t + 0.5, first_troop_t + 1.5)
                note = f"Auto-complete {unit_lbl} behind core"
            t_added = _add_step(t_w, slot_num, [pt], remaining, note)
            last_hero_t = max(last_hero_t, t_added)
            hero_cursor += 1
        elif stype_low in ("siege", "cc"):
            _has_tr, first_troop_t, _main_tr = _compute_troop_phase_anchors(
                timeline, slot_meta, attack_side
            )
            t_w = max(last_troop_t + 0.5, first_troop_t + 1.0, 2.5)
            t_added = _add_step(t_w, slot_num, [core_pts[0]], remaining, f"Auto-complete {unit_lbl} toward core")
            last_troop_t = max(last_troop_t, t_added)
        else:
            if already_used == 0 and not troop_times and remaining >= 4:
                is_ring_base = False
                try:
                    from tactical_planner import analyze_base_structure
                    st_info = analyze_base_structure(base_map)
                    is_ring_base = (st_info.get("base_layout") == "ring_or_teaser")
                except Exception:
                    is_ring_base = False
                if is_ring_base and remaining >= 8:
                    funnel_qty = min(4, max(3, remaining // 3))
                    t_core_val = 2.8
                else:
                    funnel_qty = min(4, max(2, remaining // 4))
                    t_core_val = 2.5
                core_qty = remaining - funnel_qty
                _add_step(0.0, slot_num, flank_pts, funnel_qty, f"Auto-complete funnel {unit_lbl}", style="corners")
                t_core = _add_step(t_core_val, slot_num, core_pts, core_qty, f"Auto-complete core push {unit_lbl}")
                last_troop_t = max(last_troop_t, t_core)
                troop_times.extend([0.0, t_core])
            elif not _is_cleanup_only_troop(meta["ai_unit"]):
                # Main core troops MUST commit immediately with the core push, never held late
                t_w = min(3.2, max(2.2, min(troop_times) + 2.2)) if troop_times else 2.5
                t_added = _add_step(t_w, slot_num, core_pts, remaining, f"Auto-complete {unit_lbl} core push")
                last_troop_t = max(last_troop_t, t_added)
                troop_times.append(t_added)
            else:
                t_w = last_troop_t + 0.6 if troop_times else 2.5
                t_added = _add_step(t_w, slot_num, core_pts, remaining, f"Auto-complete {unit_lbl} cleanup")
                last_troop_t = max(last_troop_t, t_added)
                troop_times.append(t_added)

    # Auto-schedule smart role-appropriate abilities for EVERY deployed Hero without an ability step
    if 0 not in hero_ability_slots:
        _has_tr, _first_tr, main_troop_t = _compute_troop_phase_anchors(
            timeline, slot_meta, attack_side
        )
        th_eta = 0.0
        th_bomb_pad = 1.0
        try:
            from tactical_planner import analyze_base_structure, estimate_defense_arrival_times
            st_info = analyze_base_structure(base_map)
            if st_info.get("th_bomb_risk"):
                th_bomb_pad = 1.5
            eta_rows = estimate_defense_arrival_times(
                base_map,
                attack_side,
                main_troop_t=main_troop_t,
                speed_px_per_sec=58.0,
            )
            for row in eta_rows:
                cls_low = str(row.get("class", "")).strip().lower()
                if cls_low in ("town_hall", "monolith", "scattershot"):
                    eta_val = float(row.get("est_arrival_t", 0.0))
                    if eta_val > 0.0:
                        th_eta = min(14.0, eta_val)
                        break
        except Exception:
            th_eta = 0.0
        for slot_num in sorted(slot_meta.keys()):
            meta = slot_meta[slot_num]
            if meta["type"].lower() != "hero":
                continue
            if slot_num not in slot_first_deploy_t or slot_num in hero_ability_slots:
                continue
            deploy_t = slot_first_deploy_t[slot_num]
            u_low = str(meta["ai_unit"] or "").strip().lower()
            eq_low = " ".join(str(e or "").lower() for e in (meta.get("equipment") or ()))
            if _is_warden_unit(u_low):
                if "fireball" in eq_low and "eternal tome" not in eq_low:
                    ab_t = round(min(90.0, deploy_t + 2.5), 2)
                    ab_note = "Auto-complete Grand Warden Fireball"
                else:
                    ab_t = round(min(90.0, max(deploy_t + 7.0, main_troop_t + 8.5, th_eta + th_bomb_pad)), 2)
                    ab_note = "Auto-complete Grand Warden Eternal Tome"
            elif "queen" in u_low or u_low == "aq":
                if "giant arrow" in eq_low:
                    ab_t = round(min(90.0, deploy_t + 0.8), 2)
                    ab_note = "Auto-complete Archer Queen Giant Arrow"
                else:
                    ab_t = round(min(90.0, max(deploy_t + 9.0, main_troop_t + 9.5)), 2)
                    ab_note = "Auto-complete Archer Queen ability"
            elif "king" in u_low or u_low == "bk":
                if "earthquake boots" in eq_low or "eq boots" in eq_low or "eqboots" in eq_low:
                    ab_t = round(min(90.0, deploy_t + 2.5), 2)
                    ab_note = "Auto-complete Barbarian King Earthquake Boots"
                else:
                    ab_t = round(min(90.0, max(deploy_t + 8.5, main_troop_t + 9.0)), 2)
                    ab_note = "Auto-complete Barbarian King ability"
            elif "royal champion" in u_low or "champion" in u_low or u_low == "rc":
                if "rocket spear" in eq_low:
                    ab_t = round(min(90.0, deploy_t + 1.0), 2)
                    ab_note = "Auto-complete Royal Champion Rocket Spear"
                else:
                    ab_t = round(min(90.0, max(deploy_t + 8.0, main_troop_t + 10.0)), 2)
                    ab_note = "Auto-complete Royal Champion ability"
            else:
                hero_lbl = meta["ai_unit"] if u_low not in ("", "auto") else "Hero"
                ab_t = round(min(90.0, max(deploy_t + 8.5, main_troop_t + 9.0)), 2)
                ab_note = f"Auto-complete {hero_lbl} ability"
            _add_step(
                ab_t,
                slot_num,
                [],
                1,
                ab_note,
                action="ability",
            )

    if not added_any:
        return plan

    timeline.sort(key=lambda item: item["t"])
    updated = dict(plan)
    updated["timeline"] = timeline
    updated["selected_points"] = selected_points
    return updated


def validate_and_normalize_plan(
    raw_data,
    base_map,
    slots,
    slot_limit=None,
    ensure_complete: bool = False,
) -> dict:
    """Strictly validate and normalize an LLM battle plan against base_map and slots.

    - Strips markdown fences if `raw_data` is str and parses JSON.
    - Filters slots to valid 1..limit non-Empty slots.
    - Enforces Red-Area Legality: Troops/Siege/CC/Hero deploys on Z1..Z9 remap to nearest P1..P16.
    - Enforces Spell Behavior: stagger_single splits qty>=2 by 4.5s; spread_wave splits single-point
      spam qty>=3; stackable (Lightning/Earthquake) allows stacking on 1 zone.
    - Enforces Hero Ability & Siege Pop Guards: drops invalid slot types and clamps timing after deploy.
    - Caps cumulative `deploy` qty per slot to its configured stock.
    - Clamps timestamps `t` to `[0.0, 90.0]` and sorts chronologically.
    - Raises `ValueError` if resulting timeline is empty so caller triggers fallback cleanly.
    """
    data = _parse_json_object(raw_data)
    if not isinstance(base_map, dict) or not isinstance(base_map.get("points"), dict):
        raise ValueError("Invalid base_map provided for plan validation")

    valid_points = set(base_map["points"].keys())
    if not valid_points:
        valid_points = set(ALL_POINT_IDS)

    red_stats = base_map.get("red_area_stats") if isinstance(base_map.get("red_area_stats"), dict) else {}
    point_safety = red_stats.get("point_safety") if isinstance(red_stats.get("point_safety"), dict) else {}

    slots_list = list(slots or [])
    limit = len(slots_list) if slot_limit is None else min(len(slots_list), max(0, int(slot_limit)))

    slot_meta = {}
    for idx, slot_cfg in enumerate(slots_list[:limit], start=1):
        if not isinstance(slot_cfg, dict):
            continue
        stype = str(slot_cfg.get("type", "")).strip()
        if not stype or stype.lower() == "empty":
            continue
        try:
            configured_qty = max(1, int(slot_cfg.get("qty", 1)))
        except (ValueError, TypeError):
            configured_qty = 1
        slot_meta[idx] = {
            "type": stype,
            "ai_unit": str(slot_cfg.get("ai_unit", "Auto")).strip() or "Auto",
            "qty": configured_qty,
            "equipment": _normalize_equipment_list(slot_cfg.get("equipment")),
        }

    # Parse `scanned_army` and IMMEDIATELY hydrate `Auto`/empty slots BEFORE Spell/Hero logic
    scanned_army = _normalize_scanned_army(data.get("scanned_army"), slot_meta)
    _hydrate_slot_meta(slot_meta, scanned_army)
    effective_slots = _build_hydrated_slots_copy(slots_list, scanned_army, slot_limit=limit)

    has_any_hero = any(m["type"].lower() == "hero" for m in slot_meta.values())

    raw_timeline = data.get("timeline")
    if not isinstance(raw_timeline, list):
        raise ValueError("AI plan missing 'timeline' list")

    # Determine preferred attack_side early so Red-Area & Coherent-Side remapping lock onto it
    preferred_side = str(data.get("attack_side", "")).strip().upper()
    if preferred_side not in SIDE_POINTS:
        preferred_side = ""
        raw_sel_probe = data.get("selected_points")
        if isinstance(raw_sel_probe, (list, tuple)):
            for p in raw_sel_probe:
                pid = str(p).strip().upper()
                if pid in _POINT_TO_SIDE:
                    preferred_side = _POINT_TO_SIDE[pid]
                    break
        if not preferred_side:
            for item in raw_timeline:
                if not isinstance(item, dict):
                    continue
                pts_probe = item.get("points", [])
                if isinstance(pts_probe, str):
                    pts_probe = [pts_probe]
                if isinstance(pts_probe, (list, tuple)):
                    for p in pts_probe:
                        pid = str(p).strip().upper()
                        if pid in _POINT_TO_SIDE:
                            preferred_side = _POINT_TO_SIDE[pid]
                            break
                if preferred_side:
                    break
        if not preferred_side:
            preferred_side = "NW"

    side_point_set = set(SIDE_POINTS[preferred_side])
    _flank_pts, side_core_pts = _pick_side_outer_points(preferred_side, base_map)
    side_corner_set = (
        {SIDE_POINTS[preferred_side][0], SIDE_POINTS[preferred_side][-1]}
        if len(SIDE_POINTS[preferred_side]) >= 2
        else set(SIDE_POINTS[preferred_side])
    )

    # First pass: parse, filter structurally valid items, enforce action/slot legality & Red-Area guard
    candidates = []
    for orig_idx, item in enumerate(raw_timeline):
        if not isinstance(item, dict):
            continue
        action = str(item.get("action", "deploy")).strip().lower()
        if action not in _VALID_ACTIONS:
            continue
        try:
            slot_num = int(item.get("slot"))
        except (ValueError, TypeError):
            continue

        if action == "ability":
            if slot_num == 0:
                if not has_any_hero:
                    continue
            elif slot_num not in slot_meta or slot_meta[slot_num]["type"].lower() != "hero":
                continue
        elif action == "siege_pop":
            if slot_num not in slot_meta or slot_meta[slot_num]["type"].lower() not in ("siege", "cc"):
                continue
        else:
            if slot_num not in slot_meta:
                continue

        try:
            t_val = float(item.get("t", 0.0))
        except (ValueError, TypeError):
            t_val = 0.0
        if not math.isfinite(t_val):
            t_val = 0.0
        t_val = round(max(0.0, min(90.0, t_val)), 2)

        raw_pts = item.get("points", [])
        if isinstance(raw_pts, str):
            raw_pts = [raw_pts]
        elif not isinstance(raw_pts, (list, tuple)):
            raw_pts = []
        filtered_pts = []
        for p in raw_pts:
            pid = str(p).strip().upper()
            if pid in valid_points and pid not in filtered_pts:
                filtered_pts.append(pid)

        if action == "deploy":
            if not filtered_pts:
                continue
            # Red-Area Legality Guard: Troops/Siege/CC/Hero MUST ONLY deploy on outer P1..P16
            stype_low = slot_meta[slot_num]["type"].lower()
            is_spell_slot = stype_low in ("spell", "spells")
            is_troop_slot = _is_troop_slot_type(stype_low)
            if not is_spell_slot:
                remapped_pts = []
                core_cursor = 0
                for pid in filtered_pts:
                    if pid in _OUTER_POINT_SET:
                        safe_pid = pid
                    else:
                        safe_pid = _remap_to_nearest_outer_point(
                            pid,
                            base_map,
                            preferred_side=preferred_side,
                            point_safety=point_safety,
                        )
                    # Coherent Attack-Side Funnel Lock (Troops): never scatter across other sides
                    if is_troop_slot and safe_pid and safe_pid not in side_point_set and side_core_pts:
                        chosen = None
                        for offset in range(len(side_core_pts)):
                            cand = side_core_pts[(core_cursor + offset) % len(side_core_pts)]
                            if cand not in remapped_pts:
                                chosen = cand
                                core_cursor += offset + 1
                                break
                        safe_pid = chosen or side_core_pts[0]
                    if safe_pid and safe_pid not in remapped_pts:
                        remapped_pts.append(safe_pid)
                filtered_pts = remapped_pts
                if not filtered_pts:
                    continue

        try:
            req_qty = int(item.get("qty", 1))
        except (ValueError, TypeError):
            req_qty = 1
        req_qty = max(1, req_qty)

        note = str(item.get("note", "")).strip()[:160]
        raw_style = item.get("style", "")
        candidates.append((t_val, orig_idx, slot_num, action, filtered_pts, req_qty, note, raw_style))

    # Sort chronologically before capping cumulative deploy qty so earlier steps get priority
    candidates.sort(key=lambda row: (row[0], row[1]))

    used_deploy_qty = {}
    first_deploy_t = {}
    timeline = []
    _buff_corridor = _buff_spell_corridor_for_side(preferred_side, base_map, valid_points)
    _buff_corridor_set = set(_buff_corridor)
    _spread_zones = tuple(_buff_corridor)
    for t_val, _orig_idx, slot_num, action, filtered_pts, req_qty, note, raw_style in candidates:
        if action == "deploy":
            meta = slot_meta[slot_num]
            stock = meta["qty"]
            remaining = stock - used_deploy_qty.get(slot_num, 0)
            if remaining <= 0:
                continue
            final_qty = min(req_qty, remaining)
            used_deploy_qty[slot_num] = used_deploy_qty.get(slot_num, 0) + final_qty
            if slot_num not in first_deploy_t or t_val < first_deploy_t[slot_num]:
                first_deploy_t[slot_num] = t_val

            # Spell Behavior Guard (stackable vs stagger_single vs spread_wave)
            stype_low = meta["type"].lower()
            is_spell = stype_low in ("spell", "spells")
            if is_spell:
                behavior = _effective_spell_behavior(meta["ai_unit"])
                if behavior == "stagger_single" and final_qty >= 2:
                    for wave in range(final_qty):
                        target_pt = filtered_pts[wave % len(filtered_pts)]
                        timeline.append(
                            {
                                "t": round(min(90.0, t_val + wave * 4.5), 2),
                                "slot": slot_num,
                                "action": action,
                                "style": "point",
                                "points": [target_pt],
                                "qty": 1,
                                "note": note or f"Stagger {meta['ai_unit']} wave {wave + 1}",
                            }
                        )
                    continue
                if behavior == "spread_wave" and len(filtered_pts) == 1 and final_qty >= 3:
                    low_unit = meta["ai_unit"].lower()
                    anchor = filtered_pts[0]
                    zone_ring = [z for z in _spread_zones if z in valid_points]
                    if anchor in zone_ring:
                        start_i = zone_ring.index(anchor)
                        ordered = zone_ring[start_i:] + zone_ring[:start_i]
                    else:
                        ordered = [anchor] + zone_ring
                    per_wave = 2 if ("haste" in low_unit or final_qty >= 6) else 1
                    rem_w = final_qty
                    wave = 0
                    while rem_w > 0:
                        wq = min(per_wave, rem_w)
                        if wq >= 2 and len(ordered) >= 2:
                            wpts = [ordered[(wave * 2) % len(ordered)], ordered[(wave * 2 + 1) % len(ordered)]]
                            if wpts[0] == wpts[1]:
                                wpts = [wpts[0]]
                        else:
                            wpts = [ordered[wave % len(ordered)]]
                        timeline.append(
                            {
                                "t": round(min(90.0, t_val + wave * 2.5), 2),
                                "slot": slot_num,
                                "action": action,
                                "style": "point",
                                "points": wpts,
                                "qty": wq,
                                "note": note or f"Spread {meta['ai_unit']} wave {wave + 1}",
                            }
                        )
                        rem_w -= wq
                        wave += 1
                    continue

            step_dict = {
                "t": t_val,
                "slot": slot_num,
                "action": action,
                "style": _infer_deploy_style(raw_style, filtered_pts, final_qty, stype_low),
                "points": filtered_pts,
                "qty": final_qty,
                "note": note,
            }
            timeline.append(step_dict)
            continue
        else:
            final_qty = 1

        timeline.append(
            {
                "t": t_val,
                "slot": slot_num,
                "action": action,
                "points": filtered_pts,
                "qty": final_qty,
                "note": note,
            }
        )

    # Second pass: Strict 5-Phase CoC Battle Choreography enforcement
    # 2a. Separate simultaneous t=0.0 Troop waves (funnel corners stay at 0.0, core wave >= 1.8s)
    troop_zero_waves = {}
    for step in timeline:
        if step["action"] != "deploy":
            continue
        s_num = step["slot"]
        if s_num in slot_meta and _is_troop_slot_type(slot_meta[s_num]["type"]) and step["t"] == 0.0:
            troop_zero_waves.setdefault(s_num, []).append(step)
    for _s_num, zero_steps in troop_zero_waves.items():
        if len(zero_steps) < 2:
            continue
        funnel_idx = 0
        for idx, st in enumerate(zero_steps):
            pts = st.get("points") or []
            note_low = str(st.get("note", "")).lower()
            if (pts and all(p in side_corner_set for p in pts)) or "funnel" in note_low:
                funnel_idx = idx
                break
        for idx, st in enumerate(zero_steps):
            if idx != funnel_idx:
                st["t"] = 1.8

    # 2a-bis. Main Core Troop Urgency: NEVER hold main core troops (Dragon, Balloon, Root Rider, etc.) late
    if ensure_complete:
        for step in timeline:
            if step["action"] != "deploy":
                continue
            s_num = step["slot"]
            meta = slot_meta.get(s_num)
            if not meta or not _is_troop_slot_type(meta["type"]):
                continue
            if step["t"] > 4.0 and not _is_cleanup_only_troop(meta["ai_unit"]):
                step["t"] = 2.5

    has_troops, first_troop_t, main_troop_t = _compute_troop_phase_anchors(
        timeline, slot_meta, preferred_side
    )

    # 2b. Strict No-Spell-Before-Troops Guard + Buff Spell Corridor Lock
    spell_min_t = round(min(90.0, max(first_troop_t + 3.5, main_troop_t + 2.5)), 2)
    spell_steps_by_slot = {}
    for idx, step in enumerate(timeline):
        if step["action"] != "deploy":
            continue
        s_num = step["slot"]
        meta = slot_meta.get(s_num)
        if meta and meta["type"].lower() in ("spell", "spells"):
            behavior = _effective_spell_behavior(meta["ai_unit"])
            if behavior != "stackable":
                spell_steps_by_slot.setdefault(s_num, []).append((idx, step, behavior))
    for s_num, entries in spell_steps_by_slot.items():
        entries.sort(key=lambda row: (row[1]["t"], row[0]))
        meta = slot_meta.get(s_num, {})
        ai_unit_name = meta.get("ai_unit", "")
        is_buff_corr = ensure_complete and _is_buff_corridor_spell(ai_unit_name) and bool(_buff_corridor)
        is_tb_spell = _is_totem_or_tb_spell(ai_unit_name)
        tb_targets = []
        if is_tb_spell:
            tb_fallback = _core_first_zones(_buff_corridor, valid_points)
            tb_targets, _tb_has_pinned = _select_pinpoint_spell_targets(
                ai_unit_name, preferred_side, base_map, valid_points, tb_fallback
            )
            if not tb_targets:
                tb_targets = tb_fallback
        tb_allowed_inner = set(_buff_corridor_set)
        if "Z5" in valid_points:
            tb_allowed_inner.add("Z5")
        slot_min_t = spell_min_t
        if ensure_complete:
            if _is_poison_spell(ai_unit_name):
                slot_min_t = round(min(90.0, max(slot_min_t, main_troop_t + 5.5)), 2)
            elif _is_revive_spell(ai_unit_name):
                slot_min_t = round(min(90.0, max(slot_min_t, 16.0)), 2)
        prev_t = None
        buff_cursor = 0
        tb_cursor = 0
        for _idx, step, behavior in entries:
            min_gap = 4.5 if behavior == "stagger_single" else (2.8 if is_buff_corr else 2.5)
            target_t = max(step["t"], slot_min_t)
            if prev_t is not None and target_t < prev_t + min_gap:
                target_t = prev_t + min_gap
            step["t"] = round(min(90.0, target_t), 2)
            prev_t = step["t"]
            if is_tb_spell and tb_targets:
                remapped_tb_pts = []
                for pid in step.get("points") or []:
                    is_d_marker = str(pid).startswith("D") and pid in valid_points
                    is_inner_ok = (pid not in _OUTER_POINT_SET) and (pid in tb_allowed_inner)
                    if is_d_marker or is_inner_ok:
                        cand = pid
                    else:
                        cand = tb_targets[tb_cursor % len(tb_targets)]
                        tb_cursor += 1
                    if cand not in remapped_tb_pts:
                        remapped_tb_pts.append(cand)
                    else:
                        for offset in range(len(tb_targets)):
                            alt = tb_targets[(tb_cursor + offset) % len(tb_targets)]
                            if alt not in remapped_tb_pts:
                                remapped_tb_pts.append(alt)
                                tb_cursor += offset + 1
                                break
                if remapped_tb_pts:
                    step["points"] = remapped_tb_pts
            elif is_buff_corr:
                remapped_spell_pts = []
                for pid in step.get("points") or []:
                    if pid in _buff_corridor_set or str(pid).startswith("D"):
                        cand = pid
                    else:
                        cand = _buff_corridor[buff_cursor % len(_buff_corridor)]
                        buff_cursor += 1
                    if cand not in remapped_spell_pts:
                        remapped_spell_pts.append(cand)
                    else:
                        for offset in range(len(_buff_corridor)):
                            alt = _buff_corridor[(buff_cursor + offset) % len(_buff_corridor)]
                            if alt not in remapped_spell_pts:
                                remapped_spell_pts.append(alt)
                                buff_cursor += offset + 1
                                break
                if remapped_spell_pts:
                    step["points"] = remapped_spell_pts

    # 2c. Hero & Siege Phase Alignment (when Troop steps exist)
    if has_troops:
        for step in timeline:
            if step["action"] != "deploy":
                continue
            s_num = step["slot"]
            meta = slot_meta.get(s_num)
            if not meta:
                continue
            stype_low = meta["type"].lower()
            if stype_low in ("siege", "cc"):
                unit_low = meta["ai_unit"].lower()
                if "flame flinger" not in unit_low and "siege barracks" not in unit_low:
                    siege_min_t = round(min(90.0, first_troop_t + 1.0), 2)
                    if step["t"] < siege_min_t:
                        step["t"] = siege_min_t
            elif stype_low == "hero":
                if step["t"] < first_troop_t:
                    step["t"] = round(min(90.0, first_troop_t + 1.5), 2)

    # Recompute first_deploy_t after phase alignment before clamping Hero ability & Siege pop
    first_deploy_t = {}
    for step in timeline:
        if step["action"] == "deploy":
            s_num = step["slot"]
            if s_num not in first_deploy_t or step["t"] < first_deploy_t[s_num]:
                first_deploy_t[s_num] = step["t"]

    # 2d. Clamp Hero ability & Siege pop timestamps relative to actual deploy_t
    hero_deploy_times = [
        dt for s_idx, dt in first_deploy_t.items()
        if s_idx in slot_meta and slot_meta[s_idx]["type"].lower() == "hero"
    ]
    for step in timeline:
        act = step["action"]
        s_num = step["slot"]
        if act == "ability":
            if s_num == 0:
                if hero_deploy_times:
                    if ensure_complete:
                        min_t = round(min(90.0, max(min(hero_deploy_times) + 4.5, main_troop_t + 5.5)), 2)
                    else:
                        min_t = round(min(90.0, min(hero_deploy_times) + 2.0), 2)
                    if step["t"] < min_t:
                        step["t"] = min_t
            elif s_num in first_deploy_t:
                unit_low = slot_meta[s_num]["ai_unit"].lower()
                note_low = str(step.get("note", "")).lower()
                eq_blob = " ".join(
                    str(e or "").strip().lower()
                    for e in (slot_meta[s_num].get("equipment") or ())
                )
                combined_hint = f"{eq_blob} {note_low}".strip()
                is_aq = ("queen" in unit_low or unit_low == "aq")
                is_gw = _is_warden_unit(unit_low)
                is_rc = ("royal champion" in unit_low or "champion" in unit_low or unit_low == "rc")
                is_bk = ("barbarian king" in unit_low or "king" in unit_low or unit_low == "bk")
                is_auto_hero = (not unit_low or unit_low == "auto")

                has_giant_arrow = "giant arrow" in combined_hint
                has_fireball = "fireball" in combined_hint
                has_rocket_spear = "rocket spear" in combined_hint
                has_eq_boots = (
                    "earthquake boots" in combined_hint
                    or "eq boots" in combined_hint
                    or "eqboots" in combined_hint
                )

                if (is_aq or is_auto_hero) and has_giant_arrow:
                    min_t = round(min(90.0, first_deploy_t[s_num] + 0.5), 2)
                elif ensure_complete:
                    if (is_gw or is_auto_hero) and has_fireball:
                        min_t = round(min(90.0, first_deploy_t[s_num] + 2.0), 2)
                    elif (is_rc or is_auto_hero) and has_rocket_spear:
                        min_t = round(min(90.0, first_deploy_t[s_num] + 1.0), 2)
                    elif (is_bk or is_auto_hero) and has_eq_boots:
                        min_t = round(min(90.0, first_deploy_t[s_num] + 2.5), 2)
                    elif is_gw:
                        min_t = round(min(90.0, max(first_deploy_t[s_num] + 7.0, main_troop_t + 8.5)), 2)
                    else:
                        min_t = round(min(90.0, first_deploy_t[s_num] + 6.0), 2)
                else:
                    min_delay = 0.5 if is_aq else 2.0
                    min_t = round(min(90.0, first_deploy_t[s_num] + min_delay), 2)
                if step["t"] < min_t:
                    step["t"] = min_t
        elif act == "siege_pop":
            if s_num in first_deploy_t:
                if ensure_complete and s_num in slot_meta:
                    siege_unit = slot_meta[s_num]["ai_unit"]
                    pol = get_siege_pop_policy(siege_unit)
                    min_delay = pol["min_pop_delay"]
                    if pol["allow_manual_pop"]:
                        try:
                            from tactical_planner import compute_siege_entry
                            se = compute_siege_entry(base_map, attack_side=preferred_side)
                            dist_px = float(se.get("dist_px", 0.0) or 0.0)
                            if dist_px > 0.0:
                                est_travel = min(10.5, max(min_delay, dist_px / 54.0))
                                min_delay = est_travel
                        except Exception:
                            pass
                    min_t = round(min(90.0, first_deploy_t[s_num] + min_delay), 2)
                else:
                    min_t = round(min(90.0, first_deploy_t[s_num] + 3.0), 2)
                if step["t"] < min_t:
                    step["t"] = min_t

    timeline.sort(key=lambda item: item["t"])

    if not timeline:
        raise ValueError("Validated AI timeline is empty")

    # Derive deduplicated selected_points from raw selected_points + timeline points
    selected_points = []
    raw_sel = data.get("selected_points")
    if isinstance(raw_sel, (list, tuple)):
        for p in raw_sel:
            pid = str(p).strip().upper()
            if pid in valid_points and pid not in selected_points:
                selected_points.append(pid)
    for step in timeline:
        for pid in step["points"]:
            if pid not in selected_points:
                selected_points.append(pid)

    attack_side = str(data.get("attack_side", "")).strip().upper()
    if attack_side not in SIDE_POINTS:
        attack_side = ""
        for pid in selected_points:
            if pid in _POINT_TO_SIDE:
                attack_side = _POINT_TO_SIDE[pid]
                break
        if not attack_side:
            attack_side = "NW"

    analysis = str(data.get("analysis", "")).strip()[:400]
    if not analysis:
        analysis = f"AI Battle Timeline ({attack_side}, {len(timeline)} steps)."

    threats = data.get("threats") if isinstance(data.get("threats"), dict) else {}

    raw_arch = str(data.get("archetype", "") or "").strip()[:64]
    detected_arch, _ = detect_army_archetype(effective_slots, slot_limit=limit)
    if not raw_arch or raw_arch.lower() in ("auto", "none", "unknown"):
        archetype = detected_arch
    elif raw_arch.lower() == "adaptive pro army" and detected_arch != "Adaptive Pro Army":
        archetype = detected_arch
    else:
        archetype = raw_arch

    result = {
        "archetype": archetype,
        "scanned_army": scanned_army,
        "threats": threats,
        "analysis": analysis,
        "attack_side": attack_side,
        "selected_points": selected_points,
        "timeline": timeline,
    }
    if ensure_complete:
        result = ensure_army_completeness(result, base_map, effective_slots, slot_limit=slot_limit)
        result = audit_timeline_zero_mistakes(result, base_map, effective_slots, slot_limit=slot_limit)
    return result


def audit_timeline_zero_mistakes(plan: dict, base_map: dict, slots, slot_limit=None) -> dict:
    """Final deterministic zero-mistake pre-flight audit on a normalized Battle Timeline.

    Enforces strict battle safety invariants before any ADB click happens:
      1. Zero duplicate `ability` or `siege_pop` events on the same slot (keeps earliest valid).
      2. Clean `points = []` for non-deploy actions (`ability`, `siege_pop`).
      3. Strict per-slot deploy qty cap (never exceeds configured stock).
      4. Zero non-spell deploy points inside inner `Z*` or `D*` (Red-Area safe).
      5. Valid `[0.0, 90.0]` timestamps sorted strictly in chronological order.
      6. Attaches deterministic `base_structure` and `tactical_call` from `tactical_planner`.
    """
    if not isinstance(plan, dict):
        return plan
    timeline = list(plan.get("timeline") or [])
    if not timeline:
        return plan

    slots_list = list(slots or [])
    limit = len(slots_list) if slot_limit is None else min(len(slots_list), max(0, int(slot_limit)))
    slot_cfg_by_num = {}
    for idx, sc in enumerate(slots_list[:limit], start=1):
        if isinstance(sc, dict):
            stype = str(sc.get("type", "")).strip()
            if stype and stype.lower() != "empty":
                try:
                    q_cap = max(1, int(sc.get("qty", 1)))
                except (ValueError, TypeError):
                    q_cap = 1
                slot_cfg_by_num[idx] = {
                    "type": stype,
                    "qty": q_cap,
                    "ai_unit": str(sc.get("ai_unit", "Auto") or "Auto").strip(),
                }

    attack_side = str(plan.get("attack_side", "NW") or "NW").strip().upper()
    if attack_side not in SIDE_POINTS:
        attack_side = "NW"
    _flank, core_pts = _pick_side_outer_points(attack_side, base_map if isinstance(base_map, dict) else {})

    cleaned = []
    seen_ability_slots = set()
    seen_siege_pop_slots = set()
    used_qty = {}

    for raw_st in sorted(timeline, key=lambda x: float(x.get("t", 0.0))):
        if not isinstance(raw_st, dict):
            continue
        st = dict(raw_st)
        act = str(st.get("action", "deploy")).strip().lower()
        try:
            s_num = int(st.get("slot", 0))
        except (ValueError, TypeError):
            continue
        try:
            t_val = round(max(0.0, min(90.0, float(st.get("t", 0.0)))), 2)
        except (ValueError, TypeError):
            t_val = 0.0
        st["t"] = t_val

        if act == "ability":
            if s_num in seen_ability_slots:
                continue
            seen_ability_slots.add(s_num)
            st["points"] = []
            st["qty"] = 1
            cleaned.append(st)
            continue

        if act == "siege_pop":
            if s_num in seen_siege_pop_slots:
                continue
            seen_siege_pop_slots.add(s_num)
            st["points"] = []
            st["qty"] = 1
            cleaned.append(st)
            continue

        if act != "deploy":
            continue

        meta = slot_cfg_by_num.get(s_num)
        if not meta:
            continue
        rem = meta["qty"] - used_qty.get(s_num, 0)
        if rem <= 0:
            continue
        try:
            req_q = max(1, int(st.get("qty", 1)))
        except (ValueError, TypeError):
            req_q = 1
        final_q = min(req_q, rem)
        st["qty"] = final_q
        used_qty[s_num] = used_qty.get(s_num, 0) + final_q

        is_spell = meta["type"].lower() in ("spell", "spells")
        pts = [str(p).strip().upper() for p in (st.get("points") or []) if str(p).strip()]
        if not is_spell:
            safe_pts = []
            for p in pts:
                if p in _OUTER_POINT_SET and p not in safe_pts:
                    safe_pts.append(p)
            if not safe_pts:
                safe_pts = [core_pts[0]]
            st["points"] = safe_pts
        else:
            if not pts:
                continue
            if _is_totem_or_tb_spell(meta.get("ai_unit", "")):
                bm_pts = set((base_map.get("points") or {}).keys()) if isinstance(base_map, dict) else set()
                d_cands = sorted(
                    (p for p in bm_pts if isinstance(p, str) and p.startswith("D") and p[1:].isdigit()),
                    key=lambda m: int(m[1:]),
                )
                fallback_inner = d_cands[0] if d_cands else "Z5"
                safe_tb_pts = []
                for p in pts:
                    cand = fallback_inner if p in _OUTER_POINT_SET else p
                    if cand not in safe_tb_pts:
                        safe_tb_pts.append(cand)
                st["points"] = safe_tb_pts or [fallback_inner]
            else:
                st["points"] = pts

        cleaned.append(st)

    cleaned.sort(key=lambda item: item["t"])
    audited = dict(plan)
    audited["timeline"] = cleaned

    # Attach deterministic structural base reading & named Tactical Call
    try:
        from tactical_planner import analyze_base_structure, _infer_is_air_army
        is_air = _infer_is_air_army(slots_list, slot_limit=limit)
        st_info = analyze_base_structure(base_map, is_air_army=is_air)
        audited["base_structure"] = st_info
        audited["tactical_call"] = st_info.get("tactical_call", "")
    except Exception:
        audited.setdefault("base_structure", {})
        audited.setdefault("tactical_call", "")

    return audited


def _sanitize_error(err_msg: str, secret: str) -> str:
    """Prevent accidental API key leakage in error messages or logs."""
    msg = str(err_msg or "").strip()
    if secret:
        msg = msg.replace(secret, "***")
    return msg


def plan_attack(
    screen_bgr,
    slots,
    settings=None,
    slot_limit=None,
    api_key=None,
    timeout: float = 12.0,
    slot_coords=None,
) -> dict:
    """Analyze enemy base and generate an executable Battle Timeline.

    Uses the configured Vision LLM provider when credentials/endpoint are available
    (sending BOTH Image 1 Set-of-Mark base AND Image 2 high-res annotated Army Bar
    in a single Vision LLM call); automatically falls back to `local_funnel` or
    `manual_fallback` on missing key, HTTP 429/network error, timeout, or invalid JSON.
    """
    t0 = time.perf_counter()
    base_map = analyze_base(screen_bgr, use_yolo=True)
    geometry_summary = _build_geometry_summary(base_map, slots=slots, slot_limit=slot_limit)

    cfg = settings if isinstance(settings, dict) else {}
    provider = str(cfg.get("ai_provider", "gemini")).strip().lower()
    if provider not in AI_PROVIDERS:
        provider = "gemini"

    model = str(cfg.get("ai_model", "")).strip() or DEFAULT_AI_MODELS.get(
        provider, "gemini-3.5-flash-lite"
    )
    endpoint = str(cfg.get("ai_endpoint", "")).strip()
    fallback = str(cfg.get("ai_fallback", "local_funnel")).strip().lower()
    if fallback not in AI_FALLBACK_MODES:
        fallback = "local_funnel"

    resolved_key = str(api_key).strip() if api_key is not None else get_api_key(provider)

    def _fallback_result(err_msg: str) -> dict:
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        safe_err = _sanitize_error(err_msg, resolved_key)
        if fallback == "manual":
            return {
                "source": "manual_fallback",
                "archetype": "",
                "scanned_army": [],
                "geometry_summary": geometry_summary,
                "analysis": "",
                "attack_side": "",
                "selected_points": [],
                "timeline": [],
                "base_map": base_map,
                "latency_ms": latency_ms,
                "error": safe_err,
            }
        local_plan = build_local_funnel_plan(
            base_map,
            slots,
            img_bgr=screen_bgr,
            slot_limit=slot_limit,
            include_abilities=True,
        )
        local_plan.setdefault("archetype", "")
        local_plan.setdefault("scanned_army", [])
        try:
            from tactical_planner import analyze_base_structure, _infer_is_air_army
            st_fb = analyze_base_structure(
                base_map, is_air_army=_infer_is_air_army(slots, slot_limit=slot_limit)
            )
            local_plan["base_structure"] = st_fb
            local_plan["tactical_call"] = st_fb.get("tactical_call", "")
        except Exception:
            local_plan.setdefault("base_structure", {})
            local_plan.setdefault("tactical_call", "")
        local_plan["geometry_summary"] = geometry_summary
        local_plan["latency_ms"] = latency_ms
        local_plan["error"] = safe_err
        return local_plan

    if provider == "custom":
        if not endpoint:
            return _fallback_result("Custom AI endpoint is empty")
    else:
        if not resolved_key:
            return _fallback_result(f"No API key configured for provider '{provider}'")

    try:
        image_b64 = _encode_annotated_jpeg(screen_bgr, base_map, max_width=800, quality=78)
        slots_list = list(slots or [])
        limit = len(slots_list) if slot_limit is None else min(len(slots_list), max(0, int(slot_limit)))

        bar_b64 = ""
        try:
            from army_scanner import crop_annotated_army_bar

            bar_res = crop_annotated_army_bar(
                screen_bgr,
                slot_coords=slot_coords,
                max_slots=limit or 12,
            )
            if isinstance(bar_res, dict):
                bar_b64 = str(bar_res.get("bar_b64", "") or "").strip()
        except ImportError:
            bar_b64 = ""
        except Exception:
            bar_b64 = ""

        extra_images = [bar_b64] if bar_b64 else None
        prompt = _build_tactical_prompt(
            slots,
            slot_limit=slot_limit,
            base_map=base_map,
            has_army_bar_image=bool(bar_b64),
        )

        if provider == "gemini":
            try:
                raw_text = _call_gemini(
                    image_b64,
                    prompt,
                    resolved_key,
                    model,
                    timeout=timeout,
                    extra_images_b64=extra_images,
                )
            except urllib.error.HTTPError as exc_503:
                if exc_503.code == 503 and model != "gemini-2.5-flash":
                    raw_text = _call_gemini(
                        image_b64,
                        prompt,
                        resolved_key,
                        "gemini-2.5-flash",
                        timeout=timeout,
                        extra_images_b64=extra_images,
                    )
                else:
                    raise
        elif provider == "openrouter":
            raw_text = _call_openai_compat(
                image_b64,
                prompt,
                resolved_key,
                model,
                endpoint or OPENROUTER_ENDPOINT,
                timeout=timeout,
                extra_images_b64=extra_images,
            )
        else:
            raw_text = _call_openai_compat(
                image_b64,
                prompt,
                resolved_key,
                model,
                endpoint,
                timeout=timeout,
                extra_images_b64=extra_images,
            )

        normalized = validate_and_normalize_plan(
            raw_text, base_map, slots, slot_limit=slot_limit, ensure_complete=True
        )
        effective_slots = _build_hydrated_slots_copy(
            slots_list, normalized.get("scanned_army") or [], slot_limit=limit
        )
        llm_geometry_summary = (
            _build_geometry_summary(base_map, slots=effective_slots, slot_limit=slot_limit)
            or geometry_summary
        )
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return {
            "source": "llm",
            "archetype": normalized.get("archetype", ""),
            "tactical_call": normalized.get("tactical_call", ""),
            "base_structure": normalized.get("base_structure", {}),
            "scanned_army": normalized.get("scanned_army", []),
            "geometry_summary": llm_geometry_summary,
            "threats": normalized.get("threats", {}),
            "analysis": normalized["analysis"],
            "attack_side": normalized["attack_side"],
            "selected_points": normalized["selected_points"],
            "timeline": normalized["timeline"],
            "base_map": base_map,
            "latency_ms": latency_ms,
            "error": "",
        }
    except urllib.error.HTTPError as exc:
        detail = ""
        try:
            detail = exc.read().decode("utf-8", errors="ignore")[:180].strip()
        except Exception:
            pass
        err_msg = f"HTTP {exc.code} ({provider}): {detail or exc.reason}"
        return _fallback_result(err_msg)
    except (urllib.error.URLError, TimeoutError, socket.timeout) as exc:
        return _fallback_result(f"Network/timeout error ({provider}): {exc}")
    except Exception as exc:
        return _fallback_result(f"AI plan error ({provider}): {exc}")
