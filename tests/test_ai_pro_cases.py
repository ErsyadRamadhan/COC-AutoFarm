"""16-Case Human-Like Pro Tactical Benchmark Suite for COC Auto Farm v3.

Proves end-to-end Clash of Clans tactical intelligence across:
  - Army archetype detection & choreography (Hydra, GoWiPe, Blimp Clone, Sneaky, Hybrid)
  - Spell mechanics (stackable Zap, stagger_single Freeze/Invis/Overgrowth/Poison/Jump,
    spread_wave Haste/Rage/Heal, no-spell-before-troops, pinned YOLO D1..Dn targeting)
  - Hero Equipment-aware ability timing (AQ Giant Arrow, GW Fireball vs Eternal Tome,
    RC Rocket Spear, BK Earthquake Boots vs standard Heroes)
  - Complete item encyclopedia coverage (TH16-17 defenses, 16 spells + cues, 20+ equipments,
    7 sieges, 32+ troops incl. Super Troops, pro aliases)
  - Red-Area legality & bottom Hero Equipment strip safety (cy <= 536)
  - Closed-loop real-time Hero HP rescue (no premature triggers, no double-triggers)
  - Zero-obstruction footer Army Bar annotation & x0 depletion
  - Sub-15ms Pro Geometry Advisor & GUI summary / em-dash hygiene
"""
import configparser
import json
import os
import sys
import time
import unittest
from unittest.mock import MagicMock, patch

import cv2
import numpy as np

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

UPLOAD_DIR = (
    "C:/Users/noe/.gemini/antigravity/brain/"
    "93c6ba0c-a320-44a7-8ec8-183b75dcc055/.user_uploaded"
)
TEMP_SCREEN_PATH = os.path.join(ROOT_DIR, "temp_screen.png")
REAL_BATTLE_PATH = os.path.join(UPLOAD_DIR, "media_1797158648967_34ac0650.jpg")


def _load_bgr(path: str) -> np.ndarray:
    img = cv2.imread(path)
    assert img is not None, f"Failed to load image: {path}"
    return img


def _make_synthetic_base_map(yolo_detections=None) -> dict:
    """Create a deterministic canonical 1280x720 BaseMap with all P1..P16, Z1..Z9, and optional YOLO D1..Dn."""
    points = {
        # NW
        "P1": (210, 310),
        "P2": (300, 225),
        "P3": (410, 150),
        "P4": (525, 85),
        # NE
        "P5": (755, 85),
        "P6": (870, 150),
        "P7": (980, 225),
        "P8": (1070, 310),
        # SE
        "P9": (1060, 390),
        "P10": (965, 455),
        "P11": (855, 505),
        "P12": (740, 530),
        # SW
        "P13": (540, 530),
        "P14": (425, 505),
        "P15": (315, 455),
        "P16": (220, 390),
        # Inner 3x3 spell zones
        "Z1": (640, 165),
        "Z2": (820, 240),
        "Z3": (890, 345),
        "Z4": (460, 240),
        "Z5": (640, 330),
        "Z6": (795, 435),
        "Z7": (390, 345),
        "Z8": (485, 435),
        "Z9": (640, 475),
    }
    point_safety = {f"P{i}": "safe" for i in range(1, 17)}
    dets = list(yolo_detections or [])
    for det in dets:
        mk = det.get("marker")
        cc = det.get("canon_center")
        if mk and cc:
            points[mk] = tuple(cc)
    return {
        "img_size": (1280, 720),
        "points": points,
        "native_points": dict(points),
        "red_area_stats": {
            "safe_outer_count": 16,
            "adjusted_points": [],
            "point_safety": point_safety,
            "side_density": {"NW": 0.45, "NE": 0.62, "SE": 0.40, "SW": 0.38},
            "red_coverage_pct": 42.0,
        },
        "yolo_detections": dets,
        "yolo_source": "synthetic" if dets else "none",
    }


def _total_deployed_by_slot(timeline: list) -> dict:
    totals = {}
    for st in timeline:
        if st.get("action", "deploy") == "deploy":
            s = int(st["slot"])
            totals[s] = totals.get(s, 0) + int(st.get("qty", 1))
    return totals


class TestAIProTacticalCases(unittest.TestCase):
    """16 concrete pro-player Clash of Clans tactical benchmark cases."""

    @classmethod
    def setUpClass(cls):
        os.chdir(ROOT_DIR)
        from base_analyzer import analyze_base

        cls.temp_img = _load_bgr(TEMP_SCREEN_PATH)
        cls.real_battle_img = _load_bgr(REAL_BATTLE_PATH)

        cfg = configparser.ConfigParser()
        cfg.read(os.path.join(ROOT_DIR, "config.ini"), encoding="utf-8")
        cls.cal_slot_coords = json.loads(cfg["Coordinates"].get("slot_coords", "[]"))

        # Run YOLO once on temp_screen.png and share across geometry/Giant Arrow tests
        cls.temp_bm_yolo = analyze_base(
            cls.temp_img, use_yolo=True, yolo_non_blocking=False
        )

    def setUp(self):
        os.chdir(ROOT_DIR)

    # ------------------------------------------------------------------
    # Case 1: Hydra Air Push (Sweeper, Zap, Haste, GW Eternal Tome)
    # ------------------------------------------------------------------
    def test_case_01_hydra_air_push_sweeper_zap_haste_warden_tome(self):
        from ai_strategist import validate_and_normalize_plan
        from base_analyzer import SIDE_POINTS
        from coc_knowledge import detect_army_archetype

        bm = _make_synthetic_base_map()
        slots = [
            {"type": "Troops", "qty": "12", "ai_unit": "Dragon"},
            {"type": "Troops", "qty": "8", "ai_unit": "Balloon"},
            {"type": "Siege", "qty": "1", "ai_unit": "Battle Blimp"},
            {"type": "Hero", "qty": "1", "ai_unit": "Grand Warden"},
            {"type": "Spells", "qty": "4", "ai_unit": "Lightning"},
            {"type": "Spells", "qty": "6", "ai_unit": "Haste"},
        ]
        arch_name, _ = detect_army_archetype(slots)
        self.assertEqual(arch_name, "Hydra Air Push")

        raw = {
            "attack_side": "NE",
            "analysis": "Zap AD+Sweeper at t=0, funnel NE corners, core line push, Haste waves, GW Tome.",
            "timeline": [
                {"t": 0.0, "slot": 5, "action": "deploy", "points": ["Z2"], "qty": 4, "note": "Zap AD+Sweeper"},
                {"t": 0.0, "slot": 1, "action": "deploy", "style": "corners", "points": ["P5", "P8"], "qty": 4, "note": "Funnel NE corners"},
                {"t": 2.5, "slot": 1, "action": "deploy", "style": "line", "points": ["P6", "P7"], "qty": 8, "note": "Core Dragon line"},
                {"t": 3.0, "slot": 2, "action": "deploy", "style": "line", "points": ["P6", "P7"], "qty": 8, "note": "Balloon wave"},
                {"t": 3.8, "slot": 3, "action": "deploy", "points": ["P6"], "qty": 1, "note": "Blimp behind line"},
                {"t": 4.2, "slot": 4, "action": "deploy", "points": ["P7"], "qty": 1, "note": "Grand Warden"},
                # Intentionally early + single-zone stacked Haste to prove validator spreads & shifts after troops
                {"t": 1.0, "slot": 6, "action": "deploy", "points": ["Z2"], "qty": 6, "note": "Haste push"},
            ],
        }

        plan = validate_and_normalize_plan(raw, bm, slots, ensure_complete=True)
        self.assertEqual(plan["archetype"], "Hydra Air Push")
        self.assertEqual(plan["attack_side"], "NE")

        tl = plan["timeline"]
        ne_pts = set(SIDE_POINTS["NE"])

        # Lightning stays stacked qty=4 at t=0.0
        zap_steps = [s for s in tl if s["slot"] == 5 and s["action"] == "deploy"]
        self.assertEqual(len(zap_steps), 1)
        self.assertEqual(zap_steps[0]["t"], 0.0)
        self.assertEqual(zap_steps[0]["qty"], 4)

        # Funnel corners + core line all locked on NE
        dragon_steps = [s for s in tl if s["slot"] == 1 and s["action"] == "deploy"]
        self.assertEqual(len(dragon_steps), 2)
        self.assertEqual(dragon_steps[0]["style"], "corners")
        self.assertEqual(dragon_steps[1]["style"], "line")
        for st in [s for s in tl if s["slot"] in (1, 2) and s["action"] == "deploy"]:
            self.assertTrue(set(st["points"]).issubset(ne_pts), f"Troops leaked off NE: {st}")

        main_troop_t = dragon_steps[1]["t"]
        self.assertEqual(main_troop_t, 2.5)

        # Haste spreads after troops (>= main_troop_t + 2.5) across multiple zones
        haste_steps = [s for s in tl if s["slot"] == 6 and s["action"] == "deploy"]
        self.assertGreaterEqual(len(haste_steps), 2, f"Haste did not spread into waves: {haste_steps}")
        self.assertEqual(sum(s["qty"] for s in haste_steps), 6)
        haste_zones = {p for s in haste_steps for p in s["points"]}
        self.assertGreaterEqual(len(haste_zones), 2, f"Haste did not target distinct zones: {haste_steps}")
        for hs in haste_steps:
            self.assertGreaterEqual(hs["t"], main_troop_t + 2.5)

        # Grand Warden Eternal Tome auto-scheduled in core window
        gw_dep = next(s for s in tl if s["slot"] == 4 and s["action"] == "deploy")
        gw_ab = [s for s in tl if s["slot"] == 4 and s["action"] == "ability"]
        self.assertEqual(len(gw_ab), 1, f"Expected GW Eternal Tome ability, got {gw_ab}")
        self.assertGreaterEqual(gw_ab[0]["t"], max(gw_dep["t"] + 4.5, main_troop_t + 5.5))

    # ------------------------------------------------------------------
    # Case 2: Monolith + Single Inferno Freeze Stagger on YOLO D1/D2
    # ------------------------------------------------------------------
    def test_case_02_monolith_single_inferno_freeze_stagger_on_yolo_d_targets(self):
        from ai_strategist import ensure_army_completeness, validate_and_normalize_plan

        yolo_dets = [
            {"marker": "D1", "class": "monolith", "zone": "Z5", "canon_center": (650, 325), "priority": 95, "conf": 0.91},
            {"marker": "D2", "class": "inferno", "zone": "Z6", "canon_center": (790, 420), "priority": 82, "conf": 0.88},
            {"marker": "D3", "class": "air_defense", "zone": "Z2", "canon_center": (815, 245), "priority": 80, "conf": 0.86},
        ]
        bm = _make_synthetic_base_map(yolo_detections=yolo_dets)
        slots = [
            {"type": "Troops", "qty": "10", "ai_unit": "Dragon"},
            {"type": "Spells", "qty": "3", "ai_unit": "Freeze"},
            {"type": "Spells", "qty": "4", "ai_unit": "Lightning"},
        ]

        # A. Validator auto-staggers Freeze qty=3 on D1/D2 into qty=1 spaced 4.5s apart
        raw = {
            "attack_side": "NE",
            "timeline": [
                {"t": 0.0, "slot": 3, "action": "deploy", "points": ["D3"], "qty": 4, "note": "Zap AD"},
                {"t": 0.0, "slot": 1, "action": "deploy", "style": "corners", "points": ["P5", "P8"], "qty": 2},
                {"t": 2.5, "slot": 1, "action": "deploy", "style": "line", "points": ["P6", "P7"], "qty": 8},
                {"t": 6.5, "slot": 2, "action": "deploy", "points": ["D1", "D2"], "qty": 3, "note": "Freeze Monolith & Inferno"},
            ],
        }
        plan = validate_and_normalize_plan(raw, bm, slots, ensure_complete=True)
        freeze_steps = [s for s in plan["timeline"] if s["slot"] == 2 and s["action"] == "deploy"]
        self.assertEqual(len(freeze_steps), 3, f"Expected 3 staggered Freeze waves, got {freeze_steps}")
        for st in freeze_steps:
            self.assertEqual(st["qty"], 1)
            self.assertIn(st["points"][0], ("D1", "D2"))
        for a, b in zip(freeze_steps, freeze_steps[1:]):
            self.assertAlmostEqual(b["t"] - a["t"], 4.5, delta=0.05)

        # B. ensure_army_completeness() prefers pinned YOLO D1..Dn markers for omitted Freeze & Lightning
        partial_plan = {
            "attack_side": "NE",
            "selected_points": ["P5", "P6", "P7", "P8"],
            "timeline": [
                {"t": 0.0, "slot": 1, "action": "deploy", "style": "corners", "points": ["P5", "P8"], "qty": 2, "note": "Funnel"},
                {"t": 2.5, "slot": 1, "action": "deploy", "style": "line", "points": ["P6", "P7"], "qty": 8, "note": "Core"},
            ],
        }
        completed = ensure_army_completeness(partial_plan, bm, slots)
        comp_freeze = [s for s in completed["timeline"] if s["slot"] == 2 and s["action"] == "deploy"]
        comp_zap = [s for s in completed["timeline"] if s["slot"] == 3 and s["action"] == "deploy"]

        self.assertEqual(len(comp_freeze), 3)
        self.assertEqual(comp_freeze[0]["points"][0], "D1", f"Freeze should prioritize Monolith D1, got {comp_freeze}")
        self.assertEqual(comp_freeze[1]["points"][0], "D2", f"Freeze wave 2 should target Inferno D2, got {comp_freeze}")
        for a, b in zip(comp_freeze, comp_freeze[1:]):
            self.assertAlmostEqual(b["t"] - a["t"], 4.5, delta=0.05)

        self.assertEqual(len(comp_zap), 1)
        self.assertEqual(comp_zap[0]["qty"], 4)
        self.assertTrue(
            comp_zap[0]["points"][0].startswith("D"),
            f"Zap completeness must prefer pinned YOLO D-marker, got {comp_zap}",
        )
        self.assertEqual(comp_zap[0]["points"][0], "D3")

    # ------------------------------------------------------------------
    # Case 3: GoWiPe Ground Smash Archetype & 100% Completeness
    # ------------------------------------------------------------------
    def test_case_03_gowipe_ground_smash_archetype_and_completeness(self):
        from ai_strategist import validate_and_normalize_plan
        from coc_knowledge import classify_spell_behavior, detect_army_archetype

        bm = _make_synthetic_base_map()
        slots = [
            {"type": "Troops", "qty": "2", "ai_unit": "Golem"},
            {"type": "Troops", "qty": "10", "ai_unit": "Wizard"},
            {"type": "Troops", "qty": "4", "ai_unit": "Wall Breaker"},
            {"type": "Troops", "qty": "3", "ai_unit": "P.E.K.K.A"},
            {"type": "Hero", "qty": "1", "ai_unit": "Barbarian King"},
            {"type": "Hero", "qty": "1", "ai_unit": "Archer Queen"},
            {"type": "Spells", "qty": "2", "ai_unit": "Jump"},
            {"type": "Spells", "qty": "3", "ai_unit": "Rage"},
            {"type": "Spells", "qty": "2", "ai_unit": "Heal"},
        ]

        self.assertEqual(detect_army_archetype(slots)[0], "GoWiPe Ground Smash")
        self.assertEqual(classify_spell_behavior("Jump"), "stagger_single")
        self.assertEqual(classify_spell_behavior("Rage"), "spread_wave")
        self.assertEqual(classify_spell_behavior("Heal"), "spread_wave")

        # Partial LLM response with early stacked Jump + early stacked Rage + omitted PEKKA/WB/Heroes/Heal
        raw = {
            "attack_side": "NW",
            "timeline": [
                {"t": 0.0, "slot": 7, "action": "deploy", "points": ["Z4"], "qty": 2, "note": "Early Jump"},
                {"t": 0.5, "slot": 8, "action": "deploy", "points": ["Z5"], "qty": 3, "note": "Early Rage spam"},
                {"t": 0.0, "slot": 1, "action": "deploy", "style": "corners", "points": ["P1", "P4"], "qty": 2, "note": "Golem tanks"},
                {"t": 2.5, "slot": 2, "action": "deploy", "style": "line", "points": ["P2", "P3"], "qty": 10, "note": "Wizards"},
            ],
        }
        plan = validate_and_normalize_plan(raw, bm, slots, ensure_complete=True)
        self.assertEqual(plan["archetype"], "GoWiPe Ground Smash")

        tl = plan["timeline"]
        totals = _total_deployed_by_slot(tl)
        for idx, sc in enumerate(slots, start=1):
            self.assertEqual(totals.get(idx, 0), int(sc["qty"]), f"Slot {idx} ({sc['ai_unit']}) incomplete: {totals}")

        # 0 spells before troops
        troop_times = [s["t"] for s in tl if s["action"] == "deploy" and s["slot"] in (1, 2, 3, 4)]
        spell_steps = [s for s in tl if s["action"] == "deploy" and s["slot"] in (7, 8, 9)]
        self.assertTrue(troop_times and spell_steps)
        self.assertGreaterEqual(min(s["t"] for s in spell_steps), 5.0)
        self.assertEqual(sum(1 for s in spell_steps if s["t"] < min(troop_times) + 2.5), 0)

        # Jump staggered qty=1 spaced 4.5s
        jump_steps = [s for s in spell_steps if s["slot"] == 7]
        self.assertEqual(len(jump_steps), 2)
        self.assertTrue(all(s["qty"] == 1 for s in jump_steps))
        self.assertAlmostEqual(jump_steps[1]["t"] - jump_steps[0]["t"], 4.5, delta=0.05)

        # Rage spread into waves across distinct zones
        rage_steps = [s for s in spell_steps if s["slot"] == 8]
        self.assertGreaterEqual(len(rage_steps), 2)
        self.assertGreaterEqual(len({p for s in rage_steps for p in s["points"]}), 2)

    # ------------------------------------------------------------------
    # Case 4: Blimp Clone + Invisibility Bomb Sequencing
    # ------------------------------------------------------------------
    def test_case_04_blimp_clone_invisibility_bomb_sequencing(self):
        from ai_strategist import validate_and_normalize_plan
        from coc_knowledge import detect_army_archetype

        bm = _make_synthetic_base_map()
        slots = [
            {"type": "Troops", "qty": "12", "ai_unit": "Dragon"},
            {"type": "Siege", "qty": "1", "ai_unit": "Battle Blimp"},
            {"type": "Hero", "qty": "1", "ai_unit": "Grand Warden"},
            {"type": "Spells", "qty": "2", "ai_unit": "Clone"},
            {"type": "Spells", "qty": "4", "ai_unit": "Invisibility"},
        ]
        self.assertEqual(detect_army_archetype(slots)[0], "Blimp Clone Bomb")

        raw = {
            "attack_side": "NE",
            "timeline": [
                {"t": 0.0, "slot": 1, "action": "deploy", "style": "corners", "points": ["P5", "P8"], "qty": 4},
                {"t": 2.5, "slot": 1, "action": "deploy", "style": "line", "points": ["P6", "P7"], "qty": 8},
                {"t": 3.5, "slot": 2, "action": "deploy", "points": ["P6"], "qty": 1, "note": "Battle Blimp"},
                # Intentionally too-early siege_pop -> must clamp >= 3.5 + 3.0 = 6.5
                {"t": 4.8, "slot": 2, "action": "siege_pop", "points": [], "qty": 1, "note": "Pop over TH"},
                {"t": 4.0, "slot": 3, "action": "deploy", "points": ["P7"], "qty": 1},
                {"t": 6.5, "slot": 4, "action": "deploy", "points": ["Z5"], "qty": 2, "note": "Clone Blimp drop"},
                # Stacked Invis qty=4 -> must stagger every 4.5s with qty=1 each
                {"t": 6.5, "slot": 5, "action": "deploy", "points": ["Z5"], "qty": 4, "note": "Invis chain"},
            ],
        }
        plan = validate_and_normalize_plan(raw, bm, slots, ensure_complete=True)
        self.assertEqual(plan["archetype"], "Blimp Clone Bomb")

        tl = plan["timeline"]
        blimp_dep = next(s for s in tl if s["slot"] == 2 and s["action"] == "deploy")
        blimp_pop = next(s for s in tl if s["slot"] == 2 and s["action"] == "siege_pop")
        self.assertGreaterEqual(blimp_pop["t"], blimp_dep["t"] + 3.0)

        invis_steps = [s for s in tl if s["slot"] == 5 and s["action"] == "deploy"]
        self.assertEqual(len(invis_steps), 4, f"Expected 4 staggered Invisibility waves, got {invis_steps}")
        for st in invis_steps:
            self.assertEqual(st["qty"], 1)
        for a, b in zip(invis_steps, invis_steps[1:]):
            self.assertAlmostEqual(b["t"] - a["t"], 4.5, delta=0.05)

    # ------------------------------------------------------------------
    # Case 5: Archer Queen Giant Arrow Early Snipe + Geometry Ray
    # ------------------------------------------------------------------
    def test_case_05_archer_queen_giant_arrow_early_snipe_and_geometry_ray(self):
        from ai_strategist import validate_and_normalize_plan
        from base_analyzer import OUTER_POINT_IDS
        from tactical_planner import find_giant_arrow_line

        bm = _make_synthetic_base_map()
        slots = [
            {"type": "Troops", "qty": "10", "ai_unit": "Dragon"},
            {"type": "Hero", "qty": "1", "ai_unit": "Auto"},
        ]
        raw = {
            "attack_side": "NE",
            "scanned_army": [
                {"slot": 1, "unit": "Dragon", "role": "air_core", "qty": 10},
                {
                    "slot": 2,
                    "unit": "Archer Queen",
                    "role": "hero_flank",
                    "qty": 1,
                    "equipment": ["Giant Arrow", "Healer Puppet"],
                },
            ],
            "timeline": [
                {"t": 0.0, "slot": 1, "action": "deploy", "style": "corners", "points": ["P5", "P8"], "qty": 2},
                {"t": 2.5, "slot": 1, "action": "deploy", "style": "line", "points": ["P6", "P7"], "qty": 8},
                {"t": 1.0, "slot": 2, "action": "deploy", "points": ["P2"], "qty": 1, "note": "AQ corner"},
                {"t": 1.5, "slot": 2, "action": "ability", "points": [], "qty": 1, "note": "Early snipe"},
            ],
        }
        plan = validate_and_normalize_plan(raw, bm, slots, ensure_complete=True)
        aq_dep = next(s for s in plan["timeline"] if s["slot"] == 2 and s["action"] == "deploy")
        aq_ab = next(s for s in plan["timeline"] if s["slot"] == 2 and s["action"] == "ability")
        self.assertAlmostEqual(aq_ab["t"], aq_dep["t"] + 0.5, delta=0.01)

        # Also verify real temp_screen.png YOLO + find_giant_arrow_line() finds a multi-hit sniper ray
        ga = find_giant_arrow_line(self.temp_bm_yolo)
        self.assertIsNotNone(ga, "Expected Giant Arrow multi-hit ray on temp_screen.png with YOLO")
        self.assertIn(ga["spawn_point"], OUTER_POINT_IDS)
        self.assertGreaterEqual(ga["hit_count"], 2)
        self.assertEqual(len(ga["hits"]), ga["hit_count"])

    # ------------------------------------------------------------------
    # Case 6: Grand Warden Fireball vs Eternal Tome Equipment Timing
    # ------------------------------------------------------------------
    def test_case_06_grand_warden_fireball_vs_eternal_tome_equipment_timing(self):
        from ai_strategist import validate_and_normalize_plan

        bm = _make_synthetic_base_map()
        slots = [
            {"type": "Troops", "qty": "10", "ai_unit": "Dragon"},
            {"type": "Hero", "qty": "1", "ai_unit": "Grand Warden"},
        ]

        # A. GW with Fireball allows early nuke at deploy_t + 2.0s under ensure_complete=True
        raw_fb = {
            "attack_side": "NE",
            "scanned_army": [
                {"slot": 1, "unit": "Dragon", "role": "air_core", "qty": 10},
                {"slot": 2, "unit": "Grand Warden", "role": "hero_support", "qty": 1, "equipment": ["Fireball", "Rage Gem"]},
            ],
            "timeline": [
                {"t": 0.0, "slot": 1, "action": "deploy", "style": "corners", "points": ["P5", "P8"], "qty": 2},
                {"t": 2.5, "slot": 1, "action": "deploy", "style": "line", "points": ["P6", "P7"], "qty": 8},
                {"t": 4.0, "slot": 2, "action": "deploy", "points": ["P6"], "qty": 1},
                {"t": 6.0, "slot": 2, "action": "ability", "points": [], "qty": 1, "note": "Early nuke"},
            ],
        }
        plan_fb = validate_and_normalize_plan(raw_fb, bm, slots, ensure_complete=True)
        fb_dep = next(s for s in plan_fb["timeline"] if s["slot"] == 2 and s["action"] == "deploy")
        fb_ab = next(s for s in plan_fb["timeline"] if s["slot"] == 2 and s["action"] == "ability")
        self.assertAlmostEqual(fb_ab["t"], fb_dep["t"] + 2.0, delta=0.01)

        # B. GW with Eternal Tome clamps early ability to >= max(deploy_t + 4.5, main_troop_t + 5.5)
        raw_tome = {
            "attack_side": "NE",
            "scanned_army": [
                {"slot": 1, "unit": "Dragon", "role": "air_core", "qty": 10},
                {"slot": 2, "unit": "Grand Warden", "role": "hero_support", "qty": 1, "equipment": ["Eternal Tome", "Healing Tome"]},
            ],
            "timeline": [
                {"t": 0.0, "slot": 1, "action": "deploy", "style": "corners", "points": ["P5", "P8"], "qty": 2},
                {"t": 2.5, "slot": 1, "action": "deploy", "style": "line", "points": ["P6", "P7"], "qty": 8},
                {"t": 4.0, "slot": 2, "action": "deploy", "points": ["P6"], "qty": 1},
                {"t": 5.5, "slot": 2, "action": "ability", "points": [], "qty": 1, "note": "Too early tome"},
            ],
        }
        plan_tome = validate_and_normalize_plan(raw_tome, bm, slots, ensure_complete=True)
        tome_dep = next(s for s in plan_tome["timeline"] if s["slot"] == 2 and s["action"] == "deploy")
        tome_ab = next(s for s in plan_tome["timeline"] if s["slot"] == 2 and s["action"] == "ability")
        self.assertGreaterEqual(tome_ab["t"], max(tome_dep["t"] + 4.5, 2.5 + 5.5))

    # ------------------------------------------------------------------
    # Case 7: RC Rocket Spear & BK Earthquake Boots vs Standard Heroes
    # ------------------------------------------------------------------
    def test_case_07_rc_rocket_spear_and_bk_earthquake_boots_equipment_timing(self):
        from ai_strategist import validate_and_normalize_plan

        bm = _make_synthetic_base_map()
        slots = [
            {"type": "Troops", "qty": "10", "ai_unit": "Root Rider"},
            {"type": "Hero", "qty": "1", "ai_unit": "Royal Champion"},
            {"type": "Hero", "qty": "1", "ai_unit": "Barbarian King"},
        ]

        # A. Equipped RC (Rocket Spear) >= deploy_t + 1.0s & BK (Earthquake Boots) >= deploy_t + 2.5s
        raw_eq = {
            "attack_side": "NW",
            "scanned_army": [
                {"slot": 1, "unit": "Root Rider", "role": "ground_core", "qty": 10},
                {"slot": 2, "unit": "Royal Champion", "role": "hero_flank", "qty": 1, "equipment": ["Rocket Spear", "Seeking Shield"]},
                {"slot": 3, "unit": "Barbarian King", "role": "hero_tank", "qty": 1, "equipment": ["Earthquake Boots", "Spiky Ball"]},
            ],
            "timeline": [
                {"t": 0.0, "slot": 1, "action": "deploy", "style": "corners", "points": ["P1", "P4"], "qty": 2},
                {"t": 2.5, "slot": 1, "action": "deploy", "style": "line", "points": ["P2", "P3"], "qty": 8},
                {"t": 4.0, "slot": 2, "action": "deploy", "points": ["P1"], "qty": 1},
                {"t": 5.0, "slot": 2, "action": "ability", "points": [], "qty": 1, "note": "RC early spear"},
                {"t": 3.5, "slot": 3, "action": "deploy", "points": ["P4"], "qty": 1},
                {"t": 6.0, "slot": 3, "action": "ability", "points": [], "qty": 1, "note": "BK breach walls"},
            ],
        }
        plan_eq = validate_and_normalize_plan(raw_eq, bm, slots, ensure_complete=True)
        rc_ab_eq = next(s for s in plan_eq["timeline"] if s["slot"] == 2 and s["action"] == "ability")
        bk_ab_eq = next(s for s in plan_eq["timeline"] if s["slot"] == 3 and s["action"] == "ability")
        self.assertAlmostEqual(rc_ab_eq["t"], 5.0, delta=0.01)
        self.assertAlmostEqual(bk_ab_eq["t"], 6.0, delta=0.01)

        # B. Standard BK & RC without early equipment clamp to >= deploy_t + 6.0s
        raw_std = {
            "attack_side": "NW",
            "scanned_army": [
                {"slot": 1, "unit": "Root Rider", "role": "ground_core", "qty": 10},
                {"slot": 2, "unit": "Royal Champion", "role": "hero_flank", "qty": 1, "equipment": ["Seeking Shield", "Haste Vial"]},
                {"slot": 3, "unit": "Barbarian King", "role": "hero_tank", "qty": 1, "equipment": ["Giant Gauntlet", "Rage Vial"]},
            ],
            "timeline": [
                {"t": 0.0, "slot": 1, "action": "deploy", "style": "corners", "points": ["P1", "P4"], "qty": 2},
                {"t": 2.5, "slot": 1, "action": "deploy", "style": "line", "points": ["P2", "P3"], "qty": 8},
                {"t": 4.0, "slot": 2, "action": "deploy", "points": ["P1"], "qty": 1},
                {"t": 5.0, "slot": 2, "action": "ability", "points": [], "qty": 1, "note": "Too early RC"},
                {"t": 3.5, "slot": 3, "action": "deploy", "points": ["P4"], "qty": 1},
                {"t": 6.0, "slot": 3, "action": "ability", "points": [], "qty": 1, "note": "Too early BK"},
            ],
        }
        plan_std = validate_and_normalize_plan(raw_std, bm, slots, ensure_complete=True)
        rc_ab_std = next(s for s in plan_std["timeline"] if s["slot"] == 2 and s["action"] == "ability")
        bk_ab_std = next(s for s in plan_std["timeline"] if s["slot"] == 3 and s["action"] == "ability")
        self.assertGreaterEqual(rc_ab_std["t"], 4.0 + 6.0)
        self.assertGreaterEqual(bk_ab_std["t"], 3.5 + 6.0)

    # ------------------------------------------------------------------
    # Case 8: Overgrowth Isolation & Spell Tower Counter
    # ------------------------------------------------------------------
    def test_case_08_overgrowth_isolation_and_spell_tower_counter(self):
        from ai_strategist import validate_and_normalize_plan
        from coc_knowledge import get_item_knowledge

        bm = _make_synthetic_base_map()
        slots = [
            {"type": "Troops", "qty": "10", "ai_unit": "Root Rider"},
            {"type": "Spells", "qty": "2", "ai_unit": "Overgrowth"},
        ]
        raw = {
            "attack_side": "NE",
            "timeline": [
                {"t": 0.0, "slot": 1, "action": "deploy", "style": "corners", "points": ["P5", "P8"], "qty": 2},
                {"t": 2.5, "slot": 1, "action": "deploy", "style": "line", "points": ["P6", "P7"], "qty": 8},
                {"t": 1.0, "slot": 2, "action": "deploy", "points": ["Z6"], "qty": 2, "note": "Isolate Spell Tower + Monolith"},
            ],
        }
        plan = validate_and_normalize_plan(raw, bm, slots, ensure_complete=True)
        og_steps = [s for s in plan["timeline"] if s["slot"] == 2 and s["action"] == "deploy"]
        self.assertEqual(len(og_steps), 2)
        self.assertTrue(all(s["qty"] == 1 for s in og_steps))
        self.assertGreaterEqual(og_steps[0]["t"], 2.5 + 2.5)
        self.assertAlmostEqual(og_steps[1]["t"] - og_steps[0]["t"], 4.5, delta=0.05)

        st_info = get_item_knowledge("Spell Tower")
        self.assertIsNotNone(st_info)
        self.assertEqual(st_info["category"], "defense")
        self.assertEqual(st_info["name"], "Spell Tower")
        self.assertIn("Overgrowth", st_info["data"]["counter"])

        og_info = get_item_knowledge("Overgrowth")
        self.assertIsNotNone(og_info)
        self.assertEqual(og_info["category"], "spell")
        self.assertEqual(og_info["name"], "Overgrowth")
        self.assertEqual(og_info["data"]["behavior"], "stagger_single")
        self.assertIn("Spell Tower", og_info["data"]["timing"] + " " + og_info["data"]["target"])

    # ------------------------------------------------------------------
    # Case 9: Poison Spell CC Counter Never Before Troops
    # ------------------------------------------------------------------
    def test_case_09_poison_spell_cc_counter_never_before_troops(self):
        from ai_strategist import validate_and_normalize_plan

        bm = _make_synthetic_base_map()
        slots = [
            {"type": "Troops", "qty": "12", "ai_unit": "Dragon"},
            {"type": "Spells", "qty": "2", "ai_unit": "Poison"},
        ]
        raw = {
            "attack_side": "NW",
            "timeline": [
                {"t": 0.0, "slot": 2, "action": "deploy", "points": ["Z5"], "qty": 2, "note": "Early Poison spam"},
                {"t": 0.0, "slot": 1, "action": "deploy", "style": "corners", "points": ["P1", "P4"], "qty": 4},
                {"t": 2.5, "slot": 1, "action": "deploy", "style": "line", "points": ["P2", "P3"], "qty": 8},
            ],
        }
        plan = validate_and_normalize_plan(raw, bm, slots, ensure_complete=True)
        poison_steps = [s for s in plan["timeline"] if s["slot"] == 2 and s["action"] == "deploy"]
        self.assertEqual(len(poison_steps), 2)
        self.assertTrue(all(s["qty"] == 1 for s in poison_steps))
        self.assertGreaterEqual(poison_steps[0]["t"], 2.5 + 2.5)
        self.assertAlmostEqual(poison_steps[1]["t"] - poison_steps[0]["t"], 4.5, delta=0.05)

    # ------------------------------------------------------------------
    # Case 10: Complete Item Encyclopedia Coverage Across All Categories
    # ------------------------------------------------------------------
    def test_case_10_complete_item_encyclopedia_coverage_all_categories(self):
        from coc_knowledge import (
            DEFENSE_PLAYBOOK,
            EQUIPMENT_PLAYBOOK,
            SIEGE_PLAYBOOK,
            SPELL_PLAYBOOK,
            SPELL_VISUAL_CUES,
            TROOP_PLAYBOOK,
            get_item_knowledge,
        )

        # Defenses (>= 14 including TH16-17 merged defenses & Builder Hut)
        self.assertGreaterEqual(len(DEFENSE_PLAYBOOK), 14)
        for d in ("Ricochet Cannon", "Multi-Archer Tower", "Firespitter", "Multi-Gear Tower", "Builder Hut"):
            self.assertIn(d, DEFENSE_PLAYBOOK)

        # Spells (>= 16 including Recall, Revive, Ice Block + visual cues)
        self.assertGreaterEqual(len(SPELL_PLAYBOOK), 16)
        for sp in ("Recall", "Revive", "Ice Block"):
            self.assertIn(sp, SPELL_PLAYBOOK)
        cues_low = SPELL_VISUAL_CUES.lower()
        self.assertIn("haste", cues_low)
        self.assertIn("pink", cues_low)
        self.assertIn("rage", cues_low)
        self.assertIn("purple", cues_low)
        self.assertIn("freeze", cues_low)
        self.assertIn("icy", cues_low)

        # Hero Equipment (>= 20 covering all 5 Heroes)
        self.assertGreaterEqual(len(EQUIPMENT_PLAYBOOK), 20)
        covered_heroes = {info["hero"] for info in EQUIPMENT_PLAYBOOK.values()}
        for h in ("Barbarian King", "Archer Queen", "Grand Warden", "Royal Champion", "Minion Prince"):
            self.assertIn(h, covered_heroes, f"Missing Hero Equipment coverage for {h}")

        # Sieges (>= 7 including Battle Drill & Troop Launcher)
        self.assertGreaterEqual(len(SIEGE_PLAYBOOK), 7)
        for sg in ("Battle Drill", "Troop Launcher"):
            self.assertIn(sg, SIEGE_PLAYBOOK)

        # Troops (>= 32 including Super Troops)
        self.assertGreaterEqual(len(TROOP_PLAYBOOK), 32)
        for st in ("Super Dragon", "Super Yeti", "Super Archer", "Super Wizard", "Super Bowler", "Super Minion", "Super Witch"):
            self.assertIn(st, TROOP_PLAYBOOK)

        # Unified alias resolution via get_item_knowledge()
        expected_aliases = {
            "zap": "Lightning",
            "eq": "Earthquake",
            "gw": "Grand Warden",
            "aq": "Archer Queen",
            "bk": "Barbarian King",
            "rc": "Royal Champion",
            "mp": "Minion Prince",
            "blimp": "Battle Blimp",
            "edrag": "Electro Dragon",
            "ga": "Giant Arrow",
            "tome": "Eternal Tome",
            "fb": "Fireball",
            "recall": "Recall",
            "revive": "Revive",
            "ice block": "Ice Block",
            "battle drill": "Battle Drill",
            "firespitter": "Firespitter",
            "super dragon": "Super Dragon",
        }
        for alias, expected_name in expected_aliases.items():
            resolved = get_item_knowledge(alias)
            self.assertIsNotNone(resolved, f"get_item_knowledge({alias!r}) returned None")
            self.assertEqual(
                resolved["name"],
                expected_name,
                f"get_item_knowledge({alias!r}) -> {resolved['name']}, expected {expected_name}",
            )

    # ------------------------------------------------------------------
    # Case 11: Sneaky Goblin Farming Archetype
    # ------------------------------------------------------------------
    def test_case_11_sneaky_goblin_farming_archetype(self):
        from ai_strategist import validate_and_normalize_plan
        from coc_knowledge import detect_army_archetype

        bm = _make_synthetic_base_map()
        slots = [
            {"type": "Troops", "qty": "40", "ai_unit": "Sneaky Goblin"},
            {"type": "Spells", "qty": "2", "ai_unit": "Jump"},
            {"type": "Spells", "qty": "4", "ai_unit": "Haste"},
            {"type": "Spells", "qty": "3", "ai_unit": "Invisibility"},
        ]
        self.assertEqual(detect_army_archetype(slots)[0], "Sneaky Goblin Farm")

        raw = {
            "attack_side": "SW",
            "timeline": [
                {"t": 0.0, "slot": 1, "action": "deploy", "style": "corners", "points": ["P13", "P16"], "qty": 10},
                {"t": 2.5, "slot": 1, "action": "deploy", "style": "line", "points": ["P14", "P15"], "qty": 30},
                {"t": 5.5, "slot": 2, "action": "deploy", "points": ["Z8"], "qty": 2, "note": "Jump path to TH"},
                {"t": 6.0, "slot": 3, "action": "deploy", "points": ["Z8"], "qty": 4, "note": "Haste path"},
                {"t": 6.5, "slot": 4, "action": "deploy", "points": ["Z5"], "qty": 3, "note": "Invis on TH"},
            ],
        }
        plan = validate_and_normalize_plan(raw, bm, slots, ensure_complete=True)
        self.assertEqual(plan["archetype"], "Sneaky Goblin Farm")

        tl = plan["timeline"]
        jump_steps = [s for s in tl if s["slot"] == 2 and s["action"] == "deploy"]
        haste_steps = [s for s in tl if s["slot"] == 3 and s["action"] == "deploy"]
        invis_steps = [s for s in tl if s["slot"] == 4 and s["action"] == "deploy"]

        self.assertEqual(len(jump_steps), 2)
        self.assertAlmostEqual(jump_steps[1]["t"] - jump_steps[0]["t"], 4.5, delta=0.05)

        self.assertEqual(len(invis_steps), 3)
        for a, b in zip(invis_steps, invis_steps[1:]):
            self.assertAlmostEqual(b["t"] - a["t"], 4.5, delta=0.05)

        self.assertGreaterEqual(len(haste_steps), 2)
        self.assertEqual(sum(s["qty"] for s in haste_steps), 4)
        self.assertGreaterEqual(len({p for s in haste_steps for p in s["points"]}), 2)

    # ------------------------------------------------------------------
    # Case 12: Hybrid Hog-Miner Archetype
    # ------------------------------------------------------------------
    def test_case_12_hybrid_hog_miner_archetype(self):
        from ai_strategist import validate_and_normalize_plan
        from coc_knowledge import detect_army_archetype

        bm = _make_synthetic_base_map()
        slots = [
            {"type": "Troops", "qty": "14", "ai_unit": "Miner"},
            {"type": "Troops", "qty": "14", "ai_unit": "Hog Rider"},
            {"type": "Hero", "qty": "1", "ai_unit": "Grand Warden"},
            {"type": "Spells", "qty": "4", "ai_unit": "Heal"},
        ]
        self.assertEqual(detect_army_archetype(slots)[0], "Hybrid Hog-Miner")

        raw = {
            "attack_side": "SE",
            "timeline": [
                {"t": 0.0, "slot": 1, "action": "deploy", "style": "line", "points": ["P10", "P11"], "qty": 14},
                {"t": 2.0, "slot": 2, "action": "deploy", "style": "line", "points": ["P10", "P11"], "qty": 14},
                {"t": 2.8, "slot": 3, "action": "deploy", "points": ["P10"], "qty": 1},
                # Early single-point Heal dump -> must shift after troops & spread
                {"t": 0.5, "slot": 4, "action": "deploy", "points": ["Z6"], "qty": 4, "note": "Heal Hybrid"},
            ],
        }
        plan = validate_and_normalize_plan(raw, bm, slots, ensure_complete=True)
        self.assertEqual(plan["archetype"], "Hybrid Hog-Miner")

        tl = plan["timeline"]
        heal_steps = [s for s in tl if s["slot"] == 4 and s["action"] == "deploy"]
        self.assertGreaterEqual(len(heal_steps), 2)
        self.assertEqual(sum(s["qty"] for s in heal_steps), 4)
        self.assertGreaterEqual(len({p for s in heal_steps for p in s["points"]}), 2)
        for hs in heal_steps:
            self.assertGreaterEqual(hs["t"], 3.5)

        gw_dep = next(s for s in tl if s["slot"] == 3 and s["action"] == "deploy")
        gw_ab = [s for s in tl if s["slot"] == 3 and s["action"] == "ability"]
        self.assertEqual(len(gw_ab), 1, f"Expected auto-scheduled GW Tome, got {gw_ab}")
        self.assertGreaterEqual(gw_ab[0]["t"], gw_dep["t"] + 5.5)

    # ------------------------------------------------------------------
    # Case 13: Red-Area Enforcement & Bottom Equipment Strip Safety
    # ------------------------------------------------------------------
    def test_case_13_red_area_enforcement_and_bottom_equipment_strip_safety(self):
        from ai_strategist import validate_and_normalize_plan
        from base_analyzer import OUTER_POINT_IDS, analyze_base

        outer_set = set(OUTER_POINT_IDS)
        for label, img in (
            ("temp_screen.png", self.temp_img),
            ("media_1797158648967_34ac0650.jpg", self.real_battle_img),
        ):
            bm = analyze_base(img, use_yolo=False)
            for pid in OUTER_POINT_IDS:
                cx, cy = bm["points"][pid]
                self.assertLessEqual(
                    cy,
                    536,
                    f"{label}: {pid} canonical cy={cy} exceeds 536 (risks hitting Hero Equipment strip!)",
                )

        # Validator remaps Troop/Hero/Siege targeting inner Z1..Z9 or D1..Dn onto safe outer P1..P16
        bm = _make_synthetic_base_map(
            yolo_detections=[
                {"marker": "D1", "class": "town_hall", "zone": "Z5", "canon_center": (640, 330), "priority": 100, "conf": 0.95},
                {"marker": "D2", "class": "monolith", "zone": "Z6", "canon_center": (795, 435), "priority": 95, "conf": 0.92},
            ]
        )
        slots = [
            {"type": "Troops", "qty": "8", "ai_unit": "Dragon"},
            {"type": "Siege", "qty": "1", "ai_unit": "Battle Blimp"},
            {"type": "Hero", "qty": "1", "ai_unit": "Archer Queen"},
            {"type": "Spells", "qty": "2", "ai_unit": "Freeze"},
        ]
        raw = {
            "attack_side": "NE",
            "timeline": [
                {"t": 0.0, "slot": 1, "action": "deploy", "points": ["Z5", "D1"], "qty": 8},
                {"t": 2.5, "slot": 2, "action": "deploy", "points": ["Z3"], "qty": 1},
                {"t": 3.0, "slot": 3, "action": "deploy", "points": ["D2"], "qty": 1},
                {"t": 6.5, "slot": 4, "action": "deploy", "points": ["D2"], "qty": 2},
            ],
        }
        plan = validate_and_normalize_plan(raw, bm, slots, ensure_complete=True)
        for st in plan["timeline"]:
            if st["action"] != "deploy":
                continue
            if st["slot"] in (1, 2, 3):
                for pt in st["points"]:
                    self.assertIn(pt, outer_set, f"Non-spell deploy leaked into inner zone/D-marker: {st}")
            elif st["slot"] == 4:
                self.assertEqual(st["points"], ["D2"])

    # ------------------------------------------------------------------
    # Case 14: Closed-Loop Real-Time Hero HP Rescue Emergency Ability
    # ------------------------------------------------------------------
    def test_case_14_closed_loop_real_time_hero_hp_rescue_emergency_ability(self):
        from army_scanner import read_hero_hp_ratio
        from attack_logic import AttackLogic

        # A. Real temp_screen.png HP bars: AQ(S3)/BK(S4)/GW(S5) live 1.0, undeployed RC(S6) None, non-Heroes None
        self.assertEqual(read_hero_hp_ratio(self.temp_img, self.cal_slot_coords[2]), 1.0)
        self.assertEqual(read_hero_hp_ratio(self.temp_img, self.cal_slot_coords[3]), 1.0)
        self.assertEqual(read_hero_hp_ratio(self.temp_img, self.cal_slot_coords[4]), 1.0)
        self.assertIsNone(read_hero_hp_ratio(self.temp_img, self.cal_slot_coords[5]))
        for non_hero_idx in (0, 1, 6, 7):
            self.assertIsNone(
                read_hero_hp_ratio(self.temp_img, self.cal_slot_coords[non_hero_idx]),
                f"Non-hero slot S{non_hero_idx + 1} should return None",
            )

        # B. Real media_1797158648967_34ac0650.jpg: AQ hurt ~0.67, GW 1.0, dead BK & RC None
        aq_hurt_hp = read_hero_hp_ratio(self.real_battle_img, (400, 655))
        self.assertIsNotNone(aq_hurt_hp)
        self.assertAlmostEqual(aq_hurt_hp, 0.67, delta=0.10)
        self.assertEqual(read_hero_hp_ratio(self.real_battle_img, (560, 655)), 1.0)
        self.assertIsNone(read_hero_hp_ratio(self.real_battle_img, (480, 655)))  # BK dead
        self.assertIsNone(read_hero_hp_ratio(self.real_battle_img, (640, 655)))  # RC dead

        # C. Paint AQ's HP bar on a copy of temp_screen.png to 30% red + 70% dark track
        mod_img = self.temp_img.copy()
        h, w = mod_img.shape[:2]
        aq_cx, aq_cy = self.cal_slot_coords[2]
        nat_x = aq_cx * (float(w) / 1280.0)
        nat_y = aq_cy * (float(h) / 720.0)
        rx = max(16, int(round(min(w * 0.028, h * 0.052))))
        x0, x1 = max(0, int(round(nat_x)) - rx), min(w, int(round(nat_x)) + rx + 1)
        y0, y1 = max(0, int(round(nat_y - h * 0.135))), min(h, int(round(nat_y - h * 0.040)))
        band = mod_img[y0:y1, x0:x1]
        hsv = cv2.cvtColor(band, cv2.COLOR_BGR2HSV)
        green_mask = (
            (hsv[:, :, 0] >= 35) & (hsv[:, :, 0] <= 85) & (hsv[:, :, 1] >= 100) & (hsv[:, :, 2] >= 90)
        ).astype(np.uint8)
        n_lbl, _, stats, _ = cv2.connectedComponentsWithStats(green_mask, connectivity=8)
        bar_box = None
        for i in range(1, n_lbl):
            lx, ly, lw, lh, _ = [int(v) for v in stats[i]]
            if lw >= 30 and lh <= 25:
                bar_box = (x0 + lx, y0 + ly, x0 + lx + lw, y0 + ly + lh)
                break
        self.assertIsNotNone(bar_box, "Failed to locate AQ green HP bar component on temp_screen.png")
        gx0, gy0, gx1, gy1 = bar_box
        red_w = max(4, int(round((gx1 - gx0) * 0.30)))
        mod_img[gy0:gy1, gx0 : gx0 + red_w] = (20, 25, 225)       # vivid red 30%
        mod_img[gy0:gy1, gx0 + red_w : gx1] = (28, 28, 28)        # dark empty track 70%

        low_hp = read_hero_hp_ratio(mod_img, self.cal_slot_coords[2])
        self.assertIsNotNone(low_hp)
        self.assertLessEqual(low_hp, 0.42, f"Expected modified AQ HP <= 0.42, got {low_hp}")
        self.assertEqual(read_hero_hp_ratio(mod_img, self.cal_slot_coords[3]), 1.0)
        self.assertEqual(read_hero_hp_ratio(mod_img, self.cal_slot_coords[4]), 1.0)

        # Run AttackLogic._check_hero_hp_rescue()
        adb = MagicMock()
        clicked = []
        adb.click_canonical.side_effect = lambda x, y, **kw: clicked.append((x, y))
        ui = MagicMock()
        ui.bot_running = True
        ui.logs = []
        ui.log.side_effect = lambda msg: ui.logs.append(msg)

        logic = AttackLogic(adb, coords={"slot_coords": self.cal_slot_coords})
        deployed_heroes = [
            (2, {"type": "Hero", "ai_unit": "Archer Queen"}),
            (3, {"type": "Hero", "ai_unit": "Barbarian King"}),
            (4, {"type": "Hero", "ai_unit": "Grand Warden"}),
        ]
        activated = set()

        with patch("time.sleep", return_value=None):
            rescued_1 = logic._check_hero_hp_rescue(mod_img, deployed_heroes, activated, ui)
            rescued_2 = logic._check_hero_hp_rescue(mod_img, deployed_heroes, activated, ui)

        self.assertEqual(rescued_1, 1, f"Expected immediate AQ rescue (1), got {rescued_1}")
        self.assertEqual(activated, {2}, f"Only AQ (idx 2) should be activated, not healthy BK/GW: {activated}")
        self.assertEqual(len(clicked), 1, f"Expected exactly 1 click (no double-trigger), got {clicked}")
        self.assertLessEqual(abs(clicked[0][0] - aq_cx), 10)
        self.assertLessEqual(abs(clicked[0][1] - aq_cy), 10)
        self.assertEqual(rescued_2, 0, "Second rescue poll must NOT double-trigger AQ")

    # ------------------------------------------------------------------
    # Case 15: Zero-Obstruction Footer Army Bar & x0 Depletion
    # ------------------------------------------------------------------
    def test_case_15_zero_obstruction_footer_army_bar_and_x0_depletion(self):
        from army_scanner import (
            BAR_X0_RATIO,
            BAR_X1_RATIO,
            BAR_Y0_RATIO,
            DEFAULT_MAX_WIDTH,
            FOOTER_HEIGHT,
            crop_annotated_army_bar,
            format_scanned_army_summary,
        )

        h, w = self.temp_img.shape[:2]
        crop_y0 = int(h * BAR_Y0_RATIO)
        crop_x0 = int(w * BAR_X0_RATIO)
        crop_x1 = int(w * BAR_X1_RATIO)
        raw_crop_h = h - crop_y0
        raw_crop_w = crop_x1 - crop_x0
        scaled_crop_h = int(round(raw_crop_h * (float(DEFAULT_MAX_WIDTH) / float(raw_crop_w))))

        res = crop_annotated_army_bar(self.temp_img, slot_coords=self.cal_slot_coords)
        bar_bgr = res["bar_bgr"]
        self.assertIsNotNone(bar_bgr)
        self.assertEqual(bar_bgr.shape[0], scaled_crop_h + FOOTER_HEIGHT)
        self.assertGreater(bar_bgr.shape[0], scaled_crop_h)

        # slot_hp_ratios populated
        hp_ratios = res["slot_hp_ratios"]
        self.assertEqual(len(hp_ratios), len(self.cal_slot_coords))
        self.assertEqual(hp_ratios[3], 1.0)
        self.assertEqual(hp_ratios[4], 1.0)
        self.assertEqual(hp_ratios[5], 1.0)
        self.assertIsNone(hp_ratios[6])

        # slot_states matches depleted S1/S2 vs active S3..S8
        states = res["slot_states"]
        self.assertEqual(states[1], "depleted")
        self.assertEqual(states[2], "depleted")
        for s_num in range(3, 9):
            self.assertEqual(states[s_num], "active", f"Expected S{s_num} active on temp_screen.png, got {states}")

        # format_scanned_army_summary() produces 0 em-dashes
        summary = format_scanned_army_summary(
            [
                {"slot": 1, "unit": "Dragon\u2014Air", "role": "air_core", "qty": 10},
                {"slot": 3, "unit": "Archer Queen", "role": "hero", "qty": 1},
                {"slot": 6, "unit": "Haste", "role": "spell", "qty": 8},
            ]
        )
        self.assertIn("S1:Dragon-Air(x10)", summary)
        self.assertIn("S3:Archer Queen", summary)
        self.assertIn("S6:Haste(x8)", summary)
        self.assertNotIn("\u2014", summary)

    # ------------------------------------------------------------------
    # Case 16: Pro Geometry Advisor Speed & GUI Summary / Em-Dash Hygiene
    # ------------------------------------------------------------------
    def test_case_16_pro_geometry_advisor_speed_and_gui_summary_hygiene(self):
        import gui
        from tactical_planner import (
            build_pro_geometry_report,
            format_geometry_advisor_prompt,
        )

        # Warm call + timed pure-geometry call (< 15ms)
        _ = build_pro_geometry_report(self.temp_bm_yolo)
        t0 = time.perf_counter()
        report = build_pro_geometry_report(self.temp_bm_yolo)
        geo_ms = (time.perf_counter() - t0) * 1000.0

        self.assertLess(geo_ms, 15.0, f"Pure geometry report took {geo_ms:.2f}ms (>= 15ms)")
        self.assertIn(report["best_side"], ("NW", "NE", "SE", "SW"))
        self.assertTrue(report["siege_entry"] and report["siege_entry"].get("entry_point"))
        self.assertTrue(report["zap_clusters"], "Expected non-empty zap_clusters on temp_screen.png")
        self.assertIsNotNone(report["giant_arrow"], "Expected non-None giant_arrow on temp_screen.png")
        self.assertTrue(report["arrival_times"], "Expected non-empty defense ETAs (arrival_times)")

        prompt_block = format_geometry_advisor_prompt(self.temp_bm_yolo)
        prompt_lines = [ln for ln in prompt_block.splitlines() if ln.strip()]
        self.assertGreaterEqual(len(prompt_lines), 3)
        self.assertLessEqual(len(prompt_lines), 6)
        self.assertIn("PRO GEOMETRY & TIMING ADVISOR:", prompt_block)
        self.assertIn("Best Side:", prompt_block)
        self.assertIn("Siege Lane:", prompt_block)
        self.assertIn("Defense ETA", prompt_block)
        self.assertNotIn("\u2014", prompt_block)

        # Verify gui.py _format_ai_plan_summary renders all pro sections cleanly
        dummy_gui = gui.CoCMasterUI.__new__(gui.CoCMasterUI)
        sample_plan = {
            "source": "llm",
            "attack_side": "NE",
            "archetype": "Hydra Air Push",
            "geometry_summary": "Best: NE | Siege: P7->D1 (6.7s) | Zap: D5+D7 | GiantArrow: P2 (3 hits)",
            "scanned_army": [
                {"slot": 1, "unit": "Dragon", "role": "air_core", "qty": 10},
                {"slot": 2, "unit": "Grand Warden", "role": "hero_support", "qty": 1, "equipment": ["Eternal Tome", "Healing Tome"]},
            ],
            "threats": {
                "town_hall": "Z3",
                "air_defenses": ["Z4", "Z9"],
                "scattershots": ["Z1", "Z7"],
                "air_sweepers": "pointing SW",
            },
            "selected_points": ["P5", "P6", "P7", "P8", "Z3"],
            "analysis": "Attack NE behind sweepers with Dragons and Warden Tome.",
            "base_map": self.temp_bm_yolo,
            "timeline": [
                {"t": 0.0, "slot": 1, "action": "deploy", "points": ["P5", "P8"], "qty": 4, "note": "Funnel NE"},
                {"t": 2.5, "slot": 1, "action": "deploy", "points": ["P6", "P7"], "qty": 6, "note": "Core push"},
            ],
        }
        rendered = dummy_gui._format_ai_plan_summary(sample_plan, elapsed_ms=1234.0)
        for token in (
            "Geometry:",
            "Archetype:",
            "Scanned Army:",
            "YOLO Defenses",
            "Threats:",
            "Red-Area Safe:",
        ):
            self.assertIn(token, rendered, f"GUI summary missing {token!r}:\n{rendered}")
        self.assertNotIn("\u2014", rendered)

        # Zero em-dashes across core UI / tactical / knowledge / detector modules
        for fname in ("gui.py", "i18n.py", "army_scanner.py", "coc_knowledge.py", "tactical_planner.py", "yolo_detector.py", "ai_strategist.py"):
            fpath = os.path.join(ROOT_DIR, fname)
            with open(fpath, "r", encoding="utf-8") as fh:
                src = fh.read()
            self.assertNotIn("\u2014", src, f"Forbidden em-dash found in {fname}")

    # ------------------------------------------------------------------
    # Case 17: Slot-Type Hydration Guard Rejects Mismatched Categories
    # ------------------------------------------------------------------
    def test_case_17_slot_type_hydration_guard_rejects_mismatched_categories(self):
        from ai_strategist import validate_and_normalize_plan

        bm = _make_synthetic_base_map()
        slots = [
            {"type": "Troops", "qty": "10", "ai_unit": "Auto"},
            {"type": "Hero", "qty": "1", "ai_unit": "Auto"},
            {"type": "Spells", "qty": "8", "ai_unit": "Auto"},
            {"type": "Spells", "qty": "3", "ai_unit": "Auto"},
        ]
        # Simulate shifted/out-of-order LLM scan putting Hero into Spell slot & Spell into Hero slot
        raw = {
            "attack_side": "NE",
            "scanned_army": [
                {"slot": 1, "unit": "Dragon", "role": "air_core", "qty": 10},
                {"slot": 2, "unit": "Haste", "role": "spell", "qty": 1},           # INVALID: Spell in Hero slot!
                {"slot": 3, "unit": "Royal Champion", "role": "hero", "qty": 8, "equipment": ["Rocket Spear"]},  # INVALID: Hero in Spell slot!
                {"slot": 4, "unit": "Freeze", "role": "spell", "qty": 3},          # VALID: Spell in Spell slot!
            ],
            "timeline": [
                {"t": 0.0, "slot": 1, "action": "deploy", "style": "corners", "points": ["P5", "P8"], "qty": 4},
                {"t": 2.5, "slot": 1, "action": "deploy", "style": "line", "points": ["P6", "P7"], "qty": 6},
                {"t": 3.5, "slot": 2, "action": "deploy", "points": ["P6"], "qty": 1},
            ],
        }
        plan = validate_and_normalize_plan(raw, bm, slots, ensure_complete=True)
        scanned_by_slot = {e["slot"]: e["unit"] for e in plan["scanned_army"]}
        self.assertEqual(scanned_by_slot.get(1), "Dragon")
        self.assertNotIn(2, scanned_by_slot, "Spell must be rejected from Hero slot")
        self.assertNotIn(3, scanned_by_slot, "Hero must be rejected from Spell slot")
        self.assertEqual(scanned_by_slot.get(4), "Freeze")
        # Ensure S3 auto-completed spell notes NEVER say "Royal Champion"
        s3_notes = " ".join(s.get("note", "") for s in plan["timeline"] if s["slot"] == 3)
        self.assertNotIn("Royal Champion", s3_notes)
        # Ensure S4 valid Freeze was still hydrated & staggered 4.5s apart
        s4_steps = [s for s in plan["timeline"] if s["slot"] == 4 and s["action"] == "deploy"]
        self.assertEqual(len(s4_steps), 3)
        self.assertAlmostEqual(s4_steps[1]["t"] - s4_steps[0]["t"], 4.5, delta=0.05)

    # ------------------------------------------------------------------
    # Case 18: Buff Spell Corridor Lock & Poison/Revive Pro Timing
    # ------------------------------------------------------------------
    def test_case_18_buff_spells_locked_to_troop_corridor_and_poison_revive_timing(self):
        from ai_strategist import validate_and_normalize_plan

        bm = _make_synthetic_base_map()
        slots = [
            {"type": "Troops", "qty": "10", "ai_unit": "Dragon"},
            {"type": "Spells", "qty": "6", "ai_unit": "Haste"},
            {"type": "Spells", "qty": "1", "ai_unit": "Poison"},
            {"type": "Spells", "qty": "1", "ai_unit": "Revive"},
        ]
        # LLM erroneously throws Haste on opposite empty zones (Z8, Z9, Z3) during NW push,
        # and drops Poison & Revive way too early.
        raw = {
            "attack_side": "NW",
            "timeline": [
                {"t": 0.0, "slot": 1, "action": "deploy", "style": "corners", "points": ["P1", "P4"], "qty": 3},
                {"t": 2.5, "slot": 1, "action": "deploy", "style": "line", "points": ["P2", "P3"], "qty": 7},
                {"t": 6.0, "slot": 2, "action": "deploy", "points": ["Z8", "Z9"], "qty": 2},
                {"t": 8.0, "slot": 2, "action": "deploy", "points": ["Z3"], "qty": 2},
                {"t": 4.0, "slot": 3, "action": "deploy", "points": ["Z5"], "qty": 1},
                {"t": 5.0, "slot": 4, "action": "deploy", "points": ["Z5"], "qty": 1},
            ],
        }
        plan = validate_and_normalize_plan(raw, bm, slots, ensure_complete=True)
        nw_corridor = {"Z4", "Z1", "Z5", "Z6"}
        haste_steps = [s for s in plan["timeline"] if s["slot"] == 2 and s["action"] == "deploy"]
        self.assertEqual(sum(s["qty"] for s in haste_steps), 6)
        for hs in haste_steps:
            for pt in hs["points"]:
                self.assertIn(
                    pt,
                    nw_corridor,
                    f"Haste leaked outside NW forward troop corridor {nw_corridor}: {hs}",
                )

        poison_steps = [s for s in plan["timeline"] if s["slot"] == 3 and s["action"] == "deploy"]
        self.assertEqual(len(poison_steps), 1)
        self.assertGreaterEqual(poison_steps[0]["t"], 8.0, f"Poison dropped too early before CC emerges: {poison_steps[0]}")

        revive_steps = [s for s in plan["timeline"] if s["slot"] == 4 and s["action"] == "deploy"]
        self.assertEqual(len(revive_steps), 1)
        self.assertGreaterEqual(revive_steps[0]["t"], 16.0, f"Revive dropped too early before a Hero can fall: {revive_steps[0]}")

    # ------------------------------------------------------------------
    # Case 19: Main Core Troops Never Held Late + Live Post-Deploy Flush
    # ------------------------------------------------------------------
    def test_case_19_main_core_troops_never_held_late_and_post_deploy_flush(self):
        from ai_strategist import validate_and_normalize_plan
        from attack_logic import AttackLogic

        bm = _make_synthetic_base_map()
        slots = [
            {"type": "Troops", "qty": "10", "ai_unit": "Dragon"},
            {"type": "Troops", "qty": "4", "ai_unit": "Minion"},
            {"type": "Siege", "qty": "1", "ai_unit": "Battle Blimp"},
        ]
        # LLM holds 3 Dragons until t=16.0s and omits 2 more Dragons; Minions legitimately clean up at t=18.0s
        raw = {
            "attack_side": "NE",
            "timeline": [
                {"t": 0.0, "slot": 1, "action": "deploy", "style": "corners", "points": ["P5", "P8"], "qty": 2},
                {"t": 2.5, "slot": 1, "action": "deploy", "style": "line", "points": ["P6", "P7"], "qty": 3},
                {"t": 16.0, "slot": 1, "action": "deploy", "style": "line", "points": ["P6", "P7"], "qty": 3},
                {"t": 18.0, "slot": 2, "action": "deploy", "style": "point", "points": ["P5"], "qty": 4},
                {"t": 4.0, "slot": 3, "action": "deploy", "style": "point", "points": ["P6"], "qty": 1},
            ],
        }
        plan = validate_and_normalize_plan(raw, bm, slots, ensure_complete=True)
        dragon_steps = [s for s in plan["timeline"] if s["slot"] == 1 and s["action"] == "deploy"]
        self.assertEqual(sum(s["qty"] for s in dragon_steps), 10)
        for ds in dragon_steps:
            self.assertLessEqual(ds["t"], 3.5, f"Main core Dragon held back too late: {ds}")
        minion_steps = [s for s in plan["timeline"] if s["slot"] == 2 and s["action"] == "deploy"]
        self.assertEqual(len(minion_steps), 1)
        self.assertGreaterEqual(minion_steps[0]["t"], 15.0, "Cleanup Minion wave should stay late")

        # Part B: AttackLogic post-deploy leftover flush on a real active vs depleted screenshot
        # On temp_screen.png: cal_slot_coords[0] is gray x0 (depleted), cal_slot_coords[6] is vivid active!
        adb = MagicMock()
        click_log = []
        adb.click_canonical.side_effect = lambda x, y, **kw: click_log.append((x, y))
        adb.capture_screen.return_value = self.temp_img
        ui = MagicMock()
        ui.bot_running = True
        ui.logs = []
        ui.log.side_effect = lambda msg: ui.logs.append(msg)

        eye = MagicMock()
        eye.find_template.return_value = None
        eye.detect_screen.return_value = "return_home"
        target_cfg = {
            "slots": [{"type": "Troops", "qty": "6", "ai_unit": "Dragon"}],
            "surrender_time": 0,
            "ability_time": 0,
            "reward_mode": "random",
        }
        logic = AttackLogic(adb, coords={"slot_coords": [self.cal_slot_coords[6], self.cal_slot_coords[0]]})
        active_plan = {
            "source": "llm",
            "attack_side": "NE",
            "analysis": "Flush leftover main troop test",
            "base_map": bm,
            "timeline": [
                {"t": 0.0, "slot": 1, "action": "deploy", "style": "line", "points": ["P6", "P7"], "qty": 6, "note": "Main Dragons"},
            ],
        }
        with patch("time.sleep", return_value=None), patch.object(logic, "_run_phase4_monitoring", return_value=True):
            logic.deploy_ai_timeline(active_plan, target_cfg, eye, ui)
        self.assertTrue(
            any("auto-flush" in m for m in ui.logs),
            f"Expected post-deploy leftover flush for still-active main troop slot, logs={ui.logs}",
        )

        # Verify NO flush when slot is already depleted (cal_slot_coords[0] = x0 gray)
        ui2 = MagicMock()
        ui2.bot_running = True
        ui2.logs = []
        ui2.log.side_effect = lambda msg: ui2.logs.append(msg)
        logic2 = AttackLogic(adb, coords={"slot_coords": [self.cal_slot_coords[0]]})
        with patch("time.sleep", return_value=None), patch.object(logic2, "_run_phase4_monitoring", return_value=True):
            logic2.deploy_ai_timeline(active_plan, target_cfg, eye, ui2)
        self.assertFalse(
            any("auto-flush" in m for m in ui2.logs),
            f"Must NOT flush an already-depleted x0 slot, logs={ui2.logs}",
        )

    # ------------------------------------------------------------------
    # Case 20: Grand Warden Immunity Timing + Strict Warden HP Threshold
    # ------------------------------------------------------------------
    def test_case_20_warden_immunity_never_early_and_strict_hp_rescue_threshold(self):
        from ai_strategist import validate_and_normalize_plan
        from army_scanner import read_hero_hp_ratio
        from attack_logic import AttackLogic

        bm = _make_synthetic_base_map()
        slots = [
            {"type": "Troops", "qty": "10", "ai_unit": "Dragon"},
            {"type": "Hero", "qty": "1", "ai_unit": "Barbarian King"},
            {"type": "Hero", "qty": "1", "ai_unit": "Grand Warden", "equipment": ["Eternal Tome", "Healing Tome"]},
            {"type": "Hero", "qty": "1", "ai_unit": "Royal Champion"},
        ]
        # LLM tries to pop Grand Warden Eternal Tome right at t=5.5s (too early!) and omits BK + RC
        raw = {
            "attack_side": "NE",
            "timeline": [
                {"t": 0.0, "slot": 1, "action": "deploy", "style": "corners", "points": ["P5", "P8"], "qty": 3},
                {"t": 2.5, "slot": 1, "action": "deploy", "style": "line", "points": ["P6", "P7"], "qty": 7},
                {"t": 4.0, "slot": 3, "action": "deploy", "style": "point", "points": ["P6"], "qty": 1},
                {"t": 5.5, "slot": 3, "action": "ability", "points": [], "qty": 1, "note": "Early Warden pop"},
            ],
        }
        plan = validate_and_normalize_plan(raw, bm, slots, ensure_complete=True)
        gw_ab = [s for s in plan["timeline"] if s["slot"] == 3 and s["action"] == "ability"]
        self.assertEqual(len(gw_ab), 1)
        self.assertGreaterEqual(
            gw_ab[0]["t"],
            11.0,
            f"Grand Warden Eternal Tome popped too early (must hold >= max(deploy+7.0, main+8.5)=11.0): {gw_ab[0]}",
        )
        # Omitted Royal Champion auto-completes delayed on backend flank (>= main_troop_t + 4.5 = 7.0s)
        rc_dep = [s for s in plan["timeline"] if s["slot"] == 4 and s["action"] == "deploy"]
        self.assertEqual(len(rc_dep), 1)
        self.assertGreaterEqual(rc_dep[0]["t"], 7.0, f"RC should delay backend flank: {rc_dep[0]}")
        self.assertIn(rc_dep[0]["points"][0], ("P5", "P8"))

        # Part B: Helper to paint a hero's HP bar on temp_screen.png to an exact fraction
        def _paint_hero_bar(img_bgr, canon_xy, frac):
            out = img_bgr.copy()
            h, w = out.shape[:2]
            cx, cy = canon_xy
            nat_x = cx * (float(w) / 1280.0)
            nat_y = cy * (float(h) / 720.0)
            rx = max(16, int(round(min(w * 0.028, h * 0.052))))
            x0, x1 = max(0, int(round(nat_x)) - rx), min(w, int(round(nat_x)) + rx + 1)
            y0, y1 = max(0, int(round(nat_y - h * 0.135))), min(h, int(round(nat_y - h * 0.040)))
            band = out[y0:y1, x0:x1]
            hsv = cv2.cvtColor(band, cv2.COLOR_BGR2HSV)
            green_mask = (
                (hsv[:, :, 0] >= 35) & (hsv[:, :, 0] <= 85) & (hsv[:, :, 1] >= 100) & (hsv[:, :, 2] >= 90)
            ).astype(np.uint8)
            n_lbl, _, stats, _ = cv2.connectedComponentsWithStats(green_mask, connectivity=8)
            bar_box = None
            for i in range(1, n_lbl):
                lx, ly, lw, lh, _ = [int(v) for v in stats[i]]
                if lw >= 30 and lh <= 25:
                    bar_box = (x0 + lx, y0 + ly, x0 + lx + lw, y0 + ly + lh)
                    break
            self.assertIsNotNone(bar_box, f"Failed to locate green HP bar at {canon_xy}")
            gx0, gy0, gx1, gy1 = bar_box
            fill_w = max(3, int(round((gx1 - gx0) * frac)))
            out[gy0:gy1, gx0 : gx0 + fill_w] = (20, 25, 225)
            out[gy0:gy1, gx0 + fill_w : gx1] = (28, 28, 28)
            return out

        # Paint both BK (idx 3) and GW (idx 4) to 35% HP -> BK MUST rescue (<=0.42), GW MUST hold (>0.24)!
        img_35 = _paint_hero_bar(self.temp_img, self.cal_slot_coords[3], 0.35)
        img_35 = _paint_hero_bar(img_35, self.cal_slot_coords[4], 0.35)
        bk_hp = read_hero_hp_ratio(img_35, self.cal_slot_coords[3])
        gw_hp = read_hero_hp_ratio(img_35, self.cal_slot_coords[4])
        self.assertIsNotNone(bk_hp)
        self.assertIsNotNone(gw_hp)
        self.assertLessEqual(bk_hp, 0.42)
        self.assertGreater(gw_hp, 0.24)

        adb = MagicMock()
        clicked = []
        adb.click_canonical.side_effect = lambda x, y, **kw: clicked.append((x, y))
        ui = MagicMock()
        ui.bot_running = True
        ui.logs = []
        ui.log.side_effect = lambda msg: ui.logs.append(msg)

        logic = AttackLogic(adb, coords={"slot_coords": self.cal_slot_coords})
        deployed_heroes = [
            (3, {"type": "Hero", "ai_unit": "Barbarian King"}),
            (4, {"type": "Hero", "ai_unit": "Auto", "scanned_unit": "Grand Warden"}),
        ]
        activated = set()
        with patch("time.sleep", return_value=None):
            rescued_35 = logic._check_hero_hp_rescue(img_35, deployed_heroes, activated, ui)
        self.assertEqual(rescued_35, 1, "Only BK should rescue at 35% HP, NOT Grand Warden")
        self.assertEqual(activated, {3}, f"GW Eternal Tome must be held at 35% HP, activated={activated}")

        # Now drop GW to critical 18% HP (<= 0.24) -> GW MUST rescue immediately!
        img_18 = _paint_hero_bar(self.temp_img, self.cal_slot_coords[4], 0.18)
        gw_crit = read_hero_hp_ratio(img_18, self.cal_slot_coords[4])
        self.assertIsNotNone(gw_crit)
        self.assertLessEqual(gw_crit, 0.24)
        with patch("time.sleep", return_value=None):
            rescued_18 = logic._check_hero_hp_rescue(img_18, deployed_heroes, activated, ui)
        self.assertEqual(rescued_18, 1, "GW must emergency-rescue at critical 18% HP")
        self.assertEqual(activated, {3, 4})

    # ------------------------------------------------------------------
    # Case 21: Structural Base Reader (Compact vs Ring) + TrophyCoach Overlay
    # ------------------------------------------------------------------
    def test_case_21_structural_base_reader_compact_vs_ring_and_trophycoach_overlay(self):
        from base_analyzer import render_annotated_image, render_plan_overlay_image
        from tactical_planner import analyze_base_structure, format_geometry_advisor_prompt

        # A. Compact Core base with TH15 Giga Inferno + Monolith + Infernos in center
        compact_bm = _make_synthetic_base_map(
            yolo_detections=[
                {"marker": "D1", "class": "town_hall", "zone": "Z5", "canon_center": (640, 330), "native_center": (640, 330), "priority": 100, "conf": 0.96},
                {"marker": "D2", "class": "monolith", "zone": "Z5", "canon_center": (690, 315), "native_center": (690, 315), "priority": 95, "conf": 0.93},
                {"marker": "D3", "class": "inferno", "zone": "Z5", "canon_center": (590, 345), "native_center": (590, 345), "priority": 92, "conf": 0.91},
                {"marker": "D4", "class": "scattershot", "zone": "Z1", "canon_center": (650, 265), "native_center": (650, 265), "priority": 90, "conf": 0.90},
                {"marker": "D5", "class": "air_defense", "zone": "Z4", "canon_center": (575, 290), "native_center": (575, 290), "priority": 82, "conf": 0.89},
                {"marker": "D6", "class": "air_defense", "zone": "Z6", "canon_center": (710, 375), "native_center": (710, 375), "priority": 82, "conf": 0.88},
            ]
        )
        st_compact = analyze_base_structure(compact_bm, is_air_army=True)
        self.assertEqual(st_compact["base_layout"], "compact_core")
        self.assertEqual(st_compact["th_position"], "center_core")
        self.assertTrue(st_compact["th_bomb_risk"])
        self.assertTrue(st_compact["tactical_call"])
        self.assertNotIn("\u2014", st_compact["tactical_call"])

        # B. Wide Ring/Spread base -> requires wider 4-troop funnel so Dragons don't circle outside
        ring_bm = _make_synthetic_base_map(
            yolo_detections=[
                {"marker": "D1", "class": "town_hall", "zone": "Z5", "canon_center": (640, 330), "native_center": (640, 330), "priority": 100, "conf": 0.95},
                {"marker": "D2", "class": "air_defense", "zone": "Z4", "canon_center": (360, 175), "native_center": (360, 175), "priority": 82, "conf": 0.91},
                {"marker": "D3", "class": "air_defense", "zone": "Z2", "canon_center": (920, 175), "native_center": (920, 175), "priority": 82, "conf": 0.90},
                {"marker": "D4", "class": "inferno", "zone": "Z8", "canon_center": (365, 470), "native_center": (365, 470), "priority": 90, "conf": 0.89},
                {"marker": "D5", "class": "inferno", "zone": "Z6", "canon_center": (915, 470), "native_center": (915, 470), "priority": 90, "conf": 0.89},
                {"marker": "D6", "class": "scattershot", "zone": "Z1", "canon_center": (640, 120), "native_center": (640, 120), "priority": 90, "conf": 0.90},
                {"marker": "D7", "class": "scattershot", "zone": "Z9", "canon_center": (640, 505), "native_center": (640, 505), "priority": 90, "conf": 0.90},
            ]
        )
        st_ring = analyze_base_structure(ring_bm, is_air_army=True)
        self.assertEqual(st_ring["base_layout"], "ring_or_teaser")
        self.assertEqual(st_ring["funnel_qty_rec"], 4)
        self.assertGreaterEqual(st_ring["funnel_delay_rec"], 2.8)

        # Prompt block stays compact (<= 6 lines, zero em-dashes)
        p_txt = format_geometry_advisor_prompt(compact_bm)
        p_lines = [ln for ln in p_txt.splitlines() if ln.strip()]
        self.assertLessEqual(len(p_lines), 6, f"Prompt grew beyond 6 lines:\n{p_txt}")
        self.assertIn("Structure:", p_txt)
        self.assertNotIn("\u2014", p_txt)

        # C. TrophyCoach-style visual overlay renders cleanly & draws arrow/banner on top of base image
        sample_plan = {
            "attack_side": "NE",
            "archetype": "Hydra Air Push",
            "tactical_call": st_compact["tactical_call"],
            "selected_points": ["P5", "P6", "P7", "P8", "Z2", "Z5"],
            "timeline": [
                {"t": 0.0, "slot": 1, "action": "deploy", "style": "corners", "points": ["P5", "P8"], "qty": 3},
                {"t": 2.5, "slot": 1, "action": "deploy", "style": "line", "points": ["P6", "P7"], "qty": 7},
                {"t": 6.5, "slot": 2, "action": "deploy", "style": "point", "points": ["Z2", "Z5"], "qty": 2},
            ],
        }
        plain_ann = render_annotated_image(
            self.temp_img,
            self.temp_bm_yolo,
            selected_points=sample_plan["selected_points"],
            timeline=sample_plan["timeline"],
            max_width=960,
        )
        tactical_ov = render_plan_overlay_image(
            self.temp_img, self.temp_bm_yolo, plan=sample_plan, max_width=960
        )
        self.assertEqual(tactical_ov.shape, plain_ann.shape)
        self.assertGreater(
            float(np.abs(tactical_ov.astype(np.int16) - plain_ann.astype(np.int16)).mean()),
            0.2,
            "TrophyCoach tactical overlay should draw directional arrow, step badges, and call banner",
        )

    # ------------------------------------------------------------------
    # Case 22: Zero-Mistake Pre-Flight Auditor & Gemini HTTP 503 Recovery
    # ------------------------------------------------------------------
    def test_case_22_zero_mistake_pre_flight_auditor_and_503_auto_recovery(self):
        import json
        import urllib.error
        import ai_strategist
        from ai_strategist import audit_timeline_zero_mistakes

        bm = _make_synthetic_base_map()
        slots = [
            {"type": "Troops", "qty": "8", "ai_unit": "Dragon"},
            {"type": "Hero", "qty": "1", "ai_unit": "Grand Warden", "equipment": ["Eternal Tome"]},
            {"type": "Spells", "qty": "2", "ai_unit": "Haste"},
        ]
        # Dirty timeline with duplicate GW ability, stray points on ability, inner Z5 on Troop, over-qty
        dirty_plan = {
            "attack_side": "NE",
            "timeline": [
                {"t": 0.0, "slot": 1, "action": "deploy", "points": ["Z5", "P6"], "qty": 6},
                {"t": 2.5, "slot": 1, "action": "deploy", "points": ["P7"], "qty": 6},  # exceeds stock 8 -> cap to 2
                {"t": 4.0, "slot": 2, "action": "deploy", "points": ["P6"], "qty": 1},
                {"t": 12.0, "slot": 2, "action": "ability", "points": ["P6"], "qty": 1, "note": "GW Tome 1"},
                {"t": 14.0, "slot": 2, "action": "ability", "points": ["Z5"], "qty": 1, "note": "Duplicate GW Tome"},
                {"t": 7.0, "slot": 3, "action": "deploy", "points": ["Z2"], "qty": 2},
            ],
        }
        audited = audit_timeline_zero_mistakes(dirty_plan, bm, slots)
        tl = audited["timeline"]
        gw_abs = [s for s in tl if s["slot"] == 2 and s["action"] == "ability"]
        self.assertEqual(len(gw_abs), 1, "Duplicate Hero ability must be deduplicated to exactly 1")
        self.assertEqual(gw_abs[0]["points"], [], "Ability step must have clean empty points []")
        tr_steps = [s for s in tl if s["slot"] == 1 and s["action"] == "deploy"]
        self.assertEqual(sum(s["qty"] for s in tr_steps), 8, "Troop deploy qty must be capped at configured stock 8")
        for ts in tr_steps:
            for p in ts["points"]:
                self.assertTrue(p.startswith("P"), f"Non-spell deploy leaked inner point: {ts}")
        self.assertTrue(audited.get("tactical_call"))
        self.assertIsInstance(audited.get("base_structure"), dict)

        # Part B: Automatic 1-shot recovery from Gemini HTTP 503 on gemini-3.5-flash-lite -> gemini-2.5-flash
        err_503 = urllib.error.HTTPError(
            url="https://example.invalid/",
            code=503,
            msg="Service Unavailable",
            hdrs=None,
            fp=None,
        )
        ok_payload = json.dumps(
            {
                "archetype": "Hydra Air Push",
                "attack_side": "NE",
                "analysis": "Recovered via gemini-2.5-flash after 503 spike.",
                "selected_points": ["P5", "P6", "P7", "P8", "Z2", "Z5"],
                "timeline": [
                    {"t": 0.0, "slot": 1, "action": "deploy", "style": "corners", "points": ["P5", "P8"], "qty": 2},
                    {"t": 2.5, "slot": 1, "action": "deploy", "style": "line", "points": ["P6", "P7"], "qty": 6},
                    {"t": 4.0, "slot": 2, "action": "deploy", "points": ["P6"], "qty": 1},
                    {"t": 7.0, "slot": 3, "action": "deploy", "points": ["Z2", "Z5"], "qty": 2},
                    {"t": 12.0, "slot": 2, "action": "ability", "points": [], "qty": 1},
                ],
            }
        )
        called_models = []

        def _fake_call_gemini(_img, _prompt, _key, model, **_kw):
            called_models.append(model)
            if len(called_models) == 1:
                raise err_503
            return ok_payload

        with patch.object(ai_strategist, "_call_gemini", side_effect=_fake_call_gemini):
            recovered = ai_strategist.plan_attack(
                self.temp_img,
                slots,
                {"ai_provider": "gemini", "ai_model": "gemini-3.5-flash-lite", "ai_fallback": "local_funnel"},
                api_key="AIza-mock-key",
            )
        self.assertEqual(called_models, ["gemini-3.5-flash-lite", "gemini-2.5-flash"])
        self.assertEqual(recovered["source"], "llm")
        self.assertEqual(recovered["error"], "")
        self.assertTrue(recovered.get("tactical_call"))


if __name__ == "__main__":
    unittest.main(verbosity=2)
