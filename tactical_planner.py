"""Deterministic Pro-Geometry & Timing Advisor for COC Auto Farm v3.

Pure-math (< 5ms, zero-ML, zero-network) spatial reasoning module that consumes
`base_map` (canonical 1280x720 `points`, `red_area_stats`, and optional YOLO
`yolo_detections` with pinned `D1..Dn` markers) to compute exact tactical cues:
  1. `score_attack_sides()` - scores NW/NE/SE/SW by spawn safety, TH/Eagle proximity,
     air sweeper/AD alignment, and building density.
  2. `compute_siege_entry()` - finds optimal P1..P16 Battle Blimp / Log Launcher lane
     toward TH (or Z5) maximizing high-priority defense alignment and estimating pop time.
  3. `find_zap_clusters()` - detects 2+ defense clusters hit simultaneously by 1 Lightning.
  4. `find_giant_arrow_line()` - finds outer P1..P16 Archer Queen sniper line piercing
     the most Air Defenses / Air Sweepers / Infernos / Scattershots.
  5. `estimate_defense_arrival_times()` - computes ETA from attack side middle points
     to each pinned YOLO defense `D1..Dn`.
  6. `build_pro_geometry_report()` & `format_geometry_advisor_prompt()` - packages all
     metrics into a structured report and a compact 3-5 line Vision LLM prompt block.
"""
import math

from base_analyzer import INNER_ZONE_IDS, OUTER_POINT_IDS, SIDE_POINTS

_SIDES_ORDER = ("NW", "NE", "SE", "SW")

_ZAP_PRIORITY = {
    "monolith": 95,
    "eagle": 90,
    "scattershot": 85,
    "inferno": 82,
    "air_defense": 80,
    "spell_tower": 76,
    "air_sweeper": 72,
}

_GIANT_ARROW_CLASSES = frozenset(
    {"air_defense", "air_sweeper", "inferno", "scattershot"}
)

_HIGH_PRIORITY_LANE_CLASSES = frozenset(
    {
        "town_hall",
        "monolith",
        "eagle",
        "scattershot",
        "inferno",
        "air_defense",
        "spell_tower",
        "firespitter",
        "air_sweeper",
        "xbow",
        "clan_castle",
        "multi_archer_tower",
        "ricochet_cannon",
        "multi_gear_tower",
    }
)

_AIR_TROOP_HINTS = (
    "dragon",
    "balloon",
    "loon",
    "lava",
    "hound",
    "minion",
    "edrag",
    "e-drag",
    "bdrag",
    "sdrag",
    "smin",
    "rider",  # refined below so Root Rider is ground, Dragon Rider is air
)

_GROUND_TROOP_HINTS = (
    "root rider",
    "yeti",
    "golem",
    "wizard",
    "pekka",
    "p.e.k.k.a",
    "wall breaker",
    "hog",
    "miner",
    "bowler",
    "witch",
    "valkyrie",
    "valk",
    "titan",
    "healer",
    "goblin",
    "barbarian",
    "barb",
    "apprentice",
    "thrower",
    "archer",
    "sarch",
    "swiz",
    "sbowler",
    "swit",
    "syeti",
)


def _get_point_xy(points: dict, pid: str):
    """Safely fetch canonical (x, y) float tuple for marker `pid`."""
    if not isinstance(points, dict):
        return None
    val = points.get(pid)
    if isinstance(val, (list, tuple)) and len(val) >= 2:
        try:
            return float(val[0]), float(val[1])
        except (ValueError, TypeError):
            return None
    return None


def _side_core_midpoint(points: dict, side: str):
    """Return canonical (mx, my) midpoint of `SIDE_POINTS[side]` middle points (pts[1], pts[2])."""
    pids = SIDE_POINTS.get(side, SIDE_POINTS["NW"])
    mid_coords = []
    for pid in (pids[1], pids[2]):
        xy = _get_point_xy(points, pid)
        if xy is not None:
            mid_coords.append(xy)
    if not mid_coords:
        for pid in pids:
            xy = _get_point_xy(points, pid)
            if xy is not None:
                mid_coords.append(xy)
    if not mid_coords:
        defaults = {
            "NW": (370.0, 185.0),
            "NE": (910.0, 185.0),
            "SE": (910.0, 465.0),
            "SW": (370.0, 465.0),
        }
        return defaults.get(side, (640.0, 327.0))
    mx = sum(p[0] for p in mid_coords) / float(len(mid_coords))
    my = sum(p[1] for p in mid_coords) / float(len(mid_coords))
    return mx, my


def _nearest_zone(cx: float, cy: float, points: dict) -> str:
    """Return closest inner zone ID (`Z1..Z9`) to canonical `(cx, cy)`."""
    best_z = "Z5"
    best_d2 = float("inf")
    if isinstance(points, dict):
        for zid in INNER_ZONE_IDS:
            xy = _get_point_xy(points, zid)
            if xy is None:
                continue
            dx = xy[0] - cx
            dy = xy[1] - cy
            d2 = dx * dx + dy * dy
            if d2 < best_d2:
                best_d2 = d2
                best_z = zid
    return best_z


def _ray_perp_and_proj(px: float, py: float, x1: float, y1: float, x2: float, y2: float):
    """Compute perpendicular distance and forward projection of `(px, py)` onto ray `(x1, y1) -> (x2, y2)`.

    Returns `(perp_dist, proj_dist, seg_len)`.
    """
    dx = x2 - x1
    dy = y2 - y1
    seg_len = math.hypot(dx, dy)
    if seg_len < 1e-6:
        return math.hypot(px - x1, py - y1), 0.0, 0.0
    vx = px - x1
    vy = py - y1
    proj = (vx * dx + vy * dy) / seg_len
    perp = abs(vx * dy - vy * dx) / seg_len
    return perp, proj, seg_len


def _extract_yolo_items(base_map: dict) -> list:
    """Normalize YOLO detections from `base_map` into canonical `(x, y)` items."""
    if not isinstance(base_map, dict):
        return []
    points = base_map.get("points") if isinstance(base_map.get("points"), dict) else {}
    raw = base_map.get("yolo_detections") or []
    items = []
    for det in raw:
        if not isinstance(det, dict):
            continue
        cls_name = str(det.get("class", "") or "").strip().lower()
        if not cls_name:
            continue
        marker = str(det.get("marker", "") or "").strip()
        xy = None
        cc = det.get("canon_center")
        if isinstance(cc, (list, tuple)) and len(cc) >= 2:
            try:
                xy = (float(cc[0]), float(cc[1]))
            except (ValueError, TypeError):
                xy = None
        if xy is None and marker:
            xy = _get_point_xy(points, marker)
        if xy is None:
            continue
        zone = str(det.get("zone", "") or "").strip() or _nearest_zone(xy[0], xy[1], points)
        try:
            prio = int(det.get("priority", 10))
        except (ValueError, TypeError):
            prio = 10
        try:
            conf = float(det.get("conf", 0.5))
        except (ValueError, TypeError):
            conf = 0.5
        items.append(
            {
                "marker": marker,
                "class": cls_name,
                "xy": xy,
                "zone": zone,
                "priority": prio,
                "conf": conf,
            }
        )
    return items


def _infer_is_air_army(slots, slot_limit=None) -> bool:
    """Infer whether active slots represent an air army (True) or ground army (False)."""
    if not slots:
        return True
    slots_list = list(slots)
    limit = len(slots_list) if slot_limit is None else min(len(slots_list), max(0, int(slot_limit)))
    air_score = 0
    ground_score = 0
    for slot_cfg in slots_list[:limit]:
        if not isinstance(slot_cfg, dict):
            continue
        stype = str(slot_cfg.get("type", "") or "").strip().lower()
        if not stype or stype in ("empty", "hero", "spell", "spells", "siege", "cc"):
            continue
        unit = str(slot_cfg.get("ai_unit", "Auto") or "").strip().lower()
        if not unit or unit == "auto":
            continue
        try:
            qty = max(1, int(slot_cfg.get("qty", 1)))
        except (ValueError, TypeError):
            qty = 1
        if "dragon rider" in unit:
            air_score += qty
        elif any(h in unit for h in _GROUND_TROOP_HINTS):
            ground_score += qty
        elif any(h in unit for h in _AIR_TROOP_HINTS if h != "rider"):
            air_score += qty
    if ground_score > air_score:
        return False
    return True


def score_attack_sides(base_map, is_air_army: bool = True) -> dict:
    """Score all 4 diamond sides (`NW`, `NE`, `SE`, `SW`) deterministically.

    Factors:
      - Safe outer spawn count from `red_area_stats["point_safety"]` (penalizes tight/blocked)
      - Distance from side's core midpoint to YOLO `town_hall` and `eagle` (plus `monolith`)
      - Air Sweeper / Air Defense alignment adjustments when `is_air_army=True`
      - `side_density` tie-breaker when no YOLO detections exist

    Returns:
      `{"best_side": str, "scores": {"NW": float, ...}, "funnel_corners": [pA, pB], "core_line": [pM1, pM2]}`
    """
    bm = base_map if isinstance(base_map, dict) else {}
    points = bm.get("points") if isinstance(bm.get("points"), dict) else {}
    red_stats = bm.get("red_area_stats") if isinstance(bm.get("red_area_stats"), dict) else {}
    point_safety = red_stats.get("point_safety") if isinstance(red_stats.get("point_safety"), dict) else {}
    side_density = red_stats.get("side_density") if isinstance(red_stats.get("side_density"), dict) else {}

    yolo_items = _extract_yolo_items(bm)
    has_yolo = len(yolo_items) > 0
    z5_xy = _get_point_xy(points, "Z5") or (640.0, 327.0)

    th_items = [d for d in yolo_items if d["class"] == "town_hall"]
    eagle_items = [d for d in yolo_items if d["class"] == "eagle"]
    mono_items = [d for d in yolo_items if d["class"] == "monolith"]
    ad_items = [d for d in yolo_items if d["class"] == "air_defense"]
    swp_items = [d for d in yolo_items if d["class"] == "air_sweeper"]

    scores = {}
    for side in _SIDES_ORDER:
        pids = SIDE_POINTS[side]
        mid_x, mid_y = _side_core_midpoint(points, side)

        # 1. Outer spawn safety (penalize tight & blocked sides strongly)
        safety_pts = 0.0
        for pid in pids:
            st = str(point_safety.get(pid, "safe") or "safe").strip().lower()
            if st == "safe":
                safety_pts += 1.0
            elif st == "tight":
                safety_pts += 0.35
            else:  # blocked
                safety_pts -= 0.6
        score = safety_pts * 8.0

        # 2. Proximity to Town Hall, Eagle Artillery, and Monolith
        if th_items:
            d_th = min(math.hypot(d["xy"][0] - mid_x, d["xy"][1] - mid_y) for d in th_items)
            score += max(0.0, 1.0 - d_th / 780.0) * 42.0
        if eagle_items:
            d_ea = min(math.hypot(d["xy"][0] - mid_x, d["xy"][1] - mid_y) for d in eagle_items)
            score += max(0.0, 1.0 - d_ea / 780.0) * 26.0
        if mono_items:
            d_mo = min(math.hypot(d["xy"][0] - mid_x, d["xy"][1] - mid_y) for d in mono_items)
            score += max(0.0, 1.0 - d_mo / 780.0) * 12.0

        # 3. Air Sweeper / Air Defense alignment (only for air armies)
        if is_air_army and has_yolo:
            # Penalize entries where an Air Sweeper sits directly ahead in the opening cone
            for swp in swp_items:
                sx, sy = swp["xy"]
                d_swp = math.hypot(sx - mid_x, sy - mid_y)
                perp, proj, _ = _ray_perp_and_proj(sx, sy, mid_x, mid_y, z5_xy[0], z5_xy[1])
                if d_swp <= 230.0 and proj > 0.0 and perp <= 120.0:
                    score -= 8.0
                elif d_swp <= 290.0 and proj > 0.0 and perp <= 95.0:
                    score -= 4.0

            # Reward sides with 1-2 accessible entry ADs (fast elimination under Tome/Haste)
            # while slightly penalizing leaving ADs far on the backend
            entry_ad_bonus = 0.0
            for ad in ad_items:
                ax, ay = ad["xy"]
                d_ad = math.hypot(ax - mid_x, ay - mid_y)
                if d_ad <= 290.0:
                    entry_ad_bonus += 4.0
                elif d_ad >= 520.0:
                    score -= 1.5
            score += min(8.0, entry_ad_bonus)

        # 4. Building density tie-breaker (primary differentiator when YOLO is absent)
        try:
            dens = float(side_density.get(side, 0.0) or 0.0)
        except (ValueError, TypeError):
            dens = 0.0
        dens_weight = 8.0 if has_yolo else 30.0
        score += dens * dens_weight

        # Mild HUD-clearance tie-break for upper sides (NW/NE sit clear of bottom troop bar)
        if side in ("NW", "NE"):
            score += 1.0 if has_yolo else 1.5

        scores[side] = round(score, 2)

    best_side = max(_SIDES_ORDER, key=lambda s: (scores[s], -_SIDES_ORDER.index(s)))
    best_pts = SIDE_POINTS[best_side]
    return {
        "best_side": best_side,
        "scores": scores,
        "funnel_corners": [best_pts[0], best_pts[3]],
        "core_line": [best_pts[1], best_pts[2]],
    }


def compute_siege_entry(base_map, attack_side=None) -> dict:
    """Select the optimal outer `P1..P16` Siege entry aligned through high-priority defenses to TH/Z5.

    Prefers points on `attack_side` (when specified) and `"safe"` outer points, then maximizes
    high-priority YOLO defenses intersected along the ray to Town Hall (or `Z5` fallback),
    breaking ties by shorter flight distance.

    Returns:
      `{"entry_point": str, "target_marker": str, "dist_px": float, "est_pop_t": float}`
    """
    bm = base_map if isinstance(base_map, dict) else {}
    points = bm.get("points") if isinstance(bm.get("points"), dict) else {}
    red_stats = bm.get("red_area_stats") if isinstance(bm.get("red_area_stats"), dict) else {}
    point_safety = red_stats.get("point_safety") if isinstance(red_stats.get("point_safety"), dict) else {}

    yolo_items = _extract_yolo_items(bm)

    # Target: YOLO Town Hall if detected, else Z5 core fallback
    th_det = next((d for d in yolo_items if d["class"] == "town_hall"), None)
    if th_det is not None:
        target_marker = th_det["marker"] or th_det["zone"] or "Z5"
        tx, ty = th_det["xy"]
    else:
        target_marker = "Z5"
        tx, ty = _get_point_xy(points, "Z5") or (640.0, 327.0)

    # Candidate outer points: prefer attack_side when provided
    if attack_side in SIDE_POINTS:
        candidates = list(SIDE_POINTS[attack_side])
    else:
        candidates = list(OUTER_POINT_IDS)
    valid_cands = [pid for pid in candidates if _get_point_xy(points, pid) is not None]
    if not valid_cands:
        valid_cands = [pid for pid in OUTER_POINT_IDS if _get_point_xy(points, pid) is not None]
    if not valid_cands:
        fallback_pt = SIDE_POINTS[attack_side][1] if attack_side in SIDE_POINTS else "P2"
        return {
            "entry_point": fallback_pt,
            "target_marker": target_marker,
            "dist_px": 250.0,
            "est_pop_t": 8.0,
        }

    lane_defenses = [
        d
        for d in yolo_items
        if (d["priority"] >= 55 or d["class"] in _HIGH_PRIORITY_LANE_CLASSES)
        and d["marker"] != target_marker
        and d["class"] != "town_hall"
    ]

    def _safety_tier(pid: str) -> int:
        st = str(point_safety.get(pid, "safe") or "safe").strip().lower()
        if st == "safe":
            return 2
        if st == "tight":
            return 1
        return 0

    best_entry = valid_cands[0]
    best_dist = 250.0
    best_key = None

    for pid in valid_cands:
        px, py = _get_point_xy(points, pid)
        dist_px = math.hypot(tx - px, ty - py)
        hit_count = 0
        hit_prio_sum = 0
        for det in lane_defenses:
            dx, dy = det["xy"]
            perp, proj, _ = _ray_perp_and_proj(dx, dy, px, py, tx, ty)
            if perp <= 60.0 and 0.0 <= proj <= dist_px + 30.0:
                hit_count += 1
                hit_prio_sum += det["priority"]

        cand_key = (
            _safety_tier(pid),
            hit_count,
            hit_prio_sum,
            -dist_px,
        )
        if best_key is None or cand_key > best_key:
            best_key = cand_key
            best_entry = pid
            best_dist = dist_px

    # Blimp typically deploys ~3.5s behind core line and travels ~55px/s in canonical 1280x720
    est_pop_t = round(max(6.5, min(18.0, 3.5 + best_dist / 55.0)), 1)
    return {
        "entry_point": best_entry,
        "target_marker": target_marker,
        "dist_px": round(best_dist, 1),
        "est_pop_t": est_pop_t,
    }


def _find_maximal_cliques(adj: dict) -> list:
    """Bron-Kerbosch maximal clique finder for small defense graphs (n <= 15)."""
    cliques = []

    def _bk(r: set, p: set, x: set):
        if not p and not x:
            if len(r) >= 2:
                cliques.append(sorted(r))
            return
        pivot = max(p | x, key=lambda u: len(adj[u] & p))
        for v in list(p - adj[pivot]):
            _bk(r | {v}, p & adj[v], x & adj[v])
            p.remove(v)
            x.add(v)

    _bk(set(), set(adj.keys()), set())
    return cliques


def find_zap_clusters(base_map, max_radius_px: float = 95.0) -> list:
    """Find clusters of 2+ high-value YOLO defenses hit simultaneously by 1 Lightning drop.

    Inspects `air_defense`, `air_sweeper`, `inferno`, `scattershot`, `monolith`, `eagle`,
    and `spell_tower` detections in canonical 1280x720 coordinates.

    Returns list sorted descending by `value_score`:
      `[{"markers": [...], "classes": [...], "center": (cx, cy), "nearest_zone": "Z4", "value_score": int}]`
    """
    bm = base_map if isinstance(base_map, dict) else {}
    points = bm.get("points") if isinstance(bm.get("points"), dict) else {}
    max_r = max(1.0, float(max_radius_px))

    targets = [
        d for d in _extract_yolo_items(bm) if d["class"] in _ZAP_PRIORITY
    ]
    n = len(targets)
    if n < 2:
        return []

    adj = {i: set() for i in range(n)}
    for i in range(n):
        x1, y1 = targets[i]["xy"]
        for j in range(i + 1, n):
            x2, y2 = targets[j]["xy"]
            if math.hypot(x2 - x1, y2 - y1) <= max_r:
                adj[i].add(j)
                adj[j].add(i)

    cliques = _find_maximal_cliques(adj)
    clusters = []
    seen_sets = set()

    for idxs in cliques:
        members = [targets[i] for i in idxs]
        cx = sum(m["xy"][0] for m in members) / float(len(members))
        cy = sum(m["xy"][1] for m in members) / float(len(members))
        # Ensure 1 Lightning center reaches every member comfortably
        if any(math.hypot(m["xy"][0] - cx, m["xy"][1] - cy) > max_r * 0.65 for m in members):
            continue

        members.sort(
            key=lambda m: (
                int(m["marker"][1:]) if m["marker"].startswith("D") and m["marker"][1:].isdigit() else 999,
                m["marker"],
                m["class"],
            )
        )
        markers = [m["marker"] or m["zone"] for m in members]
        key = tuple(markers)
        if key in seen_sets:
            continue
        seen_sets.add(key)

        classes = [m["class"] for m in members]
        base_val = sum(_ZAP_PRIORITY.get(c, 70) for c in classes)
        # Bonus for high-leverage air Zap combos (2x AD or AD + Air Sweeper)
        ad_cnt = classes.count("air_defense")
        swp_cnt = classes.count("air_sweeper")
        combo_bonus = 0
        if ad_cnt >= 2:
            combo_bonus += 20
        elif ad_cnt >= 1 and swp_cnt >= 1:
            combo_bonus += 15
        value_score = int(base_val + combo_bonus)

        icx, icy = int(round(cx)), int(round(cy))
        clusters.append(
            {
                "markers": markers,
                "classes": classes,
                "center": (icx, icy),
                "nearest_zone": _nearest_zone(float(icx), float(icy), points),
                "value_score": value_score,
            }
        )

    clusters.sort(key=lambda c: (-c["value_score"], -len(c["markers"]), c["markers"]))
    return clusters


def find_giant_arrow_line(base_map):
    """Find the best outer `P1..P16` spawn for an Archer Queen Giant Arrow sniper shot.

    Tests every outer point aiming through `Z5` (and toward the opposite diamond edge)
    and finds the straight line passing within `55px` of the MOST YOLO `air_defense`,
    `air_sweeper`, `inferno`, and `scattershot` targets.

    Returns:
      `{"spawn_point": str, "hits": [...], "hit_classes": [...], "hit_count": int}`
      or `None` if `< 2` eligible YOLO targets exist (or no line hits >= 2 targets).
    """
    bm = base_map if isinstance(base_map, dict) else {}
    points = bm.get("points") if isinstance(bm.get("points"), dict) else {}
    red_stats = bm.get("red_area_stats") if isinstance(bm.get("red_area_stats"), dict) else {}
    point_safety = red_stats.get("point_safety") if isinstance(red_stats.get("point_safety"), dict) else {}

    targets = [
        d for d in _extract_yolo_items(bm) if d["class"] in _GIANT_ARROW_CLASSES
    ]
    if len(targets) < 2:
        return None

    z5_xy = _get_point_xy(points, "Z5") or (640.0, 327.0)
    num_outer = len(OUTER_POINT_IDS)

    def _safety_rank(pid: str) -> int:
        st = str(point_safety.get(pid, "safe") or "safe").strip().lower()
        if st == "safe":
            return 2
        if st == "tight":
            return 1
        return 0

    best_result = None
    best_rank = None

    for idx, pid in enumerate(OUTER_POINT_IDS):
        start_xy = _get_point_xy(points, pid)
        if start_xy is None:
            continue
        px, py = start_xy

        aim_targets = [z5_xy]
        opp_pid = OUTER_POINT_IDS[(idx + num_outer // 2) % num_outer]
        opp_xy = _get_point_xy(points, opp_pid)
        if opp_xy is not None:
            aim_targets.append(opp_xy)

        for aim_idx, (ax, ay) in enumerate(aim_targets):
            ray_hits = []
            for det in targets:
                dx, dy = det["xy"]
                perp, proj, _ = _ray_perp_and_proj(dx, dy, px, py, ax, ay)
                if proj > 0.0 and perp <= 55.0:
                    ray_hits.append((proj, perp, det))

            if len(ray_hits) < 2:
                continue

            ray_hits.sort(key=lambda item: item[0])
            hit_dets = [item[2] for item in ray_hits]
            air_cnt = sum(1 for d in hit_dets if d["class"] in ("air_defense", "air_sweeper"))
            prio_sum = sum(d["priority"] for d in hit_dets)
            avg_perp = sum(item[1] for item in ray_hits) / float(len(ray_hits))
            prefer_z5 = 1 if aim_idx == 0 else 0

            rank = (
                len(hit_dets),
                air_cnt,
                prio_sum,
                _safety_rank(pid),
                prefer_z5,
                -avg_perp,
            )
            if best_rank is None or rank > best_rank:
                best_rank = rank
                best_result = {
                    "spawn_point": pid,
                    "hits": [d["marker"] or d["zone"] for d in hit_dets],
                    "hit_classes": [d["class"] for d in hit_dets],
                    "hit_count": len(hit_dets),
                }

    return best_result


def estimate_defense_arrival_times(
    base_map,
    attack_side: str,
    main_troop_t: float = 2.5,
    speed_px_per_sec: float = 44.0,
) -> list:
    """Estimate main-army arrival time (`est_arrival_t`) from `attack_side` to each pinned `D1..Dn`.

    Computes Euclidean distance in canonical 1280x720 space from the midpoint of
    `SIDE_POINTS[attack_side]`'s middle points to each pinned YOLO defense (`marker` set).

    Returns sorted list by `est_arrival_t`:
      `[{"marker": "D5", "class": "air_defense", "zone": "Z4", "dist_px": 180.0, "est_arrival_t": 6.6}, ...]`
    """
    bm = base_map if isinstance(base_map, dict) else {}
    points = bm.get("points") if isinstance(bm.get("points"), dict) else {}
    side = attack_side if attack_side in SIDE_POINTS else "NW"
    mx, my = _side_core_midpoint(points, side)

    speed = max(1.0, float(speed_px_per_sec))
    base_t = float(main_troop_t)

    pinned = [d for d in _extract_yolo_items(bm) if d["marker"]]
    results = []
    for det in pinned:
        dx, dy = det["xy"]
        dist_px = round(math.hypot(dx - mx, dy - my), 1)
        est_t = round(base_t + dist_px / speed, 1)
        results.append(
            {
                "marker": det["marker"],
                "class": det["class"],
                "zone": det["zone"],
                "dist_px": dist_px,
                "est_arrival_t": est_t,
            }
        )

    results.sort(key=lambda item: (item["est_arrival_t"], item["dist_px"], item["marker"]))
    return results


_HEAVY_STRUCTURE_CLASSES = frozenset(
    {
        "town_hall",
        "monolith",
        "inferno",
        "scattershot",
        "eagle",
        "xbow",
        "air_defense",
        "spell_tower",
        "firespitter",
        "multi_archer_tower",
        "ricochet_cannon",
        "multi_gear_tower",
    }
)

_GIGA_TH_SIGNATURE_CLASSES = frozenset(
    {
        "scattershot",
        "monolith",
        "spell_tower",
        "ricochet_cannon",
        "multi_archer_tower",
        "firespitter",
        "multi_gear_tower",
        "eagle",
        "inferno",
    }
)

_LAYOUT_LABELS = {
    "compact_core": "Compact Core",
    "ring_or_teaser": "Ring/Spread",
    "asymmetric_heavy": "Asymmetric Heavy",
    "balanced_box": "Balanced Box",
    "standard": "Standard",
}


def analyze_base_structure(base_map, is_air_army: bool = True, side_analysis=None) -> dict:
    """Deterministic Pro War-Caller Structural Base Reader (< 1ms pure math).

    Reads YOLO defense geometry + base center to classify:
      - `base_layout`: compact_core | ring_or_teaser | asymmetric_heavy | balanced_box | standard
      - `th_position`: center_core | offset_edge | unknown
      - `th_side`: closest outer side (`NW`/`NE`/`SE`/`SW`) to Town Hall
      - `th_bomb_risk`: True when TH12+ Giga Inferno / Giga Bomb threat is present
      - `quadrant_weights`: weighted DPS threat score per quadrant (`NW`/`NE`/`SE`/`SW`)
      - `heavy_side` / `weak_side`: highest & lowest weighted DPS quadrants
      - `funnel_qty_rec` / `funnel_delay_rec`: adaptive funnel sizing to prevent circling
      - `tactical_call`: concise TrophyCoach-style named battle call
    """
    bm = base_map if isinstance(base_map, dict) else {}
    points = bm.get("points") if isinstance(bm.get("points"), dict) else {}
    sa = side_analysis if isinstance(side_analysis, dict) else score_attack_sides(bm, is_air_army=is_air_army)
    best_side = sa.get("best_side", "NW")

    yolo_items = _extract_yolo_items(bm)
    z5_xy = _get_point_xy(points, "Z5") or (640.0, 327.0)
    side_mids = {s: _side_core_midpoint(points, s) for s in _SIDES_ORDER}

    def _nearest_side(xy):
        return min(
            _SIDES_ORDER,
            key=lambda s: math.hypot(xy[0] - side_mids[s][0], xy[1] - side_mids[s][1]),
        )

    th_det = next((d for d in yolo_items if d["class"] == "town_hall"), None)
    th_position = "unknown"
    th_side = best_side
    th_zone = ""
    if th_det is not None:
        d_th_center = math.hypot(th_det["xy"][0] - z5_xy[0], th_det["xy"][1] - z5_xy[1])
        th_position = "center_core" if d_th_center < 135.0 else "offset_edge"
        th_side = _nearest_side(th_det["xy"])
        th_zone = th_det.get("zone") or "Z5"

    th_bomb_risk = bool(
        th_det is not None
        and any(d["class"] in _GIGA_TH_SIGNATURE_CLASSES for d in yolo_items)
    )

    heavy = [d for d in yolo_items if d["class"] in _HEAVY_STRUCTURE_CLASSES]
    quad_weights = {s: 0.0 for s in _SIDES_ORDER}
    quad_counts = {s: 0 for s in _SIDES_ORDER}
    for det in heavy:
        q_side = _nearest_side(det["xy"])
        w = max(40.0, float(det.get("priority", 60))) / 100.0
        quad_weights[q_side] = round(quad_weights[q_side] + w, 2)
        quad_counts[q_side] += 1

    total_w = sum(quad_weights.values())
    heavy_side = max(_SIDES_ORDER, key=lambda s: (quad_weights[s], -_SIDES_ORDER.index(s)))
    weak_side = min(_SIDES_ORDER, key=lambda s: (quad_weights[s], _SIDES_ORDER.index(s)))

    mean_spread_px = 0.0
    compact_ratio = 0.0
    if len(heavy) >= 3:
        cx = sum(d["xy"][0] for d in heavy) / len(heavy)
        cy = sum(d["xy"][1] for d in heavy) / len(heavy)
        dists = [math.hypot(d["xy"][0] - cx, d["xy"][1] - cy) for d in heavy]
        mean_spread_px = round(sum(dists) / len(dists), 1)
        compact_ratio = round(sum(1 for dv in dists if dv <= 205.0) / len(dists), 2)
        max_quad_share = (quad_weights[heavy_side] / total_w) if total_w > 0.0 else 0.0
        if max_quad_share >= 0.45:
            base_layout = "asymmetric_heavy"
        elif compact_ratio >= 0.55 and mean_spread_px <= 195.0:
            base_layout = "compact_core"
        elif mean_spread_px >= 210.0 or compact_ratio <= 0.38:
            base_layout = "ring_or_teaser"
        else:
            base_layout = "balanced_box"
    else:
        base_layout = "standard"

    if base_layout == "ring_or_teaser":
        funnel_qty_rec = 4
        funnel_delay_rec = 2.8
        funnel_advice = (
            "Wide ring/spread layout: use 3-4 funnel troops on corners first so main army enters core"
        )
    elif base_layout == "compact_core":
        funnel_qty_rec = 3
        funnel_delay_rec = 2.4
        funnel_advice = (
            "Compact core: tight funnel then direct core push with Rage/Haste + Warden Tome"
        )
    elif base_layout == "asymmetric_heavy":
        funnel_qty_rec = 3
        funnel_delay_rec = 2.5
        funnel_advice = (
            f"Heavy cluster on {heavy_side}: push {best_side} cleanly and hold Warden Tome for core burst"
        )
    else:
        funnel_qty_rec = 3
        funnel_delay_rec = 2.5
        funnel_advice = "Balanced layout: corner funnel then straight core line sweep"

    layout_lbl = _LAYOUT_LABELS.get(base_layout, "Standard")
    mode_lbl = "Air" if is_air_army else "Ground"
    if th_position == "center_core":
        th_desc = f"Center {th_zone or 'Z5'}"
    elif th_position == "offset_edge":
        th_desc = f"Offset {th_side}/{th_zone or '?'}"
    else:
        th_desc = "Unspotted"
    tactical_call = (
        f"{best_side} {layout_lbl} {mode_lbl} Push "
        f"(TH: {th_desc}, heavy={heavy_side}, weak={weak_side})"
    )

    return {
        "base_layout": base_layout,
        "layout_label": layout_lbl,
        "th_position": th_position,
        "th_side": th_side,
        "th_zone": th_zone,
        "th_bomb_risk": th_bomb_risk,
        "quadrant_weights": quad_weights,
        "quadrant_counts": quad_counts,
        "heavy_side": heavy_side,
        "weak_side": weak_side,
        "mean_spread_px": mean_spread_px,
        "compact_ratio": compact_ratio,
        "funnel_qty_rec": funnel_qty_rec,
        "funnel_delay_rec": funnel_delay_rec,
        "funnel_advice": funnel_advice,
        "tactical_call": tactical_call,
    }


def build_pro_geometry_report(base_map, slots=None, slot_limit=None) -> dict:
    """Run all 6 deterministic geometry & structural analyzers and return one structured report dict."""
    is_air = _infer_is_air_army(slots, slot_limit=slot_limit)
    side_analysis = score_attack_sides(base_map, is_air_army=is_air)
    best_side = side_analysis["best_side"]
    structure = analyze_base_structure(base_map, is_air_army=is_air, side_analysis=side_analysis)
    siege_entry = compute_siege_entry(base_map, attack_side=best_side)
    zap_clusters = find_zap_clusters(base_map)
    giant_arrow = find_giant_arrow_line(base_map)
    arrival_times = estimate_defense_arrival_times(base_map, best_side)

    return {
        "is_air_army": is_air,
        "best_side": best_side,
        "side_analysis": side_analysis,
        "structure": structure,
        "siege_entry": siege_entry,
        "zap_clusters": zap_clusters,
        "giant_arrow": giant_arrow,
        "arrival_times": arrival_times,
    }


def format_geometry_advisor_prompt(base_map, slots=None, slot_limit=None) -> str:
    """Format `build_pro_geometry_report()` into a compact 4-6 line Vision LLM prompt block."""
    report = build_pro_geometry_report(base_map, slots=slots, slot_limit=slot_limit)
    sa = report["side_analysis"]
    st = report["structure"]
    best_side = sa["best_side"]
    sc = sa["scores"]
    scores_str = " ".join(f"{s}={sc[s]:.1f}" for s in _SIDES_ORDER)
    funnel_str = ",".join(sa["funnel_corners"])
    core_str = ",".join(sa["core_line"])

    se = report["siege_entry"]
    th_tag = f"{st['th_position']}({st['th_side']})" if st["th_position"] != "unknown" else "unspotted"
    bomb_tag = "YES(hold Tome)" if st["th_bomb_risk"] else "low"
    lines = [
        "PRO GEOMETRY & TIMING ADVISOR:",
        f"- Best Side: {best_side} ({scores_str}) | Funnel: {funnel_str} ({st['funnel_qty_rec']}x, {st['funnel_delay_rec']:.1f}s) | Core: {core_str}",
        f"- Structure: {st['layout_label']} | TH: {th_tag} | GigaBomb: {bomb_tag} | Heavy={st['heavy_side']} Weak={st['weak_side']}",
        f"- Siege Lane: {se['entry_point']} -> {se['target_marker']} ({se['dist_px']:.0f}px, est_pop_t={se['est_pop_t']:.1f}s)",
    ]

    zaps = report["zap_clusters"]
    ga = report["giant_arrow"]
    sniper_parts = []
    if zaps:
        zap_str = "; ".join(
            f"{'+'.join(z['markers'])}({'+'.join(z['classes'])}@{z['nearest_zone']}, val={z['value_score']})"
            for z in zaps[:2]
        )
        sniper_parts.append(f"Zap Multi-Value: {zap_str}")
    if ga is not None:
        hit_desc = ", ".join(f"{m}({c})" for m, c in zip(ga["hits"], ga["hit_classes"]))
        sniper_parts.append(f"Giant Arrow: {ga['spawn_point']} -> {ga['hit_count']}x [{hit_desc}]")
    if sniper_parts:
        lines.append(f"- {' | '.join(sniper_parts)}")

    arrivals = report["arrival_times"]
    if arrivals:
        eta_parts = [
            f"{a['marker']}({a['class']}@{a['zone']})~{a['est_arrival_t']:.1f}s"
            for a in arrivals[:6]
        ]
        lines.append(f"- Defense ETA ({best_side}): {', '.join(eta_parts)}")

    return "\n".join(lines)
