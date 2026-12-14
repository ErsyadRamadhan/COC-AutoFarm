"""Structured Clash of Clans Tactical Brain & Playbooks for COC Auto Farm v3.

Provides authoritative, compact tactical rules for:
  - 14 high-priority defenses and their counters (`DEFENSE_PLAYBOOK`)
  - 33 pro troop roles (incl. Super Troops), deploy styles, and synergies (`TROOP_PLAYBOOK`)
  - Pro army archetypes and automatic archetype detector (`ARMY_ARCHETYPES`, `detect_army_archetype`)
  - 17 spell mechanics, timing, targeting, stacking, and visual bottle cues (`SPELL_PLAYBOOK`, `SPELL_VISUAL_CUES`)
  - Hero roles, spawn placements, and ability timing (`HERO_PLAYBOOK`)
  - 22 meta Hero Equipments with active/passive timing (`EQUIPMENT_PLAYBOOK`)
  - 7 Siege machines alignment and manual `siege_pop` timing (`SIEGE_PLAYBOOK`)
  - Unified encyclopedia lookup (`get_item_knowledge`) & spell behavior classification (`classify_spell_behavior`)
  - Dynamic army-filtered prompt brief builder (`build_army_tactical_brief`)
"""
import re

DEFENSE_PLAYBOOK = {
    "Town Hall": {
        "threat": "Giga Inferno/Tesla multi-beam + lethal death Poison/Giga Bomb (TH14+).",
        "consequence": "Melts clustered troops and slows/kills core push after TH falls.",
        "counter": "Warden Eternal Tome as TH falls, Totem/Ice Block TB in core, or Freeze TH.",
    },
    "Monolith": {
        "threat": "Percentage max-HP single-target shredder.",
        "consequence": "Deletes high-HP Heroes, Dragons, Yetis, and Root Riders in seconds.",
        "counter": "Totem TB directly on Monolith, Freeze every 4.5s, Overgrowth isolate, or Rage/Tome burst.",
    },
    "Air Sweeper": {
        "threat": "Directional knockback cone stalling air armies.",
        "consequence": "Pushes Dragons/Balloons back into Air Defenses and wastes spell duration.",
        "counter": "Attack behind/perpendicular to cone, Giant Arrow snipe, or Zap t=0.0s.",
    },
    "Air Defense": {
        "threat": "Extreme single-target anti-air DPS.",
        "consequence": "Rapidly eliminates Dragons, Balloons, E-Drags, and Battle Blimps.",
        "counter": "Zap t=0.0s, Giant Arrow snipe, Totem TB soak, or Haste/Rage blitz.",
    },
    "Inferno Tower": {
        "threat": "Single ramps exponentially; Multi hits 5-6 units.",
        "consequence": "Single melts tanks/heroes; Multi shreds Balloons, Bats, and swarms.",
        "counter": "Totem TB reset or Freeze Single every 4.5s; Heal/Ice Block/Tome through Multi.",
    },
    "Scattershot": {
        "threat": "Heavy long-range cone splash damage.",
        "consequence": "Wipes clumped air/ground packs and deletes support troops.",
        "counter": "Totem TB soak, Freeze on approach, Warden Tome/Ice Block core, or RC snipe.",
    },
    "Eagle Artillery": {
        "threat": "Global 3-shell splash barrage after ~200 housing deployed.",
        "consequence": "Punishes slow attacks and hammers grouped core pushes across map.",
        "counter": "Rush Eagle side early or cover opening volleys with Tome.",
    },
    "Spell Tower": {
        "threat": "Triggered Poison, Rage, or Invisibility zone.",
        "consequence": "Rage doubles DPS; Poison cripples core; Invis breaks targeting.",
        "counter": "Freeze/Overgrowth delay, Giant Arrow pre-trigger, or Tome through.",
    },
    "Clan Castle": {
        "threat": "Defending CC troops emerge inside trigger radius.",
        "consequence": "Super Minions/Headhunters/Ice Golems stall or wipe Heroes and core.",
        "counter": "Drop Poison on defending CC at t=8-13s once engaged.",
    },
    "Ricochet Cannon": {
        "threat": "Bouncing high-DPS ground shots hitting tanks + backline support.",
        "consequence": "Cleaves Wizards/Archers/Healers/Heroes behind frontline tanks.",
        "counter": "Freeze, Overgrowth isolate, or bypass with Air.",
    },
    "Multi-Archer Tower": {
        "threat": "3-beam sustained air & ground DPS.",
        "consequence": "Rapidly melts Balloons, Minions, Bats, and mid-HP Heroes.",
        "counter": "Freeze, Warden Tome, or Haste blitz.",
    },
    "Firespitter": {
        "threat": "Directional high-DPS fire cone shredding air & ground.",
        "consequence": "Roasts core push if attacked head-on into cone.",
        "counter": "ALWAYS attack BEHIND its cone (like Air Sweeper), or Freeze/Overgrowth.",
    },
    "Multi-Gear Tower": {
        "threat": "Long-range/fast-attack merged defense with high sustained DPS.",
        "consequence": "Chips down Heroes, Dragons, and core tanks across wide range.",
        "counter": "Freeze on core lock or Rage/Tome burst.",
    },
    "Builder Hut": {
        "threat": "Repairs adjacent key defenses continuously while shooting.",
        "consequence": "Heals TH/Inferno/Monolith/AD back from near-death or ruins Zap math.",
        "counter": "Zap/Splash finish nearby buildings so Hut cannot repair them.",
    },
}

SPELL_VISUAL_CUES = (
    "SPELL BOTTLE VISUAL CUES (Image 2): "
    "Haste=bright hot-PINK w/ horizontal speed lines (lv1-6); "
    "Rage=deep PURPLE w/ lightning/aura (lv1-6); "
    "Freeze=pale ICY BLUE/CYAN (lv1-7); "
    "Lightning=bright ELECTRIC CYAN-BLUE bolt; "
    "Heal=bright GOLDEN YELLOW; "
    "Jump=neon EMERALD GREEN; "
    "Poison=glowing ORANGE/RED skull-fumes; "
    "Earthquake=BROWN/DARK-ROCK cracked; "
    "Overgrowth=forest GREEN thorny-roots; "
    "Invisibility=pale WHITE/ICE-CYAN mist; "
    "Clone=light SKY-BLUE double-bubble; "
    "Recall=VIOLET-BLUE swirling portal; "
    "Revive=glowing PINK/GOLD heart-halo; "
    "Ice Block=frosted DARK-BLUE ice-cube (TB inner shield); "
    "Totem=slender SLATE-GREY cosmic rock vial w/ stone pebbles (TB inner tank)."
)

SPELL_PLAYBOOK = {
    "Lightning": {
        "behavior": "stackable",
        "visual": "bright ELECTRIC CYAN-BLUE bolt bottle",
        "function": "Instant burst damage + brief stun in a tight radius.",
        "timing": "t=0.0s BEFORE deploying troops so Air Defenses/Sweepers fall immediately.",
        "target": "Air Defense + adjacent Air Sweeper/Inferno/Scattershot zone (Z1..Z9/D1..Dn).",
        "stacking": "STACKABLE: stack exact qty needed on 1 target (typically 3-4 per AD).",
    },
    "Earthquake": {
        "behavior": "stackable",
        "visual": "BROWN/DARK-ROCK cracked bottle",
        "function": "Percentage HP damage to buildings and destroys walls (4x EQ opens walls).",
        "timing": "t=0.0s paired with Lightning (ZapQuake) or Fireball, or before ground entry.",
        "target": "Core walls/TH/Inferno cluster zone (Z1..Z9/D1..Dn).",
        "stacking": "STACKABLE: may stack on 1 zone to open compartments or finish ZapQuake.",
    },
    "Haste": {
        "behavior": "spread_wave",
        "visual": "bright hot-PINK bottle with horizontal speed lines (lv1-6)",
        "function": "Major movement speed boost (no damage boost) for Balloons/Dragons.",
        "timing": "Staggered waves t=4.5s..14.0s along the troop flight path.",
        "target": "Entry zone -> core Z5 -> backend Air Defense zones (Z1..Z9).",
        "stacking": "SPREAD_WAVE: NEVER stack >2 on 1 zone; split into progressive waves across distinct zones.",
    },
    "Rage": {
        "behavior": "spread_wave",
        "visual": "deep PURPLE bottle with lightning/aura (lv1-6)",
        "function": "Massive damage and speed boost in medium radius.",
        "timing": "t=5.0s..15.0s ahead of core push, Blimp drop, or TH engagement.",
        "target": "Leading edge of core push (entry -> Z5 core -> TH/Monolith) (Z1..Z9).",
        "stacking": "SPREAD_WAVE: do not stack on 1 zone; space waves along troop path.",
    },
    "Freeze": {
        "behavior": "stagger_single",
        "visual": "pale ICY BLUE/CYAN bottle (lv1-7)",
        "function": "Disables defenses and defending CC/Heroes for ~4.5-5.5s.",
        "timing": "t=6.0s+ staggered ~4.5s apart as troops engage Single Inferno/Monolith/TH/Scattershot.",
        "target": "Highest-DPS threat zone (Monolith, Single Inferno, TH, Scattershot) (Z1..Z9/D1..Dn).",
        "stacking": "STAGGER_SINGLE: ALWAYS qty=1 per step spaced 4.5s apart (never stack >=2 at once).",
    },
    "Overgrowth": {
        "behavior": "stagger_single",
        "visual": "forest GREEN thorny-roots bottle",
        "function": "Roots and makes defenses invisible/inactive for ~25s to isolate heavy flank defenses and shape troop pathing.",
        "timing": "t=3.0s..8.0s to cut off a heavy flank or isolate Monolith/Spell Tower/Firespitter while shaping pathing.",
        "target": "Flank defense cluster or Monolith/Spell Tower zone (Z1..Z9/D1..Dn); NEVER block your own intended core path unintentionally.",
        "stacking": "STAGGER_SINGLE: ALWAYS qty=1 per step; never double-drop on the same zone.",
    },
    "Invisibility": {
        "behavior": "stagger_single",
        "visual": "pale WHITE/ICE-CYAN mist bottle",
        "function": "Hides friendly troops (and nearby buildings if misplaced) for ~4.0-4.5s.",
        "timing": "Immediately upon Battle Blimp pop or RC walk, then chained every ~4.0-4.5s.",
        "target": "Blimp pop landing zone (Super Archer/Wizard) or Hero save zone (Z1..Z9).",
        "stacking": "STAGGER_SINGLE: ALWAYS qty=1 per step spaced ~4.0-4.5s apart.",
    },
    "Clone": {
        "behavior": "spread_wave",
        "visual": "light SKY-BLUE double-bubble bottle",
        "function": "Duplicates troops (Balloons/Super Archers/Yetis) exiting Blimp or entering core.",
        "timing": "Right when Battle Blimp pops (t=6.0s..10.0s) over TH/core.",
        "target": "Blimp pop zone / TH core (Z1..Z9).",
        "stacking": "SPREAD_WAVE: place 1-2 overlapping slightly around Blimp drop, avoid dumping >=3 on 1 pixel.",
    },
    "Heal": {
        "behavior": "spread_wave",
        "visual": "bright GOLDEN YELLOW bottle",
        "function": "Sustained AoE healing over time (reduced by Inferno/TH Poison).",
        "timing": "t=6.0s..16.0s when troops hit Giant Bombs, Multi-Infernos, or Scattershots.",
        "target": "Active troop path through splash zones (Z1..Z9).",
        "stacking": "SPREAD_WAVE: spread along push path; never stack >=3 on 1 zone.",
    },
    "Poison": {
        "behavior": "stagger_single",
        "visual": "glowing ORANGE/RED skull-fumes bottle",
        "function": "Slows attack/movement speed and damages enemy CC troops, Heroes, and Skeletons.",
        "timing": "t=8.0s..13.0s once enemy CC troops or enemy Heroes engage your push.",
        "target": "Zone where enemy CC/Heroes meet your core (Z1..Z9).",
        "stacking": "STAGGER_SINGLE: ALWAYS qty=1 per step spaced >=4.5s apart.",
    },
    "Skeleton": {
        "behavior": "stagger_single",
        "visual": "dark grey/purple bone-skull bottle",
        "function": "Spawns distraction skeletons to soak Single Inferno, Monolith, or X-Bow fire.",
        "timing": "t=6.0s..12.0s as main army/Heroes approach Single Inferno or Monolith.",
        "target": "Monolith or Single Inferno zone (Z1..Z9/D1..Dn).",
        "stacking": "STAGGER_SINGLE: ALWAYS qty=1 per step spaced ~4.5s apart.",
    },
    "Bat": {
        "behavior": "spread_wave",
        "visual": "dark navy/purple bat-wing bottle",
        "function": "Spawns fast air bat swarms that overwhelm single-target defenses.",
        "timing": "Late-mid battle (t=12.0s..20.0s) after splash defenses (Wizard Tower/Multi/Scatter) are distracted or down.",
        "target": "Backend single-target defense zone (Z1..Z9).",
        "stacking": "SPREAD_WAVE: deploy in controlled wave(s) on backend, pair with Freeze on Wizard Towers.",
    },
    "Jump": {
        "behavior": "stagger_single",
        "visual": "neon EMERALD GREEN bottle",
        "function": "Allows ground troops and Heroes to leap over wall compartments for 40-80s.",
        "timing": "t=4.5s..10.0s ahead of ground push to connect entry straight into core/TH.",
        "target": "Key wall junction between entry and TH core (Z1..Z9).",
        "stacking": "STAGGER_SINGLE: ALWAYS qty=1 per step spaced >=4.5s across distinct wall junctions.",
    },
    "Recall": {
        "behavior": "stagger_single",
        "visual": "VIOLET-BLUE swirling portal bottle",
        "function": "Lifts damaged Hero/troops off the map to redeploy safely on another flank.",
        "timing": "Mid-battle (t=10.0s..20.0s) after Queen Charge/RC Walk clears a quadrant or faces lethal DPS.",
        "target": "Active Hero/pack zone to extract before redeploying on main push side (Z1..Z9).",
        "stacking": "STAGGER_SINGLE: ALWAYS qty=1 per step; never double-drop Recall.",
    },
    "Revive": {
        "behavior": "stagger_single",
        "visual": "glowing PINK/GOLD heart-halo bottle",
        "function": "Revives a fallen Hero at ~50% HP right where they fell.",
        "timing": "ONLY mid/late battle (t>=12.0s) AFTER a frontline Hero dies in core or flank.",
        "target": "Zone where fallen Hero (BK/AQ/RC/MP/GW) went down (Z1..Z9).",
        "stacking": "STAGGER_SINGLE: ALWAYS qty=1 per step spaced >=5.0s; NEVER drop early before a Hero falls.",
    },
    "Ice Block": {
        "behavior": "stagger_single",
        "visual": "frosted DARK-BLUE ice-cube bottle (1-housing Dark Spell)",
        "function": "Dark Spell: encases friendly troops/Heroes in protective ice absorbing massive burst damage (~86-90%+ reduction) as an inner Tank/Blocker (TB).",
        "timing": "t=7.0s..16.0s right before TH Giga Bomb, Monolith lock, Inferno, or Scattershot volley lands on advancing core.",
        "target": "MUST drop INSIDE directly ON TOP of advancing troops/Heroes in core under heavy burst (Z1..Z9/D1..Dn); NEVER outside on empty perimeter grass (P1..P16).",
        "stacking": "STAGGER_SINGLE: ALWAYS qty=1 per step spaced >=5.0s apart.",
    },
    "Totem": {
        "behavior": "stagger_single",
        "visual": "slender SLATE-GREY cosmic rock vial with stone pebbles (1-housing Elixir Spell)",
        "function": "Elixir Spell: drops a high-HP cosmic rock Totem that briefly stuns nearby buildings and forces nearby air+ground defenses to retarget onto the Totem as a Tank/Blocker (TB).",
        "timing": "t=5.0s..15.0s right ahead of or alongside advancing troops/Heroes entering heavy defense fire.",
        "target": "MUST drop INSIDE directly onto heavy defense clusters (Air Defense, Monolith, Inferno, Scattershot, Town Hall) (D1..Dn/Z1..Z9); NEVER outside on empty perimeter grass (P1..P16).",
        "stacking": "STAGGER_SINGLE: ALWAYS qty=1 per step spaced >=4.5s across distinct heavy defense clusters (never dump all Totems at once).",
    },
}

TROOP_PLAYBOOK = {
    "Dragon": {
        "role": "High-HP air core bruiser with cleave breath.",
        "deploy": "Funnel 2 corners (`corners`), then sweep main pack (`line`) behind Sweepers.",
        "synergy": "Pair with Loons for trap soak, Warden Tome over TH/Single, and Haste/Rage/Zap on ADs.",
    },
    "Electro Dragon": {
        "role": "Chain-lightning air crusher thriving on tight building spacing.",
        "deploy": "Wide `line` along dense outer buildings away from Air Sweeper cones.",
        "synergy": "Boost with Rage + Freeze on Sweepers/Single Infernos/Monolith; Loons trigger SAMs.",
    },
    "Balloon": {
        "role": "Defense-targeting air burst unit with heavy death damage.",
        "deploy": "Surgical packs or `line` immediately behind Lava Hounds/Dragons.",
        "synergy": "Accelerate with Haste/Rage; Freeze Multi-Infernos, Scattershots, and Wizard Towers.",
    },
    "Baby Dragon": {
        "role": "Enraged solo outer funnel clearer (must stay isolated from air units).",
        "deploy": "Single `corners` drop (1 per side) away from ADs to carve funnel.",
        "synergy": "Sets pathing for ground/air core; keep separated so Tantrum stays active.",
    },
    "Lava Hound": {
        "role": "Ultra-HP Air Defense tank splitting into cleanup Lava Pups.",
        "deploy": "Lead ahead of Balloons (`point`) angled straight into outer Air Defenses.",
        "synergy": "Soaks AD + Seeking Air Mines so Hasted Loons clear defenses cleanly.",
    },
    "Dragon Rider": {
        "role": "Defense-targeting air sniper diving deep into core defenses.",
        "deploy": "Deploy behind Dragons/Loons (`line`) aligned at AD/Inferno/Scattershot lane.",
        "synergy": "Cover with Warden Tome; Freeze Single Infernos and Monolith.",
    },
    "Minion": {
        "role": "Cheap fast air funnel and post-push cleanup swarm.",
        "deploy": "Drop on exposed outer trash (`point`/`line`) behind main air wave.",
        "synergy": "Prevents time fails in LavaLoon/Hydra; keep clear of Wizard Towers.",
    },
    "Yeti": {
        "role": "High-HP ground tank spawning defense-targeting Yetimites on damage.",
        "deploy": "Wide `line` after corner funnel with Log Launcher/Siege Barracks into core.",
        "synergy": "Thrives under Rage + Jump/EQ/Log Launcher; Yetimites snipe core splash.",
    },
    "Root Rider": {
        "role": "Defense-targeting ground tank that automatically smashes walls.",
        "deploy": "Funnel corners first, then drive in tight `line` ahead of Heroes & support.",
        "synergy": "Opens base for Valkyries/Heroes; pair with Overgrowth/Rage and Warden Tome.",
    },
    "Golem": {
        "role": "Massive-HP defense-targeting ground meatshield splitting into Golemites.",
        "deploy": "Drop 1-2 wide on `corners`/entry flanks first (`t=0.0s`) to absorb front DPS.",
        "synergy": "Shields Wizards, P.E.K.K.A, and Wall Breakers; Freeze Single Infernos/Monolith.",
    },
    "Ice Golem": {
        "role": "Compact tank that freezes nearby defenses and heroes on death.",
        "deploy": "Lead ahead of Heroes/Smash entry (`point`) to soak opening volley.",
        "synergy": "Death freeze stalls Scattershot/Monolith/CC while main pack enters.",
    },
    "Wizard": {
        "role": "High-DPS fragile ranged funnel and behind-tank damage dealer.",
        "deploy": "Spread behind Golems/P.E.K.K.A (`line`) once splash locks onto tanks.",
        "synergy": "Clears outer trash rapidly so P.E.K.K.A and Heroes path straight inside.",
    },
    "P.E.K.K.A": {
        "role": "Heavy-armor single-target ground juggernaut.",
        "deploy": "Send into breached entry after funnel (`point`/`line`) behind Golem/Log Launcher.",
        "synergy": "Drive core with Rage + Jump/Wall Breakers; Freeze Single Infernos/Monolith.",
    },
    "Wall Breaker": {
        "role": "Breaches outer wall layer for ground troops and Heroes.",
        "deploy": "Drop burst (`point`) right after tank absorbs Mortar/Wizard splash.",
        "synergy": "Opens entry compartment cleanly for GoWiPe and ground smash pushes.",
    },
    "Super Wall Breaker": {
        "role": "Guaranteed wall breach even on death via explosive bomb.",
        "deploy": "Drop 1 at a time (`point`) directly at entry wall behind a tank.",
        "synergy": "Reliably opens outer and inner wall layers for Queen/Smash without stalling.",
    },
    "Hog Rider": {
        "role": "Fast wall-jumping defense-targeting swarm unit.",
        "deploy": "Deploy in cohesive `line` or surgical packs along carved L-shaped path.",
        "synergy": "Pair with Heal over Giant Bombs/Scattershots and Warden Tome through TH.",
    },
    "Miner": {
        "role": "Burrowing all-target troop dodging fire between buildings while clearing trash.",
        "deploy": "Deploy slightly ahead of Hog Riders (`line`) along the same carved path.",
        "synergy": "Soaks traps/defenses for Hogs under shared Heal spells and Warden aura.",
    },
    "Bowler": {
        "role": "Double-bounce ranged troop shredding clustered core compartments.",
        "deploy": "Carve wide funnel first, then sweep behind Tanks/Log Launcher (`line`).",
        "synergy": "Melts core under Rage + Heal/Tome; shield from Scattershots and Giant Bombs.",
    },
    "Witch": {
        "role": "Continuous Skeleton spawner overwhelming single-target defenses.",
        "deploy": "Spread across entry edge (`line`) behind Golems/Ice Golems/Log Launcher.",
        "synergy": "Counters Single Infernos/Monolith; neutralize Multi-Infernos & Scattershots.",
    },
    "Valkyrie": {
        "role": "Fast whirlwind melee shredder that demolishes clustered cores.",
        "deploy": "Wait for strict funnel, then push behind Root Riders/Tanks (`line`).",
        "synergy": "Clears Skeletons and tight compartments under Rage + Warden Eternal Tome.",
    },
    "Electro Titan": {
        "role": "High-HP tank with constant AoE aura melting Skeletons and CC swarms.",
        "deploy": "Push in core `line` alongside Root Riders/Yetis/Healers.",
        "synergy": "Passively clears defending CC/Skeletons; Freeze Monolith and Single Infernos.",
    },
    "Healer": {
        "role": "Sustained ground healing support for Queen Charge or Smash core.",
        "deploy": "Drop immediately behind Archer Queen or Smash tanks (`point`) away from ADs.",
        "synergy": "Pair with 1 Coco Loon for SAMs; Rage Healers through heavy core burst.",
    },
    "Sneaky Goblin": {
        "role": "5s-invisible collector and Town Hall sniper with massive resource bonus DPS.",
        "deploy": "Drop small bursts (`point`/`line`) on outer collectors, then Jump/Haste to TH.",
        "synergy": "Combine Jump/EQ + Haste + Invisibility to snipe storages and Town Hall safely.",
    },
    "Super Barbarian": {
        "role": "Self-raged tanky outer funnel and percentage snipe troop.",
        "deploy": "Drop 1-2 per outer building (`corners`/`line`) to carve wide flanks.",
        "synergy": "Cheaply sets Hero/Smash pathing and clears exposed perimeter trash.",
    },
    "Apprentice Warden": {
        "role": "Ground Life Aura support boosting nearby troop max HP.",
        "deploy": "Deploy directly behind main ground core (`point`) to blanket Tanks/Heroes.",
        "synergy": "Amplifies durability of Root Riders, Yetis, Miners, Hogs, and Heroes.",
    },
    "Thrower": {
        "role": "Long-range ground spear thrower sniping defenses over walls.",
        "deploy": "Deploy behind Tanks/Root Riders (`line`) once outer funnel is sealed.",
        "synergy": "High safe DPS from behind frontline under Rage + Warden/Apprentice aura.",
    },
    "Super Dragon": {
        "role": "Ultra-HP splash-breath air juggernaut dominating tight compartments.",
        "deploy": "Funnel corners first (`corners`), then push small pack (`line`) behind Sweepers.",
        "synergy": "Melts TH/CC/Infernos under Rage + Warden Tome; Freeze Single Infernos & Monolith.",
    },
    "Super Yeti": {
        "role": "Massive ground tank releasing chain-lightning Electromites into nearby defenses.",
        "deploy": "Wide `line` behind corner funnel or Clone Blimp core nuke.",
        "synergy": "Electromites vaporize Monolith/Infernos/TH under Rage + Clone/Warden Tome.",
    },
    "Super Archer": {
        "role": "Piercing multi-building sniper (premier Battle Blimp core payload).",
        "deploy": "Deliver via Battle Blimp into core (`siege_pop`) or behind tanks (`line`).",
        "synergy": "Chain Invisibility every 4.2s + Clone + Rage on Blimp drop to gut TH & core.",
    },
    "Super Wizard": {
        "role": "Chain-lightning glass cannon erasing tightly packed cores (Blizzard).",
        "deploy": "Deliver via Battle Blimp (`siege_pop`) or shield behind Golems/Yetis (`line`).",
        "synergy": "Pair with chained Invisibility + Rage in core; avoid Giant Bombs before invis.",
    },
    "Super Bowler": {
        "role": "Triple-bounce heavy ranged smasher flattening deep core compartments.",
        "deploy": "Carve wide funnel first, then push behind Ice Golems/Warden/Healers (`line`).",
        "synergy": "Devastates core under Rage + Jump/Wall Breakers + Warden Eternal/Healing Tome.",
    },
    "Super Minion": {
        "role": "Long-range sniping air funnel and perimeter defense clearer.",
        "deploy": "Drop 1-2 on outer flanks (`corners`/`point`) to snipe exposed defenses safely.",
        "synergy": "First 5 long-range shots outrange Archer Towers; great for Hero funnel setup.",
    },
    "Super Witch": {
        "role": "Spawns giant high-HP Big Boy tanks that smash walls and soak core DPS.",
        "deploy": "Wide funnel first, then push 3-4 behind Warden + Healers (`line`).",
        "synergy": "Unstoppable slow smash under Rage + Jump + Fireball/Tome; watch time fail.",
    },
}

ARMY_ARCHETYPES = {
    "Hydra Air Push": (
        "Attack behind/perpendicular to Air Sweepers & Firespitters; funnel 2 outer corners (`style='corners'`), "
        "sweep main air pack in a `line`, protect TH/core with Warden Tome, and spread Haste/Rage/Freeze along flight path."
    ),
    "LavaLoon Surgical": (
        "Lead with Lava Hounds into Air Defenses, follow immediately with Balloon waves (`line`) "
        "under staggered Haste/Rage, Freeze Multi-Infernos/Scattershots, and finish with Minions."
    ),
    "GoWiPe Ground Smash": (
        "Drop Golems on entry flanks (`corners`) first, spread Wizards behind to funnel trash, "
        "open walls with Wall Breakers/Log Launcher/Jump, then push P.E.K.K.A + Heroes into core with Rage & Freeze."
    ),
    "Root Rider / Yeti Smash": (
        "Seal both outer corners (`corners`), drive Root Riders/Yetis/Tanks in a wide `line` with Siege & Warden behind, "
        "isolate Monolith/Single Infernos via Overgrowth/Freeze, and pop Tome entering TH core."
    ),
    "Hybrid Hog-Miner": (
        "Carve an L-shaped funnel with Heroes/Siege first, deploy Miners ahead of Hog Riders in a tight `line`, "
        "cover splash/bombs with staggered Heal spells, and pop Warden Tome over TH death bomb."
    ),
    "Blimp Clone Bomb": (
        "Send Battle Blimp behind tanking troops + Warden Tome aligned straight through TH/core, "
        "schedule `siege_pop` over TH, chain Clone/Invisibility/Rage on landing zone, then sweep flanks."
    ),
    "Sneaky Goblin Farm": (
        "Clear outer collectors/mines first so goblins path inward, breach core walls with Jump/EQ, "
        "and Haste/Invisibility Sneaky Goblins straight onto storages and Town Hall."
    ),
    "Adaptive Pro Army": (
        "FIRST inspect IMAGE 2 (High-Res Army Bar S1..Sn) to identify every Auto slot's exact Troop/Siege/Hero/Spell, "
        "pick the matching pro archetype, then execute strict 5-phase choreography (Funnel -> Core Line -> Siege/Heroes -> Spells -> Abilities)."
    ),
}

HERO_PLAYBOOK = {
    "Barbarian King": {
        "role": "High-HP frontline tank and funnel clearer.",
        "placement": "flank",
        "ability_timing": "t=9.0s..15.0s once tanking heavy fire or breaking into a flank compartment; MUST pop ability before dying (min +2.0s after deploy).",
        "min_ability_delay": 2.0,
    },
    "Archer Queen": {
        "role": "High-DPS ranged snipe, funnel anchor, or Giant Arrow Air Defense/Sweeper snipe.",
        "placement": "flank",
        "ability_timing": "Early (deploy_t + 0.5s..2.0s) if sniping with Giant Arrow, or t=10.0s..16.0s under pressure; MUST pop ability before dying.",
        "min_ability_delay": 0.5,
    },
    "Grand Warden": {
        "role": "Core support aura + Eternal Tome team immunity saved for heavy multi-defense convergence, TH Giga Bomb, or rescuing troops under heavy fire.",
        "placement": "core_behind",
        "ability_timing": "Save Eternal Tome for heavy multi-defense convergence, TH Giga Bomb, or rescuing troops/Heroes under heavy fire (t=7.0s..12.0s; MUST pop before dying, min +2.0s after deploy).",
        "min_ability_delay": 2.0,
    },
    "Royal Champion": {
        "role": "Defense-targeting backend flanker to finish Scattershots, Monolith, or Air Defenses.",
        "placement": "backend_flank",
        "ability_timing": "t=12.0s..20.0s when locked onto backend key defenses; MUST pop ability before dying (min +2.0s after deploy).",
        "min_ability_delay": 2.0,
    },
    "Minion Prince": {
        "role": "Air support hero with Dark Orb slow/damage sweep across core defenses.",
        "placement": "core_behind",
        "ability_timing": "t=7.5s..13.0s aligned into dense core defenses behind air push; MUST pop ability before dying (min +2.0s after deploy).",
        "min_ability_delay": 2.0,
    },
}

EQUIPMENT_PLAYBOOK = {
    # Barbarian King
    "Giant Gauntlet": {
        "hero": "Barbarian King",
        "type": "active",
        "function": "Turns BK giant with AoE cleave splash and massive damage reduction.",
        "timing": "Pop as BK breaches heavy core/TH/Monolith compartments (t=9.0s..15.0s).",
        "min_delay": 2.0,
    },
    "Spiky Ball": {
        "hero": "Barbarian King",
        "type": "active",
        "function": "Launches bouncing spiked ball hitting up to 8 nearby buildings for huge burst.",
        "timing": "Pop once BK clears outer trash to nuke adjacent core/flank defenses (pair w/ EQ Boots).",
        "min_delay": 1.0,
    },
    "Rage Vial": {
        "hero": "Barbarian King",
        "type": "active",
        "function": "Massive BK DPS + movement speed surge with instant HP recovery.",
        "timing": "Pop when BK locks onto high-HP core buildings, enemy Heroes, or TH.",
        "min_delay": 2.0,
    },
    "Earthquake Boots": {
        "hero": "Barbarian King",
        "type": "active",
        "function": "Instantly shatters surrounding walls and chunks nearby building HP.",
        "timing": "Pop right at outer/core wall junction so BK + Smash troops flood straight inside.",
        "min_delay": 1.0,
    },
    "Vampstache": {
        "hero": "Barbarian King",
        "type": "passive",
        "function": "Passive attack speed boost plus lifesteal healing on every melee swing.",
        "timing": "Always active passively; ideal for solo flank funneling alongside Spiky Ball/Rage.",
        "min_delay": 0.0,
    },
    # Archer Queen
    "Giant Arrow": {
        "hero": "Archer Queen",
        "type": "active",
        "function": "Fires map-wide piercing arrow in AQ's exact facing line across the whole base.",
        "timing": "Fire immediately (deploy_t + 0.5s) from aligned outer corner to snipe 2+ ADs/Sweepers/Spell Towers.",
        "min_delay": 0.5,
    },
    "Healer Puppet": {
        "hero": "Archer Queen",
        "type": "active",
        "function": "Spawns 3 Healers behind AQ with brief invisibility to sustain long walks.",
        "timing": "Pop once AQ starts taking steady fire away from Air Defenses (deploy_t + 1.5s..8.0s).",
        "min_delay": 1.5,
    },
    "Frozen Arrow": {
        "hero": "Archer Queen",
        "type": "passive",
        "function": "Passively slows targeted defense/Hero attack & move speed on every shot.",
        "timing": "Always active passively; neutralizes Single Infernos, Monolith, and enemy Heroes.",
        "min_delay": 0.0,
    },
    "Magic Mirror": {
        "hero": "Archer Queen",
        "type": "active",
        "function": "Spawns 2 AQ clones with brief invisibility for explosive core DPS.",
        "timing": "Pop under heavy core DPS or to vaporize TH/Monolith/CC rapidly (t=10.0s..16.0s).",
        "min_delay": 2.0,
    },
    "Invisibility Vial": {
        "hero": "Archer Queen",
        "type": "active",
        "function": "Grants brief invisibility plus massive damage spike and HP recovery.",
        "timing": "Pop to break Single Inferno/Monolith lock-on or finish TH under low HP.",
        "min_delay": 2.0,
    },
    # Grand Warden
    "Eternal Tome": {
        "hero": "Grand Warden",
        "type": "active",
        "function": "Grants full team immunity aura to all troops, Heroes, and Blimp inside GW radius.",
        "timing": "Save for heavy multi-defense convergence, TH Giga Bomb, or rescuing troops/Heroes under heavy fire (t=7.5s..12.0s; MUST pop before GW dies).",
        "min_delay": 2.0,
    },
    "Healing Tome": {
        "hero": "Grand Warden",
        "type": "active",
        "function": "Sustained AoE healing aura for entire core pack inside GW ring.",
        "timing": "Pop entering Multi-Inferno/Scattershot/TH Poison zones alongside Eternal Tome.",
        "min_delay": 2.0,
    },
    "Rage Gem": {
        "hero": "Grand Warden",
        "type": "passive",
        "function": "Passive damage boost aura for all troops inside GW aura ring.",
        "timing": "Always active passively; keep GW centered behind main air or smash push.",
        "min_delay": 0.0,
    },
    "Fireball": {
        "hero": "Grand Warden",
        "type": "active",
        "function": "Hurls massive AoE nuke onto nearest defense, deleting dense clusters.",
        "timing": "Pop after funneling/invising outer defenses so Fireball lands on Monolith/Inferno/CC (finish w/ EQ).",
        "min_delay": 1.5,
    },
    "Life Gem": {
        "hero": "Grand Warden",
        "type": "passive",
        "function": "Passive max-HP increase aura for low/mid-HP swarm troops inside GW ring.",
        "timing": "Always active passively; premier support for Balloons, Hogs, Miners, and Hybrid.",
        "min_delay": 0.0,
    },
    # Royal Champion
    "Rocket Spear": {
        "hero": "Royal Champion",
        "type": "active",
        "function": "Empowers next several throws with extreme range and massive bonus damage.",
        "timing": "Pop early (deploy_t + 0.5s) to snipe outer/mid defenses safely before walking in, or on backend core.",
        "min_delay": 0.5,
    },
    "Electro Boots": {
        "hero": "Royal Champion",
        "type": "passive",
        "function": "Continuous electric AoE aura melting Skeletons, trash, and defenses around RC.",
        "timing": "Always active passively; core enabler of Invisibility RC Walk opening.",
        "min_delay": 0.0,
    },
    "Seeking Shield": {
        "hero": "Royal Champion",
        "type": "active",
        "function": "Hurls bouncing shield hitting up to 4 defenses for instant finish damage.",
        "timing": "Pop to finish weakened backend Scattershots, Air Defenses, or Infernos (t=12.0s..20.0s).",
        "min_delay": 2.0,
    },
    "Haste Vial": {
        "hero": "Royal Champion",
        "type": "active",
        "function": "Extreme RC attack speed and movement speed surge to shred defense pockets.",
        "timing": "Pop as RC dives into dense backend defense pocket (synergizes w/ Hog Puppet/Electro Boots).",
        "min_delay": 2.0,
    },
    "Hog Rider Puppet": {
        "hero": "Royal Champion",
        "type": "active",
        "function": "Spawns tanking Hog Riders + brief invisibility to reset defense targeting.",
        "timing": "Pop when Single Inferno/Monolith/X-Bows lock onto RC to redirect fire onto Hogs.",
        "min_delay": 2.0,
    },
    # Minion Prince
    "Dark Orb": {
        "hero": "Minion Prince",
        "type": "active",
        "function": "Fires wide slowing/damaging wave cutting defense attack speed across core.",
        "timing": "Pop aligned straight through dense core defenses behind air push (t=7.5s..13.0s).",
        "min_delay": 2.0,
    },
    "Henchmen Puppet": {
        "hero": "Minion Prince",
        "type": "active",
        "function": "Spawns 2 tanky flying Henchmen + brief invisibility to soak air traps & ADs.",
        "timing": "Pop when MP enters AD/Single Inferno range to absorb SAMs and reset lock-on.",
        "min_delay": 2.0,
    },
}

SIEGE_PLAYBOOK = {
    "Battle Blimp": {
        "role": "Flies straight over walls to Town Hall (Fandom speed 18 / 2.25 tiles/s; immune to Haste/Rage, protected by Warden Tome).",
        "alignment": "Deploy behind main push/Warden on an outer P1..P16 point aligned straight through TH zone.",
        "pop_timing": "Let Blimp travel all the way to TH/core (`siege_pop` >= deploy_t + 6.0s synced to TH ETA, typically t=9.0s..13.5s); NEVER pop early at edge.",
        "speed": 18,
        "allow_manual_pop": True,
        "min_pop_delay": 6.0,
    },
    "Wall Wrecker": {
        "role": "Ground ram driving straight to Town Hall breaking walls (Fandom speed 12 / 1.50 tiles/s; immune to spells).",
        "alignment": "Deploy behind tanks/Golems on outer P1..P16 aligned toward TH.",
        "pop_timing": "Let it drive and break walls naturally; NEVER pop early (auto-pops at TH or when destroyed).",
        "speed": 12,
        "allow_manual_pop": False,
        "min_pop_delay": 10.0,
    },
    "Log Launcher": {
        "role": "Slow ground siege firing piercing logs through 3-4 wall layers toward TH (Fandom speed 5 / 0.70 tiles/s; immune to spells).",
        "alignment": "Deploy on outer P1..P16 aligned along the axis from entry through Eagle/Inferno to TH.",
        "pop_timing": "NEVER pop early - let it fire logs for its full lifetime to open the base.",
        "speed": 5,
        "allow_manual_pop": False,
        "min_pop_delay": 14.0,
    },
    "Stone Slammer": {
        "role": "High-HP air tank targeting defenses with splash bombs (Fandom speed 16 / 2.00 tiles/s; immune to spells).",
        "alignment": "Deploy on outer P1..P16 on the flank or with air push toward Air Defense/Scattershot.",
        "pop_timing": "Let it tank and destroy defenses naturally; NEVER pop early.",
        "speed": 16,
        "allow_manual_pop": False,
        "min_pop_delay": 10.0,
    },
    "Flame Flinger": {
        "role": "Long-range siege artillery (11-tile range, Fandom speed 6 / 0.90 tiles/s) clearing an outer quadrant solo.",
        "alignment": "Deploy early (t=0.0s..1.5s) on a safe outer P1..P16 corner out of X-Bow/Mortar range.",
        "pop_timing": "NEVER pop manually - let it bombard for 45-60s until natural release.",
        "speed": 6,
        "allow_manual_pop": False,
        "min_pop_delay": 20.0,
    },
    "Siege Barracks": {
        "role": "Stationary spawner (Fandom speed 0) deploying PEKKA + Wizards over 30s to carve a wide funnel.",
        "alignment": "Deploy early (t=0.0s..2.0s) on an outer P1..P16 flank corner opposite King/Queen.",
        "pop_timing": "NEVER pop manually - auto-releases CC troops after finishing spawns.",
        "speed": 0,
        "allow_manual_pop": False,
        "min_pop_delay": 25.0,
    },
    "Battle Drill": {
        "role": "Fast burrowing siege (Fandom speed 24 / 3.00 tiles/s) dodging fire underground and stunning defenses on emerge.",
        "alignment": "Deploy on outer flank P1..P16 alongside Royal Champion or Ground Smash to stun Infernos/Scattershots.",
        "pop_timing": "Let it burrow and stun backend defenses naturally; NEVER pop early.",
        "speed": 24,
        "allow_manual_pop": False,
        "min_pop_delay": 10.0,
    },
    "Troop Launcher": {
        "role": "Stationary catapult (Fandom speed 0) launching reinforcement troop barrels onto advancing core troops.",
        "alignment": "Deploy on safe outer P1..P16 directly behind main push (away from Mortars/X-Bows) to reinforce frontline.",
        "pop_timing": "NEVER pop manually - let it launch all reinforcement barrels over its full lifetime.",
        "speed": 0,
        "allow_manual_pop": False,
        "min_pop_delay": 25.0,
    },
}


def get_siege_pop_policy(unit_name: str) -> dict:
    """Return Fandom-accurate pop policy (`allow_manual_pop`, `min_pop_delay`, `speed`) for a Siege Machine."""
    low = str(unit_name or "").strip().lower()
    if "blimp" in low:
        info = SIEGE_PLAYBOOK["Battle Blimp"]
    elif "wrecker" in low:
        info = SIEGE_PLAYBOOK["Wall Wrecker"]
    elif "log" in low:
        info = SIEGE_PLAYBOOK["Log Launcher"]
    elif "slammer" in low:
        info = SIEGE_PLAYBOOK["Stone Slammer"]
    elif "flinger" in low:
        info = SIEGE_PLAYBOOK["Flame Flinger"]
    elif "barracks" in low:
        info = SIEGE_PLAYBOOK["Siege Barracks"]
    elif "drill" in low:
        info = SIEGE_PLAYBOOK["Battle Drill"]
    elif "launcher" in low:
        info = SIEGE_PLAYBOOK["Troop Launcher"]
    else:
        # Unknown / Auto Siege: assume travel-time protection (never pop immediately!)
        return {"allow_manual_pop": False, "min_pop_delay": 8.0, "speed": 16}
    return {
        "allow_manual_pop": bool(info.get("allow_manual_pop", False)),
        "min_pop_delay": float(info.get("min_pop_delay", 8.0)),
        "speed": int(info.get("speed", 16)),
    }

_STACKABLE_KEYS = ("lightning", "zap", "earthquake", "quake")
_STAGGER_SINGLE_KEYS = (
    "freeze",
    "invis",
    "overgrowth",
    "poison",
    "skeleton",
    "skelly",
    "jump",
    "recall",
    "revive",
    "ice block",
    "iceblock",
    "totem",
    "wall spell",
    "spell tembok",
    "tembok",
)

_SHORT_ALIASES = {
    # Spells
    "zap": "Lightning",
    "eq": "Earthquake",
    "quake": "Earthquake",
    "invis": "Invisibility",
    "skelly": "Skeleton",
    "og": "Overgrowth",
    "iceblock": "Ice Block",
    "ice block": "Ice Block",
    "ice block spell": "Ice Block",
    "totem": "Totem",
    "totem spell": "Totem",
    "totem_spell": "Totem",
    "wall spell": "Totem",
    "spell tembok": "Totem",
    "tembok": "Totem",
    # Heroes
    "bk": "Barbarian King",
    "king": "Barbarian King",
    "aq": "Archer Queen",
    "queen": "Archer Queen",
    "gw": "Grand Warden",
    "warden": "Grand Warden",
    "rc": "Royal Champion",
    "champion": "Royal Champion",
    "mp": "Minion Prince",
    # Sieges
    "blimp": "Battle Blimp",
    "wrecker": "Wall Wrecker",
    "ww": "Wall Wrecker",
    "ll": "Log Launcher",
    "slammer": "Stone Slammer",
    "ff": "Flame Flinger",
    "flinger": "Flame Flinger",
    "sb": "Siege Barracks",
    "barracks": "Siege Barracks",
    "drill": "Battle Drill",
    "bd": "Battle Drill",
    "launcher": "Troop Launcher",
    "tl": "Troop Launcher",
    # Troops & Super Troops
    "edrag": "Electro Dragon",
    "e-drag": "Electro Dragon",
    "loon": "Balloon",
    "loons": "Balloon",
    "bdrag": "Baby Dragon",
    "baby drag": "Baby Dragon",
    "hound": "Lava Hound",
    "pekka": "P.E.K.K.A",
    "swb": "Super Wall Breaker",
    "super wb": "Super Wall Breaker",
    "wb": "Wall Breaker",
    "wallbreaker": "Wall Breaker",
    "hog": "Hog Rider",
    "hogs": "Hog Rider",
    "valk": "Valkyrie",
    "etitan": "Electro Titan",
    "e-titan": "Electro Titan",
    "titan": "Electro Titan",
    "sneaky": "Sneaky Goblin",
    "sgob": "Sneaky Goblin",
    "super barb": "Super Barbarian",
    "sbarb": "Super Barbarian",
    "apprentice": "Apprentice Warden",
    "sdrag": "Super Dragon",
    "super drag": "Super Dragon",
    "syeti": "Super Yeti",
    "sarch": "Super Archer",
    "sarcher": "Super Archer",
    "swiz": "Super Wizard",
    "sbowler": "Super Bowler",
    "smin": "Super Minion",
    "sminion": "Super Minion",
    "swit": "Super Witch",
    "switch": "Super Witch",
    # Defenses (incl. YOLO snake_case & abbreviations)
    "th": "Town Hall",
    "mono": "Monolith",
    "swp": "Air Sweeper",
    "sweeper": "Air Sweeper",
    "ad": "Air Defense",
    "inferno": "Inferno Tower",
    "inf": "Inferno Tower",
    "scat": "Scattershot",
    "eagle": "Eagle Artillery",
    "ea": "Eagle Artillery",
    "spl": "Spell Tower",
    "cc": "Clan Castle",
    "rico": "Ricochet Cannon",
    "mat": "Multi-Archer Tower",
    "fire": "Firespitter",
    "mgt": "Multi-Gear Tower",
    "hut": "Builder Hut",
    # Hero Equipments
    "ga": "Giant Arrow",
    "tome": "Eternal Tome",
    "etome": "Eternal Tome",
    "htome": "Healing Tome",
    "fb": "Fireball",
    "gg": "Giant Gauntlet",
    "gauntlet": "Giant Gauntlet",
    "spiky": "Spiky Ball",
    "eqboots": "Earthquake Boots",
    "eq boots": "Earthquake Boots",
    "vamp": "Vampstache",
    "mirror": "Magic Mirror",
    "spear": "Rocket Spear",
    "eboots": "Electro Boots",
    "electro boots": "Electro Boots",
    "shield": "Seeking Shield",
    "orb": "Dark Orb",
    "henchmen": "Henchmen Puppet",
}

_ALL_PLAYBOOKS = (
    ("defense", DEFENSE_PLAYBOOK),
    ("spell", SPELL_PLAYBOOK),
    ("hero", HERO_PLAYBOOK),
    ("equipment", EQUIPMENT_PLAYBOOK),
    ("siege", SIEGE_PLAYBOOK),
    ("troop", TROOP_PLAYBOOK),
)


def _normalize_lookup(text: str) -> str:
    """Normalize punctuation/underscores/hyphens into single-spaced lowercase text."""
    s = str(text or "").strip().lower()
    s = re.sub(r"[_\-]+", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def _match_playbook_key(unit_name: str, playbook: dict):
    """Find canonical playbook key matching `unit_name` (longest-first substring + aliases)."""
    low = str(unit_name or "").strip().lower()
    if not low or low == "auto":
        return None
    low_norm = _normalize_lookup(low)
    for key in playbook:
        if key.lower() == low or _normalize_lookup(key) == low_norm:
            return key
    # Check longest keys first so "Electro Dragon"/"Baby Dragon"/"Dragon Rider"/"Super Dragon" beat "Dragon",
    # "Super Wall Breaker" beats "Wall Breaker", "Ice Golem" beats "Golem".
    ordered_keys = sorted(playbook.keys(), key=len, reverse=True)
    for key in ordered_keys:
        if key.lower() in low or _normalize_lookup(key) in low_norm:
            return key
    # Token-aware alias check BEFORE reverse substring so short aliases ("ga", "fb", "sb") resolve cleanly
    tokens = set(re.findall(r"[a-z0-9]+", low_norm))
    compact = re.sub(r"[^a-z0-9]+", "", low_norm)
    for alias, canonical in _SHORT_ALIASES.items():
        if canonical not in playbook:
            continue
        alias_norm = _normalize_lookup(alias)
        alias_compact = re.sub(r"[^a-z0-9]+", "", alias_norm)
        if len(alias_compact) <= 3:
            if alias_compact in tokens or alias_compact == compact:
                return canonical
        else:
            if alias_norm in low_norm or alias_compact in compact:
                return canonical
    if len(low_norm) >= 3:
        for key in ordered_keys:
            if low_norm in _normalize_lookup(key):
                return key
    return None


def get_item_knowledge(name: str):
    """Resolve ANY Clash of Clans defense, troop, spell, hero, equipment, or siege.

    Supports case-insensitive full names, YOLO snake_case names (`air_defense`,
    `multi_archer_tower`), and pro abbreviations (`zap`, `eq`, `gw`, `aq`, `bk`,
    `rc`, `mp`, `blimp`, `edrag`, `ll`, `sb`, `sarch`, `swiz`, `ga`, `tome`, `fb`).

    Returns `{"category": str, "name": str, "data": dict}` or `None`.
    """
    raw = str(name or "").strip()
    low = raw.lower()
    if not low or low == "auto":
        return None
    low_norm = _normalize_lookup(low)
    compact = re.sub(r"[^a-z0-9]+", "", low_norm)
    tokens = set(re.findall(r"[a-z0-9]+", low_norm))

    def _find_category(canonical: str):
        for cat, pb in _ALL_PLAYBOOKS:
            if canonical in pb:
                return {"category": cat, "name": canonical, "data": dict(pb[canonical])}
        return None

    # Tier 1: Exact normalized match across all 6 playbooks
    for cat, pb in _ALL_PLAYBOOKS:
        for key in pb:
            if key.lower() == low or _normalize_lookup(key) == low_norm:
                return {"category": cat, "name": key, "data": dict(pb[key])}

    # Tier 2: Exact alias match
    for alias, canonical in _SHORT_ALIASES.items():
        alias_norm = _normalize_lookup(alias)
        alias_compact = re.sub(r"[^a-z0-9]+", "", alias_norm)
        if low == alias or low_norm == alias_norm or compact == alias_compact:
            found = _find_category(canonical)
            if found:
                return found

    # Tier 3: Playbook key contained inside query (longest key first across all playbooks)
    all_keys = sorted(
        ((cat, key, pb) for cat, pb in _ALL_PLAYBOOKS for key in pb),
        key=lambda item: len(item[1]),
        reverse=True,
    )
    for cat, key, pb in all_keys:
        if key.lower() in low or _normalize_lookup(key) in low_norm:
            return {"category": cat, "name": key, "data": dict(pb[key])}

    # Tier 4: Token-aware alias match inside multi-word query (longest alias first)
    ordered_aliases = sorted(_SHORT_ALIASES.items(), key=lambda kv: len(kv[0]), reverse=True)
    for alias, canonical in ordered_aliases:
        alias_norm = _normalize_lookup(alias)
        alias_compact = re.sub(r"[^a-z0-9]+", "", alias_norm)
        matched = False
        if len(alias_compact) <= 3:
            matched = alias_compact in tokens
        else:
            matched = alias_norm in low_norm or alias_compact in compact
        if matched:
            found = _find_category(canonical)
            if found:
                return found

    # Tier 5: Query is a prefix/substring of a playbook key (min 3 chars, shortest/tightest key first)
    if len(low_norm) >= 3:
        for cat, key, pb in reversed(all_keys):
            if low_norm in _normalize_lookup(key):
                return {"category": cat, "name": key, "data": dict(pb[key])}

    return None


def detect_army_archetype(slots, slot_limit=None) -> tuple:
    """Detect the matching Pro CoC Army Archetype from active slots.

    Returns `(archetype_name, tactical_playbook_line)`.
    Falls back to `("Adaptive Pro Army", ...)` when slots are `"Auto"` or mixed/unknown.
    """
    slots_list = list(slots or [])
    limit = len(slots_list) if slot_limit is None else min(len(slots_list), max(0, int(slot_limit)))

    troops = set()
    troop_qty = {}
    spells = set()
    sieges = set()

    for slot_cfg in slots_list[:limit]:
        if not isinstance(slot_cfg, dict):
            continue
        stype = str(slot_cfg.get("type", "")).strip().lower()
        if not stype or stype == "empty":
            continue
        unit = str(slot_cfg.get("ai_unit", "Auto")).strip() or "Auto"
        if not unit or unit.lower() == "auto":
            continue
        try:
            qty = max(1, int(slot_cfg.get("qty", 1)))
        except (ValueError, TypeError):
            qty = 1

        if stype in ("spell", "spells"):
            matched = _match_playbook_key(unit, SPELL_PLAYBOOK)
            if matched:
                spells.add(matched)
        elif stype in ("siege", "cc"):
            matched = _match_playbook_key(unit, SIEGE_PLAYBOOK)
            if matched:
                sieges.add(matched)
        elif stype == "hero":
            continue
        else:
            matched = _match_playbook_key(unit, TROOP_PLAYBOOK)
            if matched:
                troops.add(matched)
                troop_qty[matched] = troop_qty.get(matched, 0) + qty

    total_troop_qty = sum(troop_qty.values())
    heavy_core_troops = {
        "Dragon", "Super Dragon", "Electro Dragon", "Dragon Rider", "Lava Hound",
        "Golem", "P.E.K.K.A", "Root Rider", "Yeti", "Super Yeti", "Electro Titan",
        "Hog Rider", "Miner", "Bowler", "Super Bowler", "Witch", "Super Witch", "Valkyrie",
    }

    if "Sneaky Goblin" in troops and (
        not (troops & heavy_core_troops)
        or troop_qty.get("Sneaky Goblin", 0) >= total_troop_qty * 0.5
    ):
        name = "Sneaky Goblin Farm"
    elif "Battle Blimp" in sieges and ("Clone" in spells or "Invisibility" in spells):
        name = "Blimp Clone Bomb"
    elif "Lava Hound" in troops and "Balloon" in troops:
        name = "LavaLoon Surgical"
    elif "Hog Rider" in troops and "Miner" in troops:
        name = "Hybrid Hog-Miner"
    elif (
        ("Golem" in troops and ("P.E.K.K.A" in troops or "Wizard" in troops))
        or ("P.E.K.K.A" in troops and "Wizard" in troops)
    ):
        name = "GoWiPe Ground Smash"
    elif troops & {
        "Root Rider", "Yeti", "Super Yeti", "Electro Titan",
        "Bowler", "Super Bowler", "Witch", "Super Witch", "Valkyrie",
    }:
        name = "Root Rider / Yeti Smash"
    elif troops & {"Dragon", "Super Dragon", "Dragon Rider", "Electro Dragon", "Balloon"}:
        name = "Hydra Air Push"
    elif troops & {"Hog Rider", "Miner"}:
        name = "Hybrid Hog-Miner"
    elif "Golem" in troops or "P.E.K.K.A" in troops:
        name = "GoWiPe Ground Smash"
    elif troops & {"Lava Hound", "Baby Dragon", "Super Minion"}:
        name = "Hydra Air Push"
    else:
        name = "Adaptive Pro Army"

    return name, ARMY_ARCHETYPES[name]


def classify_spell_behavior(unit_name: str) -> str:
    """Classify spell stacking/spreading behavior for validation & planning.

    Returns:
      - `"stackable"` for Lightning / Earthquake
      - `"stagger_single"` for Freeze / Invisibility / Overgrowth / Poison / Skeleton / Jump / Recall / Revive / Ice Block / Totem
      - `"spread_wave"` for Haste / Rage / Heal / Clone / Bat / generic Spell
    """
    low = _normalize_lookup(unit_name)
    if any(k in low for k in _STACKABLE_KEYS) or low == "eq":
        return "stackable"
    if any(k in low for k in _STAGGER_SINGLE_KEYS):
        return "stagger_single"
    return "spread_wave"


def build_army_tactical_brief(slots, slot_limit=None) -> str:
    """Build a dynamic, token-efficient tactical brief (< 1150 tokens) tailored to active slots.

    Emits:
      - Strict Red-Area legality rule
      - Detected Pro Army Archetype & playbook
      - Compact Defense Threat Matrix (all 14 key CoC defenses + counters)
      - Only the Troop, Spell (+ bottle visual cues), Hero, and Siege playbooks relevant to active slots
    """
    slots_list = list(slots or [])
    limit = len(slots_list) if slot_limit is None else min(len(slots_list), max(0, int(slot_limit)))

    active_troops = []
    has_auto_troop = False
    active_spells = []
    has_auto_spell = False
    active_heroes = []
    has_auto_hero = False
    active_sieges = []
    has_auto_siege = False

    for slot_cfg in slots_list[:limit]:
        if not isinstance(slot_cfg, dict):
            continue
        stype = str(slot_cfg.get("type", "")).strip().lower()
        if not stype or stype == "empty":
            continue
        unit = str(slot_cfg.get("ai_unit", "Auto")).strip() or "Auto"

        if stype in ("spell", "spells"):
            matched = _match_playbook_key(unit, SPELL_PLAYBOOK)
            if matched:
                if matched not in active_spells:
                    active_spells.append(matched)
            else:
                has_auto_spell = True
        elif stype == "hero":
            matched = _match_playbook_key(unit, HERO_PLAYBOOK)
            if matched:
                if matched not in active_heroes:
                    active_heroes.append(matched)
            else:
                has_auto_hero = True
        elif stype in ("siege", "cc"):
            matched = _match_playbook_key(unit, SIEGE_PLAYBOOK)
            if matched:
                if matched not in active_sieges:
                    active_sieges.append(matched)
            else:
                has_auto_siege = True
        else:
            matched = _match_playbook_key(unit, TROOP_PLAYBOOK)
            if matched:
                if matched not in active_troops:
                    active_troops.append(matched)
            else:
                has_auto_troop = True

    arch_name, arch_playbook = detect_army_archetype(slots_list, slot_limit=limit)

    lines = []

    # 1. Strict Red-Area Legality Rule
    lines.append("RED-AREA DEPLOYMENT RULE (STRICT):")
    lines.append(
        "- Troops/Siege/CC/Heroes ONLY on outer GREEN points (P1..P16) outside crimson Red-Area; NEVER on inner Z1..Z9/D1..Dn."
    )
    lines.append(
        "- Spells ignore Red Area and MUST target inner AMBER zones (Z1..Z9) or pinned YOLO targets (D1..Dn); inner TB spells (Totem, Ice Block) NEVER drop outside on perimeter grass (P1..P16)."
    )

    # 2. Pro Army Archetype
    lines.append(f"\nPRO ARMY ARCHETYPE: {arch_name}")
    lines.append(f"- Playbook: {arch_playbook}")

    # 3. Compact Defense Threat Matrix (all 14 defenses)
    lines.append("\nDEFENSE THREAT MATRIX:")
    for defense, info in DEFENSE_PLAYBOOK.items():
        lines.append(f"- {defense}: {info['threat']} -> {info['counter']}")

    # 4. Active Troop Playbook
    if active_troops or has_auto_troop:
        lines.append("\nACTIVE TROOP PLAYBOOK:")
        for tr in active_troops:
            info = TROOP_PLAYBOOK[tr]
            lines.append(f"- {tr}: {info['deploy']} {info['synergy']}")
        if has_auto_troop:
            lines.append(
                "- Auto Troops: Scan Image 2; funnel `corners` t=0.0s, sweep core `line` t=2.5s."
            )

    # 5. Active Spell Playbook + Visual Bottle Color Cues
    if active_spells or has_auto_spell:
        lines.append("\nACTIVE SPELL PLAYBOOK:")
        for sp in active_spells:
            info = SPELL_PLAYBOOK[sp]
            lines.append(
                f"- {sp} [{info['behavior']}]: {info['timing']} | Target: {info['target']} | {info['stacking']}"
            )
        if has_auto_spell:
            lines.append(
                "- Auto Spells: Zap/EQ stack t=0.0s; Totem/Ice Block (inner TB) qty=1 spaced 4.5s strictly INSIDE on heavy defenses/advancing core troops (NEVER outside); "
                "Freeze/Invis/Overgrowth/Poison/Skeleton/Jump/Recall/Revive(t>=12s) qty=1 spaced 4.5s; Haste/Rage/Heal/Clone spread in waves across distinct Z1..Z9."
            )
        lines.append(f"- {SPELL_VISUAL_CUES}")
    elif has_auto_troop or has_auto_hero or has_auto_siege:
        lines.append(f"\n{SPELL_VISUAL_CUES}")

    # 6. Active Hero Playbook
    if active_heroes or has_auto_hero:
        lines.append("\nACTIVE HERO PLAYBOOK:")
        for hr in active_heroes:
            info = HERO_PLAYBOOK[hr]
            lines.append(
                f"- {hr} [spawn={info['placement']}]: {info['ability_timing']}"
            )
        if has_auto_hero:
            lines.append(
                "- Auto/Other Heroes: BK/AQ flank (P1..P16), GW core_behind (save Eternal Tome for heavy multi-defense convergence/TH Giga Bomb/troop rescue), "
                "RC/MP backend_flank/core. ALL Heroes MUST schedule `action='ability'` AFTER deploy_t and pop before dying."
            )

    # 7. Active Siege Playbook
    if active_sieges or has_auto_siege:
        lines.append("\nACTIVE SIEGE PLAYBOOK:")
        for sg in active_sieges:
            info = SIEGE_PLAYBOOK[sg]
            lines.append(
                f"- {sg}: {info['alignment']} Pop: {info['pop_timing']}"
            )
        if has_auto_siege:
            lines.append(
                "- Auto/Other Siege: Outer P1..P16 aligned to TH; `siege_pop` >= deploy_t + 3.0s if Blimp."
            )

    return "\n".join(lines)
