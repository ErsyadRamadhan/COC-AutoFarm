"""Comprehensive QA & Verification Suite for COC Auto Farm v3."""
import ast
import gc
import inspect
import os
import py_compile
import sys
import threading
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

FLOW_IMAGES = {
    "HOME": os.path.join(UPLOAD_DIR, "media_1797066100894_7dc2d6b1.jpg"),
    "MENU_ATTACK": os.path.join(UPLOAD_DIR, "media_1797066100919_67f68add.png"),
    "CONFIRM_ATTACK": os.path.join(UPLOAD_DIR, "media_1797066100924_d16c7689.png"),
    "SCOUTING": os.path.join(UPLOAD_DIR, "media_1797066100942_9f05784c.jpg"),
    "IN_BATTLE": os.path.join(UPLOAD_DIR, "media_1797066100959_41c31d12.jpg"),
    "SURRENDER_MODAL": os.path.join(UPLOAD_DIR, "media_1797066100963_76287e4d.png"),
    "BATTLE_END": os.path.join(UPLOAD_DIR, "media_1797066100968_c903b634.png"),
}

EVENT_IMAGES = {
    "EVENT_CHEST": (
        os.path.join(UPLOAD_DIR, "media_1797071766987_945dada8.jpg"),
        "EVENT_CHEST",
    ),
    "EVENT_CONTINUE": (
        os.path.join(UPLOAD_DIR, "media_1797071791718_a141cfc7.jpg"),
        "EVENT_CONTINUE",
    ),
    "EVENT_HOME": (
        os.path.join(UPLOAD_DIR, "media_1797071806990_782d3b13.jpg"),
        "HOME",
    ),
    "PICK_REWARD": (
        os.path.join(UPLOAD_DIR, "media_1797071853221_31ae5a06.jpg"),
        "PICK_REWARD",
    ),
    "STAR_BONUS": (
        os.path.join(UPLOAD_DIR, "media_1797072013330_6edf1593.jpg"),
        "STAR_BONUS",
    ),
}

WORKSPACE_IMAGES = {
    "screen": os.path.join(ROOT_DIR, "screen.png"),
    "debug_screen": os.path.join(ROOT_DIR, "debug_screen.png"),
}

EXPECTED_ROIS = {
    "HOME": (0.0, 0.65, 0.25, 1.0),
    "MENU_ATTACK": (0.0, 0.45, 0.48, 0.90),
    "CONFIRM_ATTACK": (0.55, 0.65, 1.0, 1.0),
    "SCOUTING": (0.70, 0.55, 1.0, 0.95),
    "IN_BATTLE": (0.0, 0.58, 0.25, 0.92),
    "SURRENDER_MODAL": (0.45, 0.42, 0.78, 0.80),
    "BATTLE_END": (0.30, 0.68, 0.70, 1.0),
    "EVENT_CHEST": (0.45, 0.40, 0.55, 0.52),
    "EVENT_CONTINUE": (0.34, 0.76, 0.66, 0.96),
    "PICK_REWARD": (0.32, 0.10, 0.68, 0.25),
    "STAR_BONUS": (0.36, 0.66, 0.66, 0.90),
}


def _load_bgr(path):
    img = cv2.imread(path)
    assert img is not None, f"Failed to load image: {path}"
    return img


def _encode_png(img_bgr):
    ok, buf = cv2.imencode(".png", img_bgr)
    assert ok, "Failed to encode image to PNG"
    return buf.tobytes()


class TestVisionAndOCR(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        os.chdir(ROOT_DIR)
        from vision import Vision

        cls.eye = Vision(threshold=0.7)
        cls.flow_imgs = {k: _load_bgr(v) for k, v in FLOW_IMAGES.items()}
        cls.event_imgs = {k: _load_bgr(p) for k, (p, _) in EVENT_IMAGES.items()}
        cls.ws_imgs = {k: _load_bgr(v) for k, v in WORKSPACE_IMAGES.items()}

    def test_detect_screen_all_5_new_event_images(self):
        for name, (path, expected_state) in EVENT_IMAGES.items():
            img = self.event_imgs[name]
            state, (cx, cy) = self.eye.detect_screen(img)
            h, w = img.shape[:2]
            self.assertEqual(
                state,
                expected_state,
                f"Expected {expected_state} for {name} ({path}), got {state} at {(cx, cy)}",
            )
            if expected_state == "EVENT_CHEST":
                self.assertEqual(
                    (cx, cy),
                    (int(w * 0.50), int(h * 0.46)),
                    f"EVENT_CHEST target should be chest center {(int(w * 0.50), int(h * 0.46))}, got {(cx, cy)}",
                )
            x1, y1, x2, y2 = EXPECTED_ROIS[expected_state]
            self.assertTrue(
                int(x1 * w) <= cx <= int(x2 * w) and int(y1 * h) <= cy <= int(y2 * h),
                f"Click {(cx, cy)} outside expected ROI {EXPECTED_ROIS[expected_state]} for {name}/{expected_state} ({w}x{h})",
            )

    def test_zero_false_positives_new_event_templates_across_all_images(self):
        all_imgs = {}
        all_imgs.update(self.flow_imgs)
        all_imgs.update(self.event_imgs)
        all_imgs.update(self.ws_imgs)

        new_rules = [
            ("templates/event_chest.png", 0.65, {"EVENT_CHEST"}),
            ("templates/event_continue.png", 0.65, {"EVENT_CONTINUE"}),
            ("templates/pick_reward.png", 0.65, {"PICK_REWARD"}),
            ("templates/star_bonus_claim.png", 0.65, {"STAR_BONUS"}),
        ]
        self.assertGreaterEqual(len(all_imgs), 14)
        for tpl, thresh, allowed in new_rules:
            for name, img in all_imgs.items():
                found, pos = self.eye.find_template(img, tpl, custom_threshold=thresh)
                if name in allowed:
                    self.assertTrue(found, f"{tpl} failed to match expected image {name} at thresh={thresh}")
                else:
                    self.assertFalse(
                        found,
                        f"FALSE POSITIVE: {tpl} matched on {name} at {pos} (thresh={thresh})",
                    )

    def test_detect_screen_all_7_flow_images(self):
        for expected_state, img in self.flow_imgs.items():
            state, (cx, cy) = self.eye.detect_screen(img)
            h, w = img.shape[:2]
            self.assertEqual(
                state,
                expected_state,
                f"Expected {expected_state} for {FLOW_IMAGES[expected_state]}, got {state} at {(cx, cy)}",
            )
            x1, y1, x2, y2 = EXPECTED_ROIS[expected_state]
            self.assertTrue(
                int(x1 * w) <= cx <= int(x2 * w) and int(y1 * h) <= cy <= int(y2 * h),
                f"Click {(cx, cy)} outside expected ROI {EXPECTED_ROIS[expected_state]} for {expected_state} ({w}x{h})",
            )

    def test_detect_screen_workspace_screenshots(self):
        for name in ("screen",):
            img = self.ws_imgs[name]
            state, pos = self.eye.detect_screen(img)
            self.assertNotIn(
                state,
                ("BATTLE_END", "HOME", "CONFIRM_ATTACK", "MENU_ATTACK"),
                f"{name}.png falsely classified as {state} at {pos}",
            )
            self.assertEqual(
                state,
                "IN_BATTLE",
                f"{name}.png expected IN_BATTLE, got {state} at {pos}",
            )

        debug_state, debug_pos = self.eye.detect_screen(self.ws_imgs["debug_screen"])
        self.assertEqual(
            debug_state,
            "HOME",
            f"debug_screen.png expected HOME, got {debug_state} at {debug_pos}",
        )

    def test_detect_screen_clouds_unknown(self):
        for fill in (245, 200, 128):
            cloud = np.full((720, 1280, 3), fill, dtype=np.uint8)
            state, _ = self.eye.detect_screen(cloud)
            self.assertEqual(state, "UNKNOWN", f"Blank fill={fill} should be UNKNOWN, got {state}")
            loot = self.eye.read_all_loot(cloud)
            self.assertEqual(loot, {"gold": 0, "elixir": 0, "dark": 0})

    def test_zero_false_positives_return_home(self):
        non_end = [
            (k, img) for k, img in self.flow_imgs.items() if k != "BATTLE_END"
        ] + list(self.ws_imgs.items())
        for name, img in non_end:
            found, pos = self.eye.find_template(img, "templates/return_home.png")
            self.assertFalse(
                found,
                f"FALSE POSITIVE: return_home.png matched on {name} at {pos}",
            )
        found_end, _ = self.eye.find_template(
            self.flow_imgs["BATTLE_END"], "templates/return_home.png"
        )
        self.assertTrue(found_end, "return_home.png must match on BATTLE_END")

    def test_zero_false_positives_all_templates_at_engine_thresholds(self):
        # Verify zero false positives for critical UI buttons even at the lower thresholds
        # passed by main.py / attack_logic.py (0.62 / 0.65).
        all_imgs = dict(self.flow_imgs)
        all_imgs.update(self.ws_imgs)

        # (template, threshold, allowed_image_keys)
        rules = [
            ("templates/return_home.png", 0.65, {"BATTLE_END"}),
            ("templates/surrender_okay.png", 0.65, {"SURRENDER_MODAL"}),
            ("templates/confirm_attack.png", 0.65, {"CONFIRM_ATTACK"}),
            ("templates/find_match.png", 0.65, {"MENU_ATTACK"}),
            ("templates/next_button.png", 0.62, {"SCOUTING"}),
            ("templates/battle_button.png", 0.65, {"HOME"}),
            ("templates/attack_button.png", 0.65, {"debug_screen"}),
        ]
        for tpl, thresh, allowed in rules:
            for name, img in all_imgs.items():
                found, pos = self.eye.find_template(img, tpl, custom_threshold=thresh)
                if name in allowed:
                    self.assertTrue(found, f"{tpl} failed to match expected screen {name} at thresh={thresh}")
                else:
                    self.assertFalse(
                        found,
                        f"FALSE POSITIVE: {tpl} matched on {name} at {pos} (thresh={thresh})",
                    )

    def test_read_all_loot_exact_4_screenshots(self):
        cases = [
            ("Image 4 (SCOUTING)", self.flow_imgs["SCOUTING"], {"gold": 1782209, "elixir": 1822665, "dark": 2826}),
            ("Image 5 (IN_BATTLE)", self.flow_imgs["IN_BATTLE"], {"gold": 434377, "elixir": 621756, "dark": 9150}),
            ("screen.png", self.ws_imgs["screen"], {"gold": 189168, "elixir": 543365, "dark": 8120}),
        ]
        for label, img, expected in cases:
            actual = self.eye.read_all_loot(img)
            self.assertEqual(
                actual,
                expected,
                f"OCR mismatch on {label}: got {actual}, expected {expected}",
            )

    def test_ocr_resilience_against_bright_background_noise(self):
        # Inject bright white un-outlined blobs (like snow/cloud glare) beside loot numbers on screen.png
        noisy = self.ws_imgs["screen"].copy()
        h, w = noisy.shape[:2]
        # White vertical bars near right edge of loot text area (no black outline)
        noisy[int(h * 0.12):int(h * 0.28), int(w * 0.165):int(w * 0.185)] = (255, 255, 255)
        actual = self.eye.read_all_loot(noisy)
        self.assertEqual(
            actual,
            {"gold": 189168, "elixir": 543365, "dark": 8120},
            f"OCR corrupted by bright un-outlined background glare: {actual}",
        )

    def test_connection_lost_reload_detection_and_zero_fp(self):
        bg = self.ws_imgs["screen"]
        dlg_cases = [
            ("RELOAD", "media_1797154844963_323352db.png"),
            ("TRY AGAIN", "media_1797155301025_7debcf9f.png"),
        ]
        for label, fname in dlg_cases:
            dlg = _load_bgr(os.path.join(UPLOAD_DIR, fname))
            for (W, H) in ((1920, 1080), (1280, 720)):
                canvas = (cv2.resize(bg, (W, H)) * 0.35).astype(np.uint8)
                dw = int(W * 0.60)
                dh = int(round(dw * dlg.shape[0] / dlg.shape[1]))
                rd = cv2.resize(dlg, (dw, dh), interpolation=cv2.INTER_AREA)
                x0, y0 = (W - dw) // 2, (H - dh) // 2
                canvas[y0 : y0 + dh, x0 : x0 + dw] = rd
                st, pos = self.eye.detect_screen(canvas)
                self.assertEqual(
                    st, "CONNECTION_LOST",
                    f"Expected CONNECTION_LOST ({label}) on {W}x{H}, got {st}@{pos}",
                )
                self.assertTrue(x0 <= pos[0] <= x0 + dw // 2, f"{label} x={pos[0]} outside left half of dialog")
                self.assertTrue(y0 + dh // 2 <= pos[1] <= y0 + dh, f"{label} y={pos[1]} outside bottom half of dialog")

        # Zero false positives across all existing 14 images
        all_imgs = dict(self.flow_imgs)
        all_imgs.update({k: v for k, v in self.event_imgs.items()})
        all_imgs.update(self.ws_imgs)
        for tpl in ("templates/reload_button.png", "templates/try_again_button.png"):
            for name, img in all_imgs.items():
                found, pos = self.eye.find_template(img, tpl, custom_threshold=0.68)
                self.assertFalse(found, f"FALSE POSITIVE: {tpl} matched on {name} at {pos}")

    def test_detect_screen_speed_benchmark(self):
        all_imgs = (
            list(self.flow_imgs.items())
            + list(self.event_imgs.items())
            + list(self.ws_imgs.items())
        )
        # Warm up caches for each resolution
        for _, img in all_imgs:
            self.eye.detect_screen(img)

        timings = {}
        for name, img in all_imgs:
            t0 = time.perf_counter()
            self.eye.detect_screen(img)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            timings[name] = elapsed_ms

        avg_ms = sum(timings.values()) / len(timings)
        max_name = max(timings, key=timings.get)
        max_ms = timings[max_name]
        print(f"\n[BENCH] detect_screen ({len(all_imgs)} imgs) avg={avg_ms:.1f}ms, max={max_ms:.1f}ms ({max_name})")
        for k, v in timings.items():
            print(f"  - {k}: {v:.1f}ms")
        self.assertLess(avg_ms, 250.0, f"Average detect_screen latency {avg_ms:.1f}ms >= 250ms")
        self.assertLess(max_ms, 250.0, f"Max detect_screen latency {max_ms:.1f}ms ({max_name}) >= 250ms")


class TestADBController(unittest.TestCase):
    def setUp(self):
        os.chdir(ROOT_DIR)

    def test_landscape_size_sync_wm_size(self):
        from adb_controller import ADBController

        adb = ADBController.__new__(ADBController)
        adb.device_id = "127.0.0.1:5555"
        adb.preferred = None
        adb._screen_size = None

        fake_out = MagicMock(
            returncode=0,
            stdout=b"Physical size: 720x1280\nOverride size: 1080x1920\n",
            stderr=b"",
        )
        with patch("subprocess.run", return_value=fake_out):
            w, h = adb.get_screen_size()
        self.assertEqual((w, h), (1920, 1080))

    def test_size_sync_from_capture_bytes(self):
        from adb_controller import ADBController

        adb = ADBController.__new__(ADBController)
        adb.device_id = "127.0.0.1:5555"
        adb.preferred = None
        adb._screen_size = (1280, 720)

        img = np.zeros((473, 1024, 3), dtype=np.uint8)
        png_bytes = _encode_png(img)
        fake_res = MagicMock(returncode=0, stdout=png_bytes, stderr=b"")

        with patch("subprocess.run", return_value=fake_res):
            out = adb.capture_bytes()
        self.assertIsNotNone(out)
        self.assertEqual(adb._screen_size, (1024, 473))

    def test_tap_batch_canonical_fast_batching_and_stop(self):
        from adb_controller import ADBController

        adb = ADBController.__new__(ADBController)
        adb.device_id = "127.0.0.1:5555"
        adb.preferred = None
        adb._screen_size = (1280, 720)

        calls = []

        def fake_run(cmd, *args, **kwargs):
            calls.append(cmd)
            return MagicMock(returncode=0, stdout=b"", stderr=b"")

        points = [(100 + i * 20, 300) for i in range(16)]
        # stop_check returns True when it SHOULD stop; False = keep running
        with patch("subprocess.run", side_effect=fake_run):
            executed = adb.tap_batch_canonical(points, delay=0.02, stop_check=lambda: False)

        self.assertEqual(executed, 16)
        self.assertGreater(len(calls), 0)
        self.assertLess(len(calls), len(points), f"Expected batched calls, got {len(calls)} calls for {len(points)} taps")

        # Stop mid-batch (after 1 chunk)
        calls.clear()
        counter = {"n": 0}

        def stop_after_one():
            counter["n"] += 1
            return counter["n"] > 1

        with patch("subprocess.run", side_effect=fake_run):
            executed_stop = adb.tap_batch_canonical(points, delay=0.02, stop_check=stop_after_one)
        self.assertLess(len(calls), 2, f"stop_check did not abort tap_batch_canonical promptly: {len(calls)} calls")
        self.assertLess(executed_stop, len(points))

    def test_tap_batch_canonical_slow_interruptible(self):
        from adb_controller import ADBController

        adb = ADBController.__new__(ADBController)
        adb.device_id = "127.0.0.1:5555"
        adb.preferred = None
        adb._screen_size = (1280, 720)

        calls = []
        stop_flag = {"stop": False}

        def fake_run(cmd, *args, **kwargs):
            calls.append(cmd)
            stop_flag["stop"] = True
            return MagicMock(returncode=0, stdout=b"", stderr=b"")

        points = [(100, 300), (200, 300), (300, 300)]
        t0 = time.monotonic()
        with patch("subprocess.run", side_effect=fake_run):
            executed = adb.tap_batch_canonical(
                points, delay=2.0, stop_check=lambda: stop_flag["stop"]
            )
        elapsed = time.monotonic() - t0
        self.assertEqual(executed, 1)
        self.assertEqual(len(calls), 1)
        self.assertLess(elapsed, 0.5, f"Slow tap_batch did not stop instantly ({elapsed:.2f}s)")

    def test_zoom_out_protocol_b_center_anchored_and_cached(self):
        import re
        from adb_controller import ADBController

        adb = ADBController.__new__(ADBController)
        adb.device_id = "127.0.0.1:5555"
        adb.preferred = None
        adb._screen_size = (1280, 720)
        adb._touch_cache = {}

        getevent_out = (
            b"add device 1: /dev/input/event0\n"
            b"  name:     \"Power Button\"\n"
            b"  events:\n"
            b"    KEY (0001): 0074\n"
            b"add device 2: /dev/input/event2\n"
            b"  name:     \"Virtual Touch\"\n"
            b"  events:\n"
            b"    KEY (0001): 014a\n"
            b"    ABS (0003): 002f  : value 0, min 0, max 9, fuzz 0, flat 0, resolution 0\n"
            b"                0035  : value 0, min 0, max 32767, fuzz 0, flat 0, resolution 0\n"
            b"                0036  : value 0, min 0, max 32767, fuzz 0, flat 0, resolution 0\n"
            b"                0039  : value 0, min 0, max 65535, fuzz 0, flat 0, resolution 0\n"
            b"  input props:\n"
            b"    INPUT_PROP_DIRECT\n"
        )

        calls = []

        def fake_run(cmd, *args, **kwargs):
            calls.append(cmd)
            if "getevent" in cmd:
                return MagicMock(returncode=0, stdout=getevent_out, stderr=b"")
            return MagicMock(returncode=0, stdout=b"", stderr=b"")

        with patch("subprocess.run", side_effect=fake_run):
            ok1 = adb.zoom_out(steps=4, repeat=2)
            ok2 = adb.zoom_out(steps=4, repeat=1)

        self.assertTrue(ok1)
        self.assertTrue(ok2)

        # Discovery must run only once (cached per device_id)
        getevent_calls = [c for c in calls if "getevent" in c]
        self.assertEqual(len(getevent_calls), 1, f"Expected 1 cached getevent call, got {len(getevent_calls)}")

        # Inspect Protocol B sendevent payload from first zoom_out
        pinch_cmd = calls[1][-1]
        self.assertIn("sendevent /dev/input/event2 3 47 0", pinch_cmd)  # ABS_MT_SLOT 0
        self.assertIn("sendevent /dev/input/event2 3 47 1", pinch_cmd)  # ABS_MT_SLOT 1
        self.assertIn("sendevent /dev/input/event2 3 57 -1", pinch_cmd)  # release tracking id
        self.assertIn("sendevent /dev/input/event2 1 330 1", pinch_cmd)  # BTN_TOUCH down
        self.assertIn("sendevent /dev/input/event2 1 330 0", pinch_cmd)  # BTN_TOUCH up

        # Verify symmetric center-anchored pinch coordinates in first repeat
        # Parse slot -> (x, y) pairs across SYN_REPORT frames
        tokens = [p.strip() for p in pinch_cmd.split(";")]
        cur_slot = 0
        slot_xy = {0: [None, None], 1: [None, None]}
        frames = []
        for tok in tokens:
            m = re.match(r"sendevent\s+/dev/input/event2\s+(\d+)\s+(\d+)\s+(-?\d+)", tok)
            if not m:
                continue
            et, ec, ev = int(m.group(1)), int(m.group(2)), int(m.group(3))
            if et == 3 and ec == 47:
                cur_slot = ev
            elif et == 3 and ec == 53:
                slot_xy[cur_slot][0] = ev
            elif et == 3 and ec == 54:
                slot_xy[cur_slot][1] = ev
            elif et == 0 and ec == 0:
                if None not in slot_xy[0] and None not in slot_xy[1]:
                    frames.append((tuple(slot_xy[0]), tuple(slot_xy[1])))
                if len(frames) == 5:  # steps=4 => 5 frames in first repeat
                    break

        self.assertEqual(len(frames), 5)
        cx, cy = 32767 // 2, 32767 // 2
        dists = []
        for (x0, y0), (x1, y1) in frames:
            self.assertAlmostEqual((x0 + x1) / 2.0, cx, delta=1.5)
            self.assertAlmostEqual((y0 + y1) / 2.0, cy, delta=1.5)
            dists.append(((x1 - x0) ** 2 + (y1 - y0) ** 2) ** 0.5)
        # Distance between fingers must strictly decrease (pinch-in / zoom-out)
        for a, b in zip(dists, dists[1:]):
            self.assertGreater(a, b, f"Pinch distance did not shrink: {dists}")

        # Cache invalidation forces re-discovery
        adb._invalidate_touch_cache()
        with patch("subprocess.run", side_effect=fake_run):
            self.assertTrue(adb.zoom_out(steps=2, repeat=1))
        self.assertEqual(len([c for c in calls if "getevent" in c]), 2)

    def test_zoom_out_protocol_a_portrait_digitizer(self):
        import re
        from adb_controller import ADBController

        adb = ADBController.__new__(ADBController)
        adb.device_id = "emulator-5556"
        adb.preferred = None
        adb._screen_size = (1280, 720)
        adb._touch_cache = {}

        # Protocol A (no ABS_MT_SLOT) with portrait digitizer (max_x < max_y)
        getevent_proto_a = (
            b"add device 1: /dev/input/event4\n"
            b"  name:     \"Legacy MT\"\n"
            b"  events:\n"
            b"    KEY (0001): BTN_TOUCH\n"
            b"    ABS (0003): ABS_MT_POSITION_X : value 0, min 0, max 1080, fuzz 0, flat 0, resolution 0\n"
            b"                ABS_MT_POSITION_Y : value 0, min 0, max 1920, fuzz 0, flat 0, resolution 0\n"
            b"                ABS_MT_TRACKING_ID : value 0, min 0, max 10, fuzz 0, flat 0, resolution 0\n"
        )

        calls = []

        def fake_run(cmd, *args, **kwargs):
            calls.append(cmd)
            if "getevent" in cmd:
                return MagicMock(returncode=0, stdout=getevent_proto_a, stderr=b"")
            return MagicMock(returncode=0, stdout=b"", stderr=b"")

        with patch("subprocess.run", side_effect=fake_run):
            ok = adb.zoom_out(steps=4, repeat=1)

        self.assertTrue(ok)
        pinch_cmd = calls[1][-1]
        self.assertIn("sendevent /dev/input/event4 0 2 0", pinch_cmd)   # SYN_MT_REPORT
        self.assertNotIn("sendevent /dev/input/event4 3 47 ", pinch_cmd)  # no ABS_MT_SLOT

        # Verify coordinates stay symmetric around portrait digitizer center (540, 960)
        xs = [int(m) for m in re.findall(r"sendevent /dev/input/event4 3 53 (\d+)", pinch_cmd)]
        ys = [int(m) for m in re.findall(r"sendevent /dev/input/event4 3 54 (\d+)", pinch_cmd)]
        self.assertEqual(len(xs), 10)  # 5 frames * 2 fingers
        self.assertEqual(len(ys), 10)
        for i in range(0, len(xs), 2):
            self.assertAlmostEqual((xs[i] + xs[i + 1]) / 2.0, 540.0, delta=1.5)
            self.assertAlmostEqual((ys[i] + ys[i + 1]) / 2.0, 960.0, delta=1.5)
        self.assertGreater(abs(xs[1] - xs[0]), abs(xs[-1] - xs[-2]))
        self.assertGreater(abs(ys[1] - ys[0]), abs(ys[-1] - ys[-2]))

    def test_zoom_out_fallback_when_no_touch_device(self):
        from adb_controller import ADBController

        adb = ADBController.__new__(ADBController)
        adb.device_id = "emulator-5558"
        adb.preferred = None
        adb._screen_size = (1280, 720)
        adb._touch_cache = {}

        no_touch_out = (
            b"add device 1: /dev/input/event0\n"
            b"  name:     \"AT Keyboard\"\n"
            b"  events:\n"
            b"    KEY (0001): 0001 0002\n"
        )
        calls = []

        def fake_run(cmd, *args, **kwargs):
            calls.append(cmd)
            if "getevent" in cmd:
                return MagicMock(returncode=0, stdout=no_touch_out, stderr=b"")
            return MagicMock(returncode=0, stdout=b"", stderr=b"")

        with patch("subprocess.run", side_effect=fake_run):
            ok = adb.zoom_out()

        self.assertFalse(ok)
        keyevents = [c for c in calls if "keyevent" in c and "169" in c]
        self.assertEqual(len(keyevents), 2, f"Expected 2 fallback keyevent 169 calls, got {calls}")


class TestAttackLogic(unittest.TestCase):
    def setUp(self):
        os.chdir(ROOT_DIR)

    def _make_mock_ui(self, bot_running=True):
        ui = MagicMock()
        ui.bot_running = bot_running
        ui.logs = []
        ui.log.side_effect = lambda msg: ui.logs.append(msg)
        return ui

    def test_update_coords_live(self):
        from attack_logic import AttackLogic

        adb = MagicMock()
        logic = AttackLogic(adb)
        logic.update_coords({"slot_base_x": 300, "slot_spacing_x": 95, "slot_y": 650})
        self.assertEqual(logic.coords["slot_base_x"], 300)
        self.assertEqual(logic.coords["slot_spacing_x"], 95)
        self.assertEqual(logic.coords["slot_y"], 650)

    def test_instant_stop_mid_phase1(self):
        from attack_logic import AttackLogic

        adb = MagicMock()
        ui = self._make_mock_ui(bot_running=True)
        eye = MagicMock()
        eye.detect_screen.return_value = ("IN_BATTLE", (100, 300))

        clicked_slots = []

        def fake_click_canonical(x, y, **kwargs):
            clicked_slots.append((x, y))
            # Flip bot_running False right after Phase 1 slot selection!
            ui.bot_running = False

        adb.click_canonical.side_effect = fake_click_canonical
        adb.tap_batch_canonical.side_effect = lambda *a, **kw: None

        logic = AttackLogic(adb)
        target = {
            "slots": [
                {"type": "Troops", "qty": "5", "pattern": "Troops_110", "interval": "0.05s"},
                {"type": "Hero", "qty": "1", "pattern": "Hero_751", "interval": "0.1s"},
                {"type": "Spell", "qty": "2", "pattern": "Spell_152", "interval": "0.1s"},
            ],
            "surrender": "60s",
            "ability_delay": "20s",
        }
        res = logic.deploy_dynamic(target, eye, ui)
        self.assertFalse(res)
        # Only slot 0 (Phase 1) should have been clicked; Phase 2 Hero & Phase 3 Spell must NOT be clicked
        self.assertEqual(len(clicked_slots), 1, f"Expected stop after 1 slot click, got {clicked_slots}")

    def test_hero_ability_measured_from_hero_deployed_at(self):
        from attack_logic import AttackLogic

        adb = MagicMock()
        ui = self._make_mock_ui(bot_running=True)
        eye = MagicMock()

        # Make Phase 1 take 0.5s, then Phase 2 deploys Hero at t~0.8s.
        # With ability_delay="1s", ability MUST fire >= 1s AFTER hero_deployed_at, NOT from t=0!
        events = []
        t0 = time.monotonic()

        def fake_tap_batch(points, delay=0.0, **kwargs):
            if len(events) <= 2:
                time.sleep(0.55)
            events.append(("tap_batch", time.monotonic() - t0))

        def fake_click_canonical(x, y, **kwargs):
            events.append(("click", x, y, time.monotonic() - t0))

        adb.tap_batch_canonical.side_effect = fake_tap_batch
        adb.click_canonical.side_effect = fake_click_canonical
        adb.capture_screen.return_value = np.zeros((473, 1024, 3), dtype=np.uint8)

        def fake_detect(img):
            if any("ability" in m.lower() or "skill" in m.lower() for m in ui.logs):
                return ("BATTLE_END", (512, 400))
            return ("IN_BATTLE", (100, 300))

        eye.detect_screen.side_effect = fake_detect
        eye.find_template.side_effect = lambda img, tpl, *a, **kw: (
            (True, (512, 400))
            if "return_home" in tpl and any("ability" in m.lower() or "skill" in m.lower() for m in ui.logs)
            else (False, (0, 0))
        )

        logic = AttackLogic(adb)
        target = {
            "slots": [
                {"type": "Troops", "qty": "2", "pattern": "Troops_110", "interval": "0.05"},
                {"type": "Hero", "qty": "1", "pattern": "Hero_751", "interval": "0.05"},
            ],
            "surrender": "Off",
            "ability_delay": "1s",
        }

        def guard():
            time.sleep(8.0)
            ui.bot_running = False

        threading.Thread(target=guard, daemon=True).start()
        logic.deploy_dynamic(target, eye, ui)

        # Find Hero deploy double-click (2 clicks on Hero slot) and Hero ability click (3rd click on Hero slot)
        slot_y = logic.coords["slot_y"]
        hero_x = logic.coords["slot_base_x"] + 1 * logic.coords["slot_spacing_x"]
        hero_clicks = [e for e in events if e[0] == "click" and abs(e[1] - hero_x) <= 15 and abs(e[2] - slot_y) <= 15]
        self.assertGreaterEqual(
            len(hero_clicks),
            3,
            f"Expected Hero double-click select + Hero ability click (3+ clicks), got {hero_clicks} (logs={ui.logs})",
        )
        # hero_deployed_at is right after Phase 2 tap_batch completes (~after 2nd hero_click)
        hero_select_t = hero_clicks[1][3]
        ability_t = hero_clicks[-1][3]
        delta = ability_t - hero_select_t
        self.assertGreaterEqual(
            delta,
            0.95,
            f"Hero ability fired too early ({delta:.2f}s after hero select; select_t={hero_select_t:.2f}s, ability_t={ability_t:.2f}s)",
        )

    def test_surrender_template_first_and_modal_retry(self):
        from attack_logic import AttackLogic

        adb = MagicMock()
        ui = self._make_mock_ui(bot_running=True)
        eye = MagicMock()

        dummy_frame = np.zeros((473, 1024, 3), dtype=np.uint8)
        adb.capture_screen.return_value = dummy_frame

        # Sequence:
        # 1. find_template(surrender_button) -> True (90, 350)
        # 2. find_template(surrender_okay) attempt 1 -> True (620, 300)
        # 3. detect_screen verify -> SURRENDER_MODAL (triggers retry!)
        # 4. find_template(surrender_okay) attempt 2 -> True (620, 300)
        def fake_find(img, tpl, *a, **kw):
            if "surrender_button" in tpl:
                return (True, (90, 350))
            if "surrender_okay" in tpl:
                return (True, (620, 300))
            return (False, (0, 0))

        eye.find_template.side_effect = fake_find
        eye.detect_screen.return_value = ("SURRENDER_MODAL", (620, 300))

        logic = AttackLogic(adb)
        with patch("time.sleep", return_value=None):
            ok = logic._perform_surrender(eye, ui, 60)

        self.assertTrue(ok)
        clicks = [c.args for c in adb.click.call_args_list]
        self.assertEqual(clicks, [(90, 350), (620, 300), (620, 300)])
        adb.click_canonical.assert_not_called()

    def test_spells_pattern_resolution_and_phase3_deploy_with_legacy_compat(self):
        from attack_logic import AttackLogic

        # Pattern path resolution for new "Spells" and legacy "Spell", "Naga", "Balloon"
        self.assertEqual(
            os.path.normpath(AttackLogic._resolve_pattern_path("Spells", "Spell_152")),
            os.path.normpath("strategies/Spell/Spell_152.json"),
        )
        self.assertEqual(
            os.path.normpath(AttackLogic._resolve_pattern_path("Spell", "Spell_152")),
            os.path.normpath("strategies/Spell/Spell_152.json"),
        )
        self.assertEqual(
            os.path.normpath(AttackLogic._resolve_pattern_path("Naga", "Troops_110")),
            os.path.normpath("strategies/Troops/Troops_110.json"),
        )
        self.assertEqual(
            os.path.normpath(AttackLogic._resolve_pattern_path("Balloon", "Troops_110")),
            os.path.normpath("strategies/Troops/Troops_110.json"),
        )

        # Verify Phase 3 deploys "Spells" (plus legacy "Spell", "Naga", "Balloon")
        adb = MagicMock()
        ui = self._make_mock_ui(bot_running=True)
        eye = MagicMock()
        adb.capture_screen.return_value = np.zeros((473, 1024, 3), dtype=np.uint8)
        eye.find_template.return_value = (False, (0, 0))
        eye.detect_screen.return_value = ("BATTLE_END", (512, 400))

        selected_x = []
        adb.click_canonical.side_effect = lambda x, y, **kw: selected_x.append(x)
        adb.tap_batch_canonical.return_value = 1

        logic = AttackLogic(adb)
        target = {
            "slots": [
                {"type": "Naga", "qty": "1", "pattern": "Troops_110", "interval": "0"},
                {"type": "Balloon", "qty": "1", "pattern": "Troops_110", "interval": "0"},
                {"type": "Hero", "qty": "1", "pattern": "Hero_751", "interval": "0"},
                {"type": "Spells", "qty": "1", "pattern": "Spell_152", "interval": "0"},
                {"type": "Spell", "qty": "1", "pattern": "Spell_152", "interval": "0"},
            ],
            "surrender": "Off",
            "ability_delay": "Off",
        }
        with patch("time.sleep", return_value=None):
            res = logic.deploy_dynamic(target, eye, ui)

        self.assertTrue(res)
        # All 5 slots must have deployed (Naga + Balloon in Phase 1, Hero in Phase 2, Spells + Spell in Phase 3)
        self.assertEqual(adb.tap_batch_canonical.call_count, 5)
        self.assertTrue(any("FASE 3" in m for m in ui.logs), f"Phase 3 log missing: {ui.logs}")
        # Verify ordering: slots 0 & 1 (Troops/Naga/Balloon) before slot 2 (Hero) before slots 3 & 4 (Spells/Spell)
        base_x = logic.coords["slot_base_x"]
        spc = logic.coords["slot_spacing_x"]
        slot_indices = [round((x - base_x) / spc) for x in selected_x]
        # Each slot is double-clicked; deduplicate consecutive identical indices
        order = []
        for idx in slot_indices:
            if not order or order[-1] != idx:
                order.append(idx)
        self.assertEqual(order, [0, 1, 2, 3, 4], f"Unexpected deploy phase order: {order}")

    def test_per_slot_calibration_exact_coords_and_limit_in_attack_logic(self):
        import json
        from attack_logic import MAX_CALIB_SLOTS, AttackLogic

        self.assertEqual(MAX_CALIB_SLOTS, 30)

        adb = MagicMock()
        clicked = []
        adb.click_canonical.side_effect = lambda x, y: clicked.append((x, y))
        adb.tap_batch_canonical.return_value = True
        adb.capture_screen.return_value = None

        eye = MagicMock()
        eye.detect_screen.return_value = ("BATTLE_END", None)

        # Calibrate only 3 slots with distinct non-linear coordinates (loaded as JSON string)
        cal_pts = [(120, 640), (260, 655), (410, 665)]
        logic = AttackLogic(adb, coords={"slot_coords": json.dumps(cal_pts)})
        self.assertEqual(logic.slot_coords, cal_pts)
        self.assertEqual(logic.get_slot_position(0), (120, 640))
        self.assertEqual(logic.get_slot_position(2), (410, 665))
        self.assertIsNone(logic.get_slot_position(3))

        ui = self._make_mock_ui(bot_running=True)
        # Configure 5 slots, where S4 (Hero) and S5 (Spells) are beyond calibrated count (3)
        target = {
            "slots": [
                {"type": "Troops", "qty": "1", "pattern": "Troops_110", "interval": "0"},
                {"type": "Hero", "qty": "1", "pattern": "Hero_751", "interval": "0"},
                {"type": "Spells", "qty": "1", "pattern": "Spell_152", "interval": "0"},
                {"type": "Hero", "qty": "1", "pattern": "Hero_751", "interval": "0"},
                {"type": "Spells", "qty": "1", "pattern": "Spell_152", "interval": "0"},
            ],
            "surrender": "0s",
            "ability_delay": "0s",
        }
        with patch("time.sleep", return_value=None):
            res = logic.deploy_dynamic(target, eye, ui)

        self.assertTrue(res)
        # Only S1, S2, S3 should deploy (S4 & S5 strictly skipped)
        self.assertEqual(adb.tap_batch_canonical.call_count, 3)
        self.assertTrue(any("Skip Slot 4" in m for m in ui.logs), f"Expected Skip Slot 4 log: {ui.logs}")
        self.assertTrue(any("Skip Slot 5" in m for m in ui.logs), f"Expected Skip Slot 5 log: {ui.logs}")

        # Verify slot clicks hit exact calibrated coordinates (+/-4px jitter) and NEVER clicked S4/S5
        slot_clicks = [pt for pt in clicked if pt[1] >= 620]
        # 2 clicks each for S1, S2, S3 + 1 Hero ability click for S2 = 7 clicks
        self.assertEqual(len(slot_clicks), 7, f"Unexpected slot clicks: {slot_clicks}")
        for x, y in slot_clicks[:2]:
            self.assertAlmostEqual(x, 120, delta=5)
            self.assertAlmostEqual(y, 640, delta=5)
        for x, y in slot_clicks[2:4]:
            self.assertAlmostEqual(x, 260, delta=5)
            self.assertAlmostEqual(y, 655, delta=5)
        for x, y in slot_clicks[4:6]:
            self.assertAlmostEqual(x, 410, delta=5)
            self.assertAlmostEqual(y, 665, delta=5)
        # Hero Ability click must target S2 (260, 655) and skip uncalibrated Hero S4
        self.assertAlmostEqual(slot_clicks[6][0], 260, delta=5)
        self.assertAlmostEqual(slot_clicks[6][1], 655, delta=5)

        # Verify 40-point payload is capped at MAX_CALIB_SLOTS (30)
        logic.update_coords({"slot_coords": [[100 + i * 20, 650] for i in range(40)]})
        self.assertEqual(len(logic.slot_coords), 30)
        self.assertIsNotNone(logic.get_slot_position(29))
        self.assertIsNone(logic.get_slot_position(30))

        # Clearing slot_coords restores linear fallback
        logic.update_coords({"slot_coords": []})
        self.assertEqual(logic.slot_coords, [])
        self.assertIsNotNone(logic.get_slot_position(12))

    def test_handle_pick_reward_focus_and_random_default_and_calibrated(self):
        import json
        from attack_logic import MAX_REWARD_POINTS, REWARD_CARD_CENTERS, AttackLogic

        self.assertEqual(MAX_REWARD_POINTS, 3)
        self.assertEqual(REWARD_CARD_CENTERS, [(390, 378), (648, 378), (906, 378)])

        adb = MagicMock()
        ui = self._make_mock_ui(bot_running=True)
        logic = AttackLogic(adb)

        # 1. Default Focus -> clicks near Card 1 (390, 378) +/- 8px
        rx, ry = logic.handle_pick_reward("Focus", ui)
        self.assertAlmostEqual(rx, 390, delta=8)
        self.assertAlmostEqual(ry, 378, delta=8)
        adb.click_canonical.assert_called_with(rx, ry)

        # 2. Custom calibrated single point in Focus mode
        logic.update_coords({"reward_coords": [[510, 415]]})
        self.assertEqual(logic.reward_coords, [(510, 415)])
        self.assertEqual(logic.coords["reward_x"], 510)
        self.assertEqual(logic.coords["reward_y"], 415)
        rx2, ry2 = logic.handle_pick_reward("Focus", ui)
        self.assertAlmostEqual(rx2, 510, delta=8)
        self.assertAlmostEqual(ry2, 415, delta=8)

        # 3. Random mode with <2 calibrated points falls back to 3 default card centers
        seen_default_cards = set()
        for _ in range(40):
            x, y = logic.handle_pick_reward("Random", ui)
            matched = [
                idx
                for idx, (cx, cy) in enumerate(REWARD_CARD_CENTERS)
                if abs(x - cx) <= 8 and abs(y - cy) <= 8
            ]
            self.assertEqual(len(matched), 1, f"Random click {(x, y)} not near any default card")
            seen_default_cards.add(matched[0])
        self.assertGreaterEqual(len(seen_default_cards), 2)

        # 4. Calibrated 3 custom points (5 passed -> capped at 3) in Random & localized "Acak" mode
        custom_cards = [[350, 390], [640, 395], [920, 400], [100, 100], [200, 200]]
        logic.update_coords({"reward_coords": json.dumps(custom_cards)})
        self.assertEqual(logic.reward_coords, [(350, 390), (640, 395), (920, 400)])
        seen_custom = set()
        for _ in range(40):
            x, y = logic.handle_pick_reward("Acak", ui)
            matched = [
                idx
                for idx, (cx, cy) in enumerate(logic.reward_coords)
                if abs(x - cx) <= 8 and abs(y - cy) <= 8
            ]
            self.assertEqual(len(matched), 1, f"Calibrated random click {(x, y)} outside custom cards")
            seen_custom.add(matched[0])
        self.assertGreaterEqual(len(seen_custom), 2)

    def test_phase4_pick_reward_auto_dismiss_and_event_end_break(self):
        from attack_logic import AttackLogic

        adb = MagicMock()
        ui = self._make_mock_ui(bot_running=True)
        eye = MagicMock()

        dummy_frame = np.zeros((473, 1024, 3), dtype=np.uint8)
        adb.capture_screen.return_value = dummy_frame
        adb.tap_batch_canonical.return_value = 1

        # Phase 4 checks: 1st sees PICK_REWARD (dismiss & continue), 2nd sees IN_BATTLE, 3rd sees EVENT_CHEST (break!)
        detect_seq = [
            ("PICK_REWARD", (517, 100)),
            ("IN_BATTLE", (100, 300)),
            ("EVENT_CHEST", (512, 266)),
        ]
        detect_idx = {"i": 0}

        def fake_detect(_img):
            i = detect_idx["i"]
            detect_idx["i"] += 1
            return detect_seq[min(i, len(detect_seq) - 1)]

        eye.detect_screen.side_effect = fake_detect

        # Advance fake clock by 2.5s on each time.time() call so Phase 4 polls immediately
        fake_now = {"t": 1000.0}

        def advance_time():
            fake_now["t"] += 2.5
            return fake_now["t"]

        logic = AttackLogic(adb, coords={"reward_coords": [[400, 380], [650, 380], [900, 380]]})
        reward_calls = []
        orig_handle = logic.handle_pick_reward

        def spy_handle(mode="Focus", ui=None):
            res = orig_handle(mode=mode, ui=ui)
            reward_calls.append((mode, res))
            return res

        logic.handle_pick_reward = spy_handle

        target = {
            "slots": [{"type": "Troops", "qty": "1", "pattern": "Troops_110", "interval": "0"}],
            "surrender": "Off",
            "ability_delay": "Off",
            "reward_mode": "Random",
        }
        with (
            patch("attack_logic.time.time", side_effect=advance_time),
            patch("attack_logic.time.sleep", return_value=None),
        ):
            ok = logic.deploy_dynamic(target, eye, ui)

        self.assertTrue(ok)
        self.assertEqual(len(reward_calls), 1, f"Expected 1 mid-battle PICK_REWARD dismissal, got {reward_calls}")
        self.assertEqual(reward_calls[0][0], "Random")
        self.assertEqual(detect_idx["i"], 3, "Phase 4 must continue past PICK_REWARD and break on EVENT_CHEST")
        self.assertTrue(any("EVENT_CHEST" in m for m in ui.logs), f"Expected EVENT_CHEST break log: {ui.logs}")

        # Also verify _perform_surrender dismisses PICK_REWARD right before Surrender
        adb2 = MagicMock()
        adb2.capture_screen.return_value = dummy_frame
        ui2 = self._make_mock_ui(bot_running=True)
        eye2 = MagicMock()
        eye2.detect_screen.side_effect = [
            ("PICK_REWARD", (517, 100)),
            ("BATTLE_END", (512, 400)),
        ]
        eye2.find_template.side_effect = lambda img, tpl, *a, **kw: (
            (True, (90, 350)) if "surrender_button" in tpl
            else ((True, (620, 300)) if "surrender_okay" in tpl else (False, (0, 0)))
        )
        logic2 = AttackLogic(adb2)
        with patch("attack_logic.time.sleep", return_value=None):
            res_sur = logic2._perform_surrender(eye2, ui2, 60, reward_mode="Focus")
        self.assertTrue(res_sur)
        self.assertEqual(adb2.click_canonical.call_count, 1)  # dismissed PICK_REWARD via click_canonical
        self.assertEqual([c.args for c in adb2.click.call_args_list], [(90, 350), (620, 300)])

    def test_perform_surrender_clicks_end_battle_button_after_1_star(self):
        """After 1+ star, red button changes from Surrender to End Battle; _perform_surrender must match it."""
        from attack_logic import AttackLogic

        adb = MagicMock()
        adb.capture_screen.return_value = _load_bgr(WORKSPACE_IMAGES["screen"])
        ui = self._make_mock_ui(bot_running=True)
        eye = MagicMock()
        eye.detect_screen.side_effect = [
            ("IN_BATTLE", (89, 536)),
            ("BATTLE_END", (512, 400)),
        ]

        def fake_find(img, tpl, *a, **kw):
            if "end_battle_button" in tpl:
                return (True, (89, 536))
            if "surrender_okay" in tpl:
                return (True, (620, 300))
            return (False, (0, 0))

        eye.find_template.side_effect = fake_find
        logic = AttackLogic(adb)
        with patch("attack_logic.time.sleep", return_value=None):
            ok = logic._perform_surrender(eye, ui, 40)

        self.assertTrue(ok)
        self.assertEqual([c.args for c in adb.click.call_args_list], [(89, 536), (620, 300)])
        adb.click_canonical.assert_not_called()

    def test_hero_ability_blocked_by_pick_reward_clears_and_retries(self):
        """If Pick a Reward pops up right before or during Hero Ability (20s),
        AttackLogic must close Pick a Reward first and execute/re-execute Hero Ability."""
        from attack_logic import AttackLogic

        # Case A: Pick a Reward is ALREADY open right when ability timer (20s) fires
        adb = MagicMock()
        clicks = []
        adb.click_canonical.side_effect = lambda x, y: clicks.append((x, y))
        adb.tap_batch_canonical.return_value = True
        dummy = np.zeros((579, 1024, 3), dtype=np.uint8)
        adb.capture_screen.return_value = dummy

        eye = MagicMock()
        # Pre-check #1 -> True (popup open), Pre-check #2 (verify closed) -> False, Post-check -> False
        pick_seq = iter([True, False, False])
        eye.find_template.side_effect = lambda img, tpl, *a, **kw: (
            (next(pick_seq, False), (517, 100)) if "pick_reward" in tpl else (False, (0, 0))
        )
        eye.detect_screen.return_value = ("BATTLE_END", (512, 400))

        fake_t = {"v": 100.0}

        def tick_time():
            fake_t["v"] += 0.1
            return fake_t["v"]

        ui = self._make_mock_ui(bot_running=True)
        logic = AttackLogic(adb, coords={"slot_coords": [(200, 650)], "reward_x": 390, "reward_y": 378})
        target = {
            "slots": [{"type": "Hero", "qty": "1", "pattern": "Hero_751", "interval": "0"}],
            "surrender": "Off",
            "ability_delay": "0s",
            "reward_mode": "Focus",
        }
        with (
            patch("attack_logic.time.time", side_effect=tick_time),
            patch("attack_logic.time.sleep", return_value=None),
        ):
            ok = logic.deploy_dynamic(target, eye, ui)

        self.assertTrue(ok)
        # Clicks: 2x Hero deploy (200,650), THEN reward dismiss (390,378), THEN Hero ability (200,650)
        self.assertEqual(len(clicks), 4, f"Expected [deploy, deploy, reward, ability], got {clicks}")
        self.assertAlmostEqual(clicks[2][0], 390, delta=10)
        self.assertAlmostEqual(clicks[2][1], 378, delta=10)
        self.assertAlmostEqual(clicks[3][0], 200, delta=6)
        self.assertAlmostEqual(clicks[3][1], 650, delta=6)

        # Case B: Pick a Reward pops up DURING Hero Ability clicks -> post-check dismisses & re-triggers ult!
        adb2 = MagicMock()
        clicks2 = []
        adb2.click_canonical.side_effect = lambda x, y: clicks2.append((x, y))
        adb2.tap_batch_canonical.return_value = True
        adb2.capture_screen.return_value = dummy

        eye2 = MagicMock()
        # Pre-check -> False (clean), Post-check #1 -> True (popup appeared mid-ult!), Post-check #2 -> False
        pick_seq2 = iter([False, True, False])
        eye2.find_template.side_effect = lambda img, tpl, *a, **kw: (
            (next(pick_seq2, False), (517, 100)) if "pick_reward" in tpl else (False, (0, 0))
        )
        eye2.detect_screen.return_value = ("BATTLE_END", (512, 400))

        fake_t2 = {"v": 200.0}
        ui2 = self._make_mock_ui(bot_running=True)
        logic2 = AttackLogic(adb2, coords={"slot_coords": [(200, 650)], "reward_x": 390, "reward_y": 378})
        with (
            patch("attack_logic.time.time", side_effect=lambda: (fake_t2.__setitem__("v", fake_t2["v"] + 0.1) or fake_t2["v"])),
            patch("attack_logic.time.sleep", return_value=None),
        ):
            ok2 = logic2.deploy_dynamic(target, eye2, ui2)

        self.assertTrue(ok2)
        # Clicks: 2x deploy, 1st ult attempt, reward dismiss (390,378), RE-TRIGGERED ult (200,650)
        self.assertEqual(len(clicks2), 5, f"Expected [dep, dep, ult1, reward, ult2], got {clicks2}")
        self.assertAlmostEqual(clicks2[3][0], 390, delta=10)
        self.assertAlmostEqual(clicks2[4][0], 200, delta=6)
        self.assertTrue(any("mengaktifkan ulang" in m for m in ui2.logs), f"Missing re-trigger log: {ui2.logs}")

    def test_mid_deploy_pick_reward_dismisses_and_reexecutes_blocked_slot(self):
        """If Pick a Reward appears mid-deployment (>1.5s) while placing Spells, AttackLogic
        closes the popup and automatically re-executes that blocked Spell slot (while Hero never post-retries)."""
        from attack_logic import AttackLogic

        adb = MagicMock()
        adb.tap_batch_canonical.return_value = True
        adb.capture_screen.return_value = np.zeros((473, 1024, 3), dtype=np.uint8)
        eye = MagicMock()
        # Timeline:
        # start_time=0; Hero pre-check (t=2.0) -> False (no post-check for Hero!)
        # Spell pre-check (t=3.0) -> False; Spell deploys; Spell post-check (t=4.0) -> True (popup!), then False -> RE-EXECUTES Spell!
        pick_seq = iter([False, False, True, False])
        eye.find_template.side_effect = lambda img, tpl, *a, **kw: (
            (next(pick_seq, False), (517, 100)) if "pick_reward" in tpl else (False, (0, 0))
        )
        eye.detect_screen.return_value = ("BATTLE_END", (512, 400))

        fake_t = {"v": 0.0}

        def step_time():
            cur = fake_t["v"]
            fake_t["v"] += 3.5
            return cur

        ui = self._make_mock_ui(bot_running=True)
        logic = AttackLogic(adb, coords={"slot_coords": [(200, 650), (300, 650)], "reward_x": 390, "reward_y": 378})
        target = {
            "slots": [
                {"type": "Hero", "qty": "1", "pattern": "Hero_751", "interval": "0"},
                {"type": "Spells", "qty": "2", "pattern": "Spell_152", "interval": "0"},
            ],
            "surrender": "Off",
            "ability_delay": "Off",
            "reward_mode": "Focus",
        }
        with (
            patch("attack_logic.time.time", side_effect=step_time),
            patch("attack_logic.time.sleep", return_value=None),
        ):
            ok = logic.deploy_dynamic(target, eye, ui)

        self.assertTrue(ok)
        # 1 tap_batch for Hero + 2 tap_batch for Spells (initial blocked + automatic retry after Pick a Reward!)
        self.assertEqual(adb.tap_batch_canonical.call_count, 3)
        self.assertTrue(any("mengeksekusi ulang" in m for m in ui.logs), f"Missing slot retry log: {ui.logs}")

    def test_surrender_eaten_by_pick_reward_reclicks_end_battle_and_okay(self):
        """If Pick a Reward eats the first End Battle click, _perform_surrender dismisses
        Pick a Reward, re-clicks End Battle, and then clicks Okay."""
        from attack_logic import AttackLogic

        adb = MagicMock()
        dummy = np.zeros((579, 1024, 3), dtype=np.uint8)
        adb.capture_screen.return_value = dummy
        ui = self._make_mock_ui(bot_running=True)
        eye = MagicMock()

        # Sequence of detect_screen calls:
        # 1. Pre-check -> IN_BATTLE (clicks End Battle #1, gets eaten by simultaneous popup)
        # 2. Step 2 (attempt 0, no surrender_okay found) -> PICK_REWARD (dismisses popup!)
        # 3. Verify after Okay -> BATTLE_END
        eye.detect_screen.side_effect = [
            ("IN_BATTLE", (89, 536)),
            ("PICK_REWARD", (517, 100)),
            ("BATTLE_END", (512, 400)),
        ]
        # surrender_okay appears ONLY on the 3rd check (after re-clicking End Battle)
        ok_calls = {"n": 0}

        def fake_find(img, tpl, *a, **kw):
            if "end_battle_button" in tpl:
                return (True, (89, 536))
            if "surrender_okay" in tpl:
                ok_calls["n"] += 1
                return (True, (620, 300)) if ok_calls["n"] >= 3 else (False, (0, 0))
            return (False, (0, 0))

        eye.find_template.side_effect = fake_find
        logic = AttackLogic(adb)
        with patch("attack_logic.time.sleep", return_value=None):
            ok = logic._perform_surrender(eye, ui, 40, reward_mode="Focus")

        self.assertTrue(ok)
        # Dismissed PICK_REWARD once via click_canonical, clicked End Battle twice + Okay once
        self.assertEqual(adb.click_canonical.call_count, 1)
        self.assertEqual(
            [c.args for c in adb.click.call_args_list],
            [(89, 536), (89, 536), (620, 300)],
        )

    def test_pick_reward_dynamic_banner_cards_and_non_repeating_random(self):
        from attack_logic import AttackLogic

        # 1. Dynamic banner-relative 3 cards on 16:9 (1024x579) match exact Image 4 card centers (~389, ~649, ~907)
        cards_169 = AttackLogic._compute_dynamic_reward_cards((517, 100), (579, 1024, 3))
        self.assertEqual(len(cards_169), 3)
        self.assertAlmostEqual(cards_169[0][0], 389, delta=10)
        self.assertAlmostEqual(cards_169[1][0], 646, delta=10)
        self.assertAlmostEqual(cards_169[2][0], 904, delta=10)
        self.assertAlmostEqual(cards_169[1][1], 380, delta=10)

        # 2. On 21:9 (1024x473), cards automatically stay tighter around center (not drifting off-card!)
        cards_219 = AttackLogic._compute_dynamic_reward_cards((512, 82), (473, 1024, 3))
        self.assertGreater(cards_219[0][0], cards_169[0][0])
        self.assertLess(cards_219[2][0], cards_169[2][0])

        # 3. Non-repeating Random mode never picks the same card index twice in a row
        adb = MagicMock()
        logic = AttackLogic(adb, coords={"reward_coords": [[390, 378], [648, 378], [906, 378]]})
        seen_indices = []
        for _ in range(12):
            logic.handle_pick_reward("Acak")
            seen_indices.append(logic._last_reward_idx)
        for a, b in zip(seen_indices, seen_indices[1:]):
            self.assertNotEqual(a, b, f"Random reward repeated same card back-to-back: {seen_indices}")
        self.assertGreaterEqual(len(set(seen_indices)), 2)


class TestBotEngine(unittest.TestCase):
    def setUp(self):
        os.chdir(ROOT_DIR)

    def _make_fake_ui(self, settings, eye, adb, logic):
        ui = MagicMock()
        ui.bot_running = True
        ui.eye = eye
        ui.adb = adb
        ui.logic = logic
        ui.logs = []
        ui.states = []
        ui.stats = {"attacks": 0, "skips": 0, "gold": 0, "elixir": 0, "dark": 0}
        ui.stopped_reasons = []

        ui.log.side_effect = lambda msg: ui.logs.append(msg)
        ui.set_engine_state.side_effect = lambda s: ui.states.append(s)

        def upd(attacks=0, skips=0, gold=0, elixir=0, dark=0):
            ui.stats["attacks"] += attacks
            ui.stats["skips"] += skips
            ui.stats["gold"] += gold
            ui.stats["elixir"] += elixir
            ui.stats["dark"] += dark

        ui.update_stats.side_effect = upd

        def on_stop(reason=""):
            ui.stopped_reasons.append(reason)
            ui.bot_running = False

        ui.on_bot_stopped.side_effect = on_stop
        ui.get_current_settings.side_effect = lambda: dict(settings)
        return ui

    def test_cloud_safety_zero_targets(self):
        from main import BotEngine
        from vision import Vision

        eye = Vision(threshold=0.7)
        adb = MagicMock()
        adb.device_id = "mock-1"
        adb.get_screen_size.return_value = (1280, 720)
        cloud_img = np.full((720, 1280, 3), 240, dtype=np.uint8)
        adb.capture_screen.return_value = cloud_img

        logic = MagicMock()
        settings = {
            "min_gold": 0,
            "min_elixir": 0,
            "min_dark": 0,
            "loot_mode": "AND",
            "slots": [],
            "surrender": "60s",
            "ability_delay": "20s",
            "max_attacks": 0,
        }
        ui = self._make_fake_ui(settings, eye, adb, logic)
        engine = BotEngine(ui)
        engine.STATE = "SEARCHING"
        with patch("time.sleep", return_value=None):
            for _ in range(10):
                engine._tick()

        logic.deploy_dynamic.assert_not_called()
        self.assertNotIn("ATTACKING", ui.states)

    def test_loot_filter_modes(self):
        from main import evaluate_loot

        # AND mode
        self.assertTrue(evaluate_loot(500000, 400000, 3000, 300000, 300000, 2000, "AND"))
        self.assertFalse(evaluate_loot(500000, 100000, 3000, 300000, 300000, 2000, "AND"))
        self.assertTrue(evaluate_loot(500000, 100000, 0, 300000, 0, 0, "AND"))
        self.assertTrue(evaluate_loot(100, 100, 0, 0, 0, 0, "AND"))

        # OR mode
        self.assertTrue(evaluate_loot(500000, 100000, 0, 300000, 300000, 2000, "OR"))
        self.assertFalse(evaluate_loot(100000, 100000, 500, 300000, 300000, 2000, "OR"))
        self.assertTrue(evaluate_loot(0, 0, 0, 0, 0, 0, "OR"))

        # TOTAL mode
        self.assertTrue(evaluate_loot(500000, 200000, 3000, 300000, 300000, 2000, "TOTAL"))
        self.assertFalse(evaluate_loot(200000, 200000, 3000, 300000, 300000, 2000, "TOTAL"))
        self.assertFalse(evaluate_loot(500000, 200000, 1000, 300000, 300000, 2000, "TOTAL"))

    def test_returning_recognizes_home_without_fallback(self):
        from main import BotEngine
        from vision import Vision

        eye = Vision(threshold=0.7)
        adb = MagicMock()
        adb.device_id = "mock-1"
        adb.get_screen_size.return_value = (1024, 473)
        adb.capture_screen.return_value = _load_bgr(FLOW_IMAGES["HOME"])

        logic = MagicMock()
        logic.coords = {"fallback_ok_x": 400, "fallback_ok_y": 630}
        settings = {
            "min_gold": 300000,
            "min_elixir": 300000,
            "min_dark": 0,
            "loot_mode": "AND",
            "slots": [],
            "surrender": "60s",
            "ability_delay": "20s",
            "max_attacks": 0,
        }
        ui = self._make_fake_ui(settings, eye, adb, logic)
        engine = BotEngine(ui)
        engine.STATE = "RETURNING"
        engine.returning_since = time.time()
        with patch("time.sleep", return_value=None):
            engine._tick()

        self.assertEqual(engine.STATE, "HOME")
        self.assertIn("HOME", ui.states)
        for call in adb.click_canonical.call_args_list:
            self.assertNotEqual((call.args[0], call.args[1]), (400, 630))

    def test_full_e2e_attack_cycle_and_max_attacks(self):
        from main import BotEngine
        from vision import Vision

        eye = Vision(threshold=0.7)
        home_img = _load_bgr(FLOW_IMAGES["HOME"])
        menu_img = _load_bgr(FLOW_IMAGES["MENU_ATTACK"])
        confirm_img = _load_bgr(FLOW_IMAGES["CONFIRM_ATTACK"])
        scout_high_img = _load_bgr(FLOW_IMAGES["SCOUTING"])
        battle_img = _load_bgr(FLOW_IMAGES["IN_BATTLE"])
        modal_img = _load_bgr(FLOW_IMAGES["SURRENDER_MODAL"])
        end_img = _load_bgr(FLOW_IMAGES["BATTLE_END"])

        # Create a low-loot scouting image by grafting Image 5's top-left loot onto Image 4 (keeps Next button!)
        scout_low_img = scout_high_img.copy()
        h, w = scout_high_img.shape[:2]
        scout_low_img[0 : int(h * 0.40), 0 : int(w * 0.28)] = battle_img[
            0 : int(h * 0.40), 0 : int(w * 0.28)
        ]

        # Sequence of frames delivered by mocked ADB:
        # 1. DETECT_SCREEN sees HOME -> clicks Battle -> MENU_ATTACK
        # 2. MENU_ATTACK sees Find a Match -> clicks -> CONFIRM_ATTACK
        # 3. CONFIRM_ATTACK sees Attack! -> clicks -> SEARCHING
        # 4. SEARCHING sees low-loot scout (434k/621k) < min_gold 1M -> skips (clicks Next)
        # 5. SEARCHING sees high-loot scout (1.78M/1.82M) >= min_gold 1M -> ATTACKING (no capture)
        # 6. RETURNING sees SURRENDER_MODAL -> clicks Okay
        # 7. RETURNING sees BATTLE_END -> clicks Return Home -> HOME
        # 8. HOME sees max_attacks=1 reached -> stops cleanly!
        frames = [
            home_img,
            menu_img,
            confirm_img,
            scout_low_img,
            scout_high_img,
            modal_img,
            end_img,
            home_img,
        ]
        idx = {"i": 0}

        adb = MagicMock()
        adb.device_id = "mock-1"
        adb.get_screen_size.return_value = (1024, 473)

        def capture():
            i = idx["i"]
            if i < len(frames):
                idx["i"] += 1
                return frames[i]
            ui.bot_running = False
            return frames[-1]

        adb.capture_screen.side_effect = capture

        logic = MagicMock()
        logic.coords = {"fallback_ok_x": 400, "fallback_ok_y": 630}
        logic.deploy_dynamic.return_value = True

        settings = {
            "min_gold": 1000000,
            "min_elixir": 1000000,
            "min_dark": 1000,
            "loot_mode": "AND",
            "slots": [{"type": "Troops", "qty": "2", "pattern": "Troops_110", "interval": "0.05"}],
            "surrender": "60s",
            "ability_delay": "20s",
            "max_attacks": 1,
        }
        ui = self._make_fake_ui(settings, eye, adb, logic)
        engine = BotEngine(ui)
        with patch("time.sleep", return_value=None):
            engine.run()

        self.assertEqual(ui.stats["skips"], 1, f"Expected 1 skip, got {ui.stats}")
        self.assertEqual(ui.stats["attacks"], 1, f"Expected 1 attack, got {ui.stats}")
        self.assertEqual(ui.stats["gold"], 1782209)
        self.assertEqual(ui.stats["elixir"], 1822665)
        self.assertEqual(ui.stats["dark"], 2826)
        logic.deploy_dynamic.assert_called_once()
        self.assertTrue(
            len(ui.stopped_reasons) >= 1,
            f"Expected max_attacks clean stop, got states={ui.states}, logs={ui.logs}",
        )

    def test_full_e2e_real_vision_and_real_attack_logic(self):
        """Full E2E with real Vision + real AttackLogic + real BotEngine (only ADB mocked):
        HOME -> MENU_ATTACK -> CONFIRM_ATTACK -> SEARCHING (skip low -> match high)
        -> ATTACKING (real Phase 1/2/3 + Phase 4 Auto-Surrender on Image 5 -> Image 6)
        -> RETURNING (Image 7 Return Home) -> HOME -> max_attacks=1 clean stop."""
        from attack_logic import AttackLogic
        from main import BotEngine
        from vision import Vision

        eye = Vision(threshold=0.7)
        home_img = _load_bgr(FLOW_IMAGES["HOME"])
        menu_img = _load_bgr(FLOW_IMAGES["MENU_ATTACK"])
        confirm_img = _load_bgr(FLOW_IMAGES["CONFIRM_ATTACK"])
        scout_high_img = _load_bgr(FLOW_IMAGES["SCOUTING"])
        battle_img = _load_bgr(FLOW_IMAGES["IN_BATTLE"])
        modal_img = _load_bgr(FLOW_IMAGES["SURRENDER_MODAL"])
        end_img = _load_bgr(FLOW_IMAGES["BATTLE_END"])

        scout_low_img = scout_high_img.copy()
        h, w = scout_high_img.shape[:2]
        scout_low_img[0 : int(h * 0.40), 0 : int(w * 0.28)] = battle_img[
            0 : int(h * 0.40), 0 : int(w * 0.28)
        ]

        # Frames consumed by BotEngine + AttackLogic._perform_surrender:
        # 1. DETECT_SCREEN -> HOME (clicks Battle -> MENU_ATTACK)
        # 2. MENU_ATTACK -> Find a Match (clicks -> CONFIRM_ATTACK)
        # 3. CONFIRM_ATTACK -> Attack! (clicks -> SEARCHING)
        # 4. SEARCHING -> scout_low (434k < 1M -> clicks Next, skips=1)
        # 5. SEARCHING -> scout_high (1.78M >= 1M -> ATTACKING, attacks=1)
        # 6. AttackLogic _perform_surrender step 1 -> battle_img (clicks Surrender)
        # 7. AttackLogic _perform_surrender step 2 -> modal_img (clicks Okay)
        # 8. AttackLogic _perform_surrender verify -> end_img (not modal -> exits deploy_dynamic)
        # 9. RETURNING -> end_img (clicks Return Home -> HOME)
        # 10. HOME -> max_attacks=1 stops cleanly before capture!
        frames = [
            home_img,
            menu_img,
            confirm_img,
            scout_low_img,
            scout_high_img,
            battle_img,
            modal_img,
            end_img,
            end_img,
            home_img,
        ]
        idx = {"i": 0}

        adb = MagicMock()
        adb.device_id = "mock-e2e"
        adb.get_screen_size.return_value = (1024, 473)
        adb.tap_batch_canonical.return_value = 2

        def capture():
            i = idx["i"]
            if i < len(frames):
                idx["i"] += 1
                return frames[i]
            ui.bot_running = False
            return frames[-1]

        adb.capture_screen.side_effect = capture

        logic = AttackLogic(adb)
        settings = {
            "min_gold": 1000000,
            "min_elixir": 1000000,
            "min_dark": 1000,
            "loot_mode": "AND",
            "slots": [
                {"type": "Troops", "qty": "2", "pattern": "Troops_110", "interval": "0"},
                {"type": "Hero", "qty": "1", "pattern": "Hero_751", "interval": "0"},
                {"type": "Spell", "qty": "1", "pattern": "Spell_152", "interval": "0"},
            ],
            "surrender": "0s",  # trigger auto-surrender immediately on Phase 4 entry
            "ability_delay": "Off",
            "max_attacks": 1,
        }
        ui = self._make_fake_ui(settings, eye, adb, logic)
        engine = BotEngine(ui)
        with patch("time.sleep", return_value=None):
            engine.run()

        self.assertEqual(ui.stats["skips"], 1)
        self.assertEqual(ui.stats["attacks"], 1)
        self.assertEqual(ui.stats["gold"], 1782209)
        self.assertEqual(adb.tap_batch_canonical.call_count, 3)  # Troops + Hero + Spell
        # Verify real template clicks happened for Battle, Find Match, Confirm, Next, Surrender, Okay, Return Home
        self.assertGreaterEqual(len(adb.click.call_args_list), 7)
        self.assertTrue(len(ui.stopped_reasons) >= 1, f"Expected clean max_attacks stop, logs={ui.logs}")

    def test_full_e2e_event_flow_zoom_chest_continue_star_bonus_and_home(self):
        """Full E2E event flow with real Vision + real BotEngine (ADB mocked):
        HOME -> MENU_ATTACK -> CONFIRM_ATTACK -> SCOUTING #1 (zoom_out once, skip low)
        -> SCOUTING #2 (no second zoom_out, match high) -> ATTACKING
        -> EVENT_CHEST (4x tap chest center) -> EVENT_CONTINUE (click Continue)
        -> STAR_BONUS (click Claim) -> EVENT_HOME (HOME, max_attacks=1 clean stop)."""
        from main import BotEngine
        from vision import Vision

        eye = Vision(threshold=0.7)
        home_img = _load_bgr(FLOW_IMAGES["HOME"])
        menu_img = _load_bgr(FLOW_IMAGES["MENU_ATTACK"])
        confirm_img = _load_bgr(FLOW_IMAGES["CONFIRM_ATTACK"])
        scout_high_img = _load_bgr(FLOW_IMAGES["SCOUTING"])
        battle_img = _load_bgr(FLOW_IMAGES["IN_BATTLE"])
        chest_img = _load_bgr(EVENT_IMAGES["EVENT_CHEST"][0])
        continue_img = _load_bgr(EVENT_IMAGES["EVENT_CONTINUE"][0])
        star_bonus_img = _load_bgr(EVENT_IMAGES["STAR_BONUS"][0])
        event_home_img = _load_bgr(EVENT_IMAGES["EVENT_HOME"][0])

        scout_low_img = scout_high_img.copy()
        h, w = scout_high_img.shape[:2]
        scout_low_img[0 : int(h * 0.40), 0 : int(w * 0.28)] = battle_img[
            0 : int(h * 0.40), 0 : int(w * 0.28)
        ]

        frames = [
            home_img,       # 1. DETECT_SCREEN -> HOME -> MENU_ATTACK
            menu_img,       # 2. MENU_ATTACK -> CONFIRM_ATTACK
            confirm_img,    # 3. CONFIRM_ATTACK -> SEARCHING
            scout_low_img,  # 4. SEARCHING #1 -> zoom_out() once, skip low
            scout_high_img, # 5. SEARCHING #2 -> no 2nd zoom_out, match high -> ATTACKING
            chest_img,      # 6. RETURNING -> EVENT_CHEST (4x tap) -> DETECT_SCREEN
            continue_img,   # 7. DETECT_SCREEN -> EVENT_CONTINUE (click Continue) -> DETECT_SCREEN
            star_bonus_img, # 8. DETECT_SCREEN -> STAR_BONUS (click Claim) -> DETECT_SCREEN
            event_home_img, # 9. DETECT_SCREEN -> HOME -> max_attacks=1 clean stop!
        ]
        idx = {"i": 0}

        adb = MagicMock()
        adb.device_id = "mock-event-e2e"
        adb.get_screen_size.return_value = (1024, 579)
        adb.zoom_out.return_value = True

        def capture():
            i = idx["i"]
            if i < len(frames):
                idx["i"] += 1
                return frames[i]
            ui.bot_running = False
            return frames[-1]

        adb.capture_screen.side_effect = capture

        logic = MagicMock()
        logic.coords = {"fallback_ok_x": 400, "fallback_ok_y": 630}
        logic.deploy_dynamic.return_value = True

        settings = {
            "min_gold": 1000000,
            "min_elixir": 1000000,
            "min_dark": 1000,
            "loot_mode": "AND",
            "slots": [{"type": "Troops", "qty": "2", "pattern": "Troops_110", "interval": "0"}],
            "surrender": "60s",
            "ability_delay": "20s",
            "max_attacks": 1,
            "reward_mode": "Focus",
            "auto_zoom_out": True,
        }
        ui = self._make_fake_ui(settings, eye, adb, logic)
        engine = BotEngine(ui)
        with patch("time.sleep", return_value=None):
            engine.run()

        # Auto Zoom Out called EXACTLY ONCE on first SCOUTING (not on second SCOUTING)
        adb.zoom_out.assert_called_once()

        # Verify event states visited in order
        for st in ("EVENT_CHEST", "EVENT_CONTINUE", "STAR_BONUS", "HOME"):
            self.assertIn(st, ui.states, f"Missing expected state {st} in {ui.states}")
        self.assertLess(ui.states.index("EVENT_CHEST"), ui.states.index("EVENT_CONTINUE"))
        self.assertLess(ui.states.index("EVENT_CONTINUE"), ui.states.index("STAR_BONUS"))

        # Verify EVENT_CHEST received 4x taps on chest center
        ch_h, ch_w = chest_img.shape[:2]
        chest_center = (int(ch_w * 0.50), int(ch_h * 0.46))
        clicks = [c.args for c in adb.click.call_args_list]
        chest_taps = [c for c in clicks if c == chest_center]
        self.assertEqual(len(chest_taps), 4, f"Expected 4 taps at chest center {chest_center}, got {clicks}")

        # Verify Continue button clicked inside EVENT_CONTINUE ROI and Claim button inside STAR_BONUS ROI
        c_h, c_w = continue_img.shape[:2]
        cx1, cy1, cx2, cy2 = EXPECTED_ROIS["EVENT_CONTINUE"]
        continue_clicks = [
            pt for pt in clicks
            if int(cx1 * c_w) <= pt[0] <= int(cx2 * c_w) and int(cy1 * c_h) <= pt[1] <= int(cy2 * c_h)
        ]
        self.assertGreaterEqual(len(continue_clicks), 1, f"Missing EVENT_CONTINUE click in {clicks}")

        s_h, s_w = star_bonus_img.shape[:2]
        sx1, sy1, sx2, sy2 = EXPECTED_ROIS["STAR_BONUS"]
        claim_clicks = [
            pt for pt in clicks
            if int(sx1 * s_w) <= pt[0] <= int(sx2 * s_w) and int(sy1 * s_h) <= pt[1] <= int(sy2 * s_h)
        ]
        self.assertGreaterEqual(len(claim_clicks), 1, f"Missing STAR_BONUS Claim click in {clicks}")

        # Verify stats & clean stop on HOME (Image 3)
        self.assertEqual(ui.stats["skips"], 1)
        self.assertEqual(ui.stats["attacks"], 1)
        self.assertTrue(len(ui.stopped_reasons) >= 1, f"Expected clean max_attacks stop, logs={ui.logs}")

    def test_returning_3star_pick_reward_and_active_battle_recovery(self):
        """Verify 3-star post-Return-Home Pick a Reward is handled before max_attacks stop,
        and RETURNING never fires blind OK fallback while IN_BATTLE is still active."""
        from attack_logic import AttackLogic
        from main import BotEngine
        from vision import Vision

        eye = Vision(threshold=0.7)
        end_img = _load_bgr(FLOW_IMAGES["BATTLE_END"])
        pick_img = _load_bgr(EVENT_IMAGES["PICK_REWARD"][0])
        home_img = _load_bgr(EVENT_IMAGES["EVENT_HOME"][0])
        battle_1star_img = _load_bgr(WORKSPACE_IMAGES["screen"])

        # Part 1: RETURNING sees Return Home -> clicks -> 3-star PICK_REWARD pops up -> clicks reward -> HOME -> stop
        frames = [end_img, pick_img, home_img]
        idx = {"i": 0}
        adb = MagicMock()
        adb.device_id = "mock-3star"
        adb.get_screen_size.return_value = (1024, 473)

        def cap():
            i = idx["i"]
            idx["i"] += 1
            return frames[min(i, len(frames) - 1)]

        adb.capture_screen.side_effect = cap
        logic = AttackLogic(adb)
        settings = {
            "min_gold": 0, "min_elixir": 0, "min_dark": 0, "loot_mode": "AND",
            "slots": [], "surrender": "40s", "ability_delay": "20s",
            "max_attacks": 1, "reward_mode": "Random", "auto_zoom_out": False,
        }
        ui = self._make_fake_ui(settings, eye, adb, logic)
        engine = BotEngine(ui)
        engine.STATE = "RETURNING"
        engine.attacks_completed = 1
        engine.returning_since = time.time()
        with patch("time.sleep", return_value=None):
            engine.run()

        self.assertIn("PICK_REWARD", ui.states, f"3-star PICK_REWARD missed: states={ui.states}")
        self.assertEqual(adb.click_canonical.call_count, 1, "Expected 1 Pick a Reward card click")
        self.assertTrue(len(ui.stopped_reasons) >= 1, f"Expected clean stop on HOME: {ui.logs}")

        # Part 2: RETURNING while IN_BATTLE with surrender='Off' must NOT trigger >25s manual OK fallback
        adb2 = MagicMock()
        adb2.device_id = "mock-inbattle"
        adb2.get_screen_size.return_value = (1280, 720)
        adb2.capture_screen.return_value = battle_1star_img
        settings2 = dict(settings, surrender="Off", max_attacks=0)
        ui2 = self._make_fake_ui(settings2, eye, adb2, AttackLogic(adb2))
        engine2 = BotEngine(ui2)
        engine2.STATE = "RETURNING"
        engine2.returning_since = time.time() - 40.0  # > 25s ago
        with patch("time.sleep", return_value=None):
            engine2._tick()
        adb2.click_canonical.assert_not_called()
        self.assertFalse(any("klik OK manual" in m for m in ui2.logs), f"Unexpected manual OK log: {ui2.logs}")

        # Part 3: RETURNING while IN_BATTLE with surrender='40s' (>4s elapsed) self-heals by clicking End Battle
        adb3 = MagicMock()
        adb3.device_id = "mock-retry"
        adb3.get_screen_size.return_value = (1280, 720)
        adb3.capture_screen.return_value = battle_1star_img
        settings3 = dict(settings, surrender="40s", max_attacks=0)
        ui3 = self._make_fake_ui(settings3, eye, adb3, AttackLogic(adb3))
        engine3 = BotEngine(ui3)
        engine3.STATE = "RETURNING"
        engine3.returning_since = time.time() - 6.0
        with patch("time.sleep", return_value=None):
            engine3._tick()
        adb3.click.assert_called_once()
        adb3.click_canonical.assert_not_called()

    def test_connection_lost_auto_reload_delay_and_off_modes(self):
        from main import BotEngine, parse_reload_delay

        self.assertEqual(parse_reload_delay("Auto"), 0.0)
        self.assertEqual(parse_reload_delay("1m"), 60.0)
        self.assertEqual(parse_reload_delay("5m"), 300.0)
        self.assertEqual(parse_reload_delay("10m"), 600.0)
        self.assertIsNone(parse_reload_delay("Off"))

        # 1. Auto mode -> clicks RELOAD immediately
        adb_auto = MagicMock()
        eye_auto = MagicMock()
        ui_auto = self._make_fake_ui({"reload_delay": "Auto"}, eye_auto, adb_auto, MagicMock())
        eng_auto = BotEngine(ui_auto)
        with patch.object(eng_auto, "_sleep", return_value=True) as mock_sleep:
            eng_auto._handle_connection_lost((400, 460), {"reload_delay": "Auto"})
        adb_auto.click.assert_called_once_with(400, 460)
        self.assertEqual(eng_auto.STATE, "DETECT_SCREEN")
        self.assertEqual([c.args[0] for c in mock_sleep.call_args_list], [1.0, 5.0])

        # 2. Delayed 5m mode -> waits 5x 60s chunks, re-verifies, then clicks RELOAD
        adb_wait = MagicMock()
        adb_wait.capture_screen.return_value = np.zeros((720, 1280, 3), dtype=np.uint8)
        eye_wait = MagicMock()
        eye_wait.detect_screen.return_value = ("CONNECTION_LOST", (410, 465))
        ui_wait = self._make_fake_ui({"reload_delay": "5m"}, eye_wait, adb_wait, MagicMock())
        eng_wait = BotEngine(ui_wait)
        with patch.object(eng_wait, "_sleep", return_value=True) as mock_sleep_w:
            eng_wait._handle_connection_lost((400, 460), {"reload_delay": "5m"})
        slept = [c.args[0] for c in mock_sleep_w.call_args_list]
        self.assertEqual(slept, [60.0, 60.0, 60.0, 60.0, 60.0, 5.0])
        adb_wait.click.assert_called_once_with(410, 465)

        # 3. Off mode -> does NOT click RELOAD
        adb_off = MagicMock()
        eye_off = MagicMock()
        ui_off = self._make_fake_ui({"reload_delay": "Off"}, eye_off, adb_off, MagicMock())
        eng_off = BotEngine(ui_off)
        with patch.object(eng_off, "_sleep", return_value=True):
            eng_off._handle_connection_lost((400, 460), {"reload_delay": "Off"})
        adb_off.click.assert_not_called()
        adb_off.click_canonical.assert_not_called()

    def test_auto_zoom_out_disabled_skips_pinch(self):
        from main import BotEngine
        from vision import Vision

        eye = Vision(threshold=0.7)
        scout_high_img = _load_bgr(FLOW_IMAGES["SCOUTING"])

        adb = MagicMock()
        adb.device_id = "mock-no-zoom"
        adb.get_screen_size.return_value = (1024, 473)
        adb.capture_screen.return_value = scout_high_img

        logic = MagicMock()
        settings = {
            "min_gold": 1000000,
            "min_elixir": 1000000,
            "min_dark": 1000,
            "loot_mode": "AND",
            "slots": [],
            "surrender": "60s",
            "ability_delay": "20s",
            "max_attacks": 0,
            "auto_zoom_out": False,
        }
        ui = self._make_fake_ui(settings, eye, adb, logic)
        engine = BotEngine(ui)
        engine.STATE = "SEARCHING"
        with patch("time.sleep", return_value=None):
            engine._tick()

        adb.zoom_out.assert_not_called()
        self.assertEqual(engine.STATE, "ATTACKING")


class TestGUIAndIntegration(unittest.TestCase):
    _shared_app = None

    @classmethod
    def tearDownClass(cls):
        if cls._shared_app is not None:
            try:
                cls._shared_app.on_close()
            except Exception:
                try:
                    cls._shared_app.destroy()
                except Exception:
                    pass
            cls._shared_app = None
            gc.collect()

    @classmethod
    def _get_shared_app(cls, visible=False):
        import gui

        if cls._shared_app is None:
            mock_adb = MagicMock()
            mock_adb.device_id = "emulator-5558"
            mock_adb.preferred = "emulator-5558"
            mock_adb.list_devices.return_value = ["emulator-5558"]
            mock_adb.set_device.return_value = "emulator-5558"
            with (
                patch("adb_controller.ADBController", return_value=mock_adb),
                patch.object(gui, "ADBController", return_value=mock_adb),
                patch.object(gui.keyboard, "add_hotkey", return_value=None),
                patch.object(gui.keyboard, "remove_hotkey", return_value=None),
            ):
                cls._shared_app = gui.CoCMasterUI()
        app = cls._shared_app
        app._write_config = lambda: None
        app.apply_calibrated_slots([], reward_points=[], persist=False)
        app._select_tab("farming")
        app.on_language_change("ID")
        app._on_reward_mode_change("Focus")
        app.reward_mode_switch.set(app._t("reward_mode_focus"))
        app.auto_zoom_out_var.set(True)
        app._refresh_settings_snapshot()
        if visible:
            app.deiconify()
        else:
            app.withdraw()
        app.update_idletasks()
        return app

    def setUp(self):
        os.chdir(ROOT_DIR)

    def test_all_python_modules_compile(self):
        for fname in ("vision.py", "adb_controller.py", "attack_logic.py", "main.py", "gui.py", "i18n.py"):
            py_compile.compile(os.path.join(ROOT_DIR, fname), doraise=True)

    def test_parse_number_edge_cases(self):
        import gui

        parse_fn = getattr(gui, "parse_number", None)
        if parse_fn is None and hasattr(gui, "BotGUI"):
            parse_fn = getattr(gui.BotGUI, "parse_number", None)
        self.assertIsNotNone(parse_fn, "parse_number function not found in gui.py")

        cases = [
            ("1.5m", 1500000),
            ("1,5m", 1500000),
            ("2.5k", 2500),
            ("300.000", 300000),
            ("300,000", 300000),
            ("300k", 300000),
            ("0", 0),
            ("", 0),
            ("abc", 0),
        ]
        for raw, expected in cases:
            # Handle both module-level function and bound/staticmethod
            try:
                got = parse_fn(raw)
            except TypeError:
                got = parse_fn(None, raw)
            self.assertEqual(got, expected, f"parse_number({raw!r}) == {got}, expected {expected}")

    def test_interface_alignment_and_thread_safety(self):
        import adb_controller
        import attack_logic
        import gui
        import main
        import vision

        # Vision public API
        for m in ("find_template", "find_any", "detect_screen", "read_loot", "read_all_loot"):
            self.assertTrue(hasattr(vision.Vision, m), f"Vision missing {m}")

        # ADBController public API
        for m in (
            "list_devices", "connect", "reconnect", "is_connected", "set_device",
            "click", "click_canonical", "tap_batch_canonical", "send_cmd", "zoom_out",
            "get_screen_size", "capture_bytes", "capture_screen",
        ):
            self.assertTrue(hasattr(adb_controller.ADBController, m), f"ADBController missing {m}")

        # AttackLogic public API
        for m in ("update_coords", "deploy_dynamic", "handle_pick_reward"):
            self.assertTrue(hasattr(attack_logic.AttackLogic, m), f"AttackLogic missing {m}")

        # BotGUI worker-callable methods
        gui_cls = getattr(gui, "BotGUI", None)
        if gui_cls is None:
            # Find CTk subclass
            for _, obj in inspect.getmembers(gui, inspect.isclass):
                if obj.__module__ == "gui":
                    gui_cls = obj
                    break
        self.assertIsNotNone(gui_cls, "GUI main class not found in gui.py")
        for m in ("log", "set_engine_state", "update_stats", "on_bot_stopped", "get_current_settings"):
            self.assertTrue(hasattr(gui_cls, m), f"{gui_cls.__name__} missing {m}")

        # Verify worker-facing UI methods dispatch via _dispatch_ui / self.after(0, ...)
        src = inspect.getsource(gui)
        tree = ast.parse(src)
        methods = {}
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef) and node.name in (
                "_dispatch_ui", "log", "set_engine_state", "update_stats", "on_bot_stopped"
            ):
                methods[node.name] = ast.get_source_segment(src, node) or ""

        if "_dispatch_ui" in methods:
            self.assertIn(".after(0,", methods["_dispatch_ui"])
        for name in ("log", "set_engine_state", "update_stats", "on_bot_stopped"):
            self.assertIn(name, methods, f"Method {name} not defined in gui.py")
            body = methods[name]
            self.assertTrue(
                ".after(" in body or "_dispatch_ui(" in body,
                f"Thread-safety violation: gui.{name}() does not dispatch via self.after(0, ...) or _dispatch_ui",
            )
            # Ensure no direct widget mutation inside worker-callable methods
            for forbidden in (".configure(", ".insert(", ".delete(", ".see("):
                self.assertNotIn(
                    forbidden,
                    body,
                    f"Thread-safety violation: gui.{name}() directly calls {forbidden}",
                )

    def test_gui_snapshot_thread_safety_and_helpers(self):
        import gui

        # Verify worker thread calling get_current_settings() does NOT call _refresh_settings_snapshot()
        dummy = gui.CoCMasterUI.__new__(gui.CoCMasterUI)
        dummy._ui_ready = True
        dummy._closing = False
        dummy._settings_lock = threading.Lock()
        dummy._settings_snapshot = {
            "min_gold": 500000,
            "min_elixir": 400000,
            "min_dark": 2000,
            "loot_mode": "TOTAL",
            "slots": [{"type": "Troops", "qty": "10", "pattern": "Troops_110", "interval": "0.05"}],
            "surrender": "60s",
            "ability_delay": "20s",
            "max_attacks": 5,
        }
        refresh_called = []
        dummy._refresh_settings_snapshot = lambda: refresh_called.append(True)

        result = {}

        def worker():
            result["snap"] = dummy.get_current_settings()

        t = threading.Thread(target=worker)
        t.start()
        t.join(timeout=5)
        self.assertEqual(refresh_called, [], "Worker thread must NOT touch Tk widgets via _refresh_settings_snapshot")
        self.assertEqual(result["snap"]["min_gold"], 500000)
        self.assertEqual(result["snap"]["loot_mode"], "TOTAL")
        self.assertEqual(result["snap"]["max_attacks"], 5)
        # Mutating returned copy must not mutate internal snapshot
        result["snap"]["slots"].append({"type": "Hero"})
        self.assertEqual(len(dummy._settings_snapshot["slots"]), 1)

        # Verify filename sanitization and strategy folder fallback
        self.assertEqual(gui.sanitize_filename('my<bad>:pat/\\name?*"'), "mybadpatname")
        self.assertEqual(gui.sanitize_filename("..secret.."), "secret")
        self.assertTrue(gui.pattern_exists("Troops", "Troops_110"))
        self.assertTrue(gui.pattern_exists("Naga", "Troops_110"))
        self.assertFalse(gui.pattern_exists("Troops", "Troops_NONEXISTENT_999"))

    def test_config_ini_and_profiles_valid(self):
        import configparser
        import json

        cfg = configparser.ConfigParser()
        cfg.read(os.path.join(ROOT_DIR, "config.ini"), encoding="utf-8")
        for sec in ("Settings", "Loot", "Coordinates"):
            self.assertIn(sec, cfg, f"config.ini missing section [{sec}]")
        for key in (
            "match_threshold", "surrender", "ability_delay", "loot_mode", "max_attacks",
            "event_reward_mode", "auto_zoom_out", "reload_delay",
        ):
            self.assertIn(key, cfg["Settings"], f"config.ini [Settings] missing {key}")
        self.assertIn(cfg["Settings"]["loot_mode"].upper(), ("AND", "OR", "TOTAL"))
        self.assertTrue(len(cfg["Settings"]["ability_delay"].strip()) > 0)
        self.assertTrue(len(cfg["Settings"]["reload_delay"].strip()) > 0)
        self.assertTrue(cfg["Settings"]["max_attacks"].strip().isdigit())
        self.assertIn(cfg["Settings"]["event_reward_mode"], ("Focus", "Random"))
        self.assertIn(cfg["Settings"]["auto_zoom_out"].lower(), ("true", "false"))
        self.assertIn("reward_x", cfg["Coordinates"])
        self.assertIn("reward_y", cfg["Coordinates"])

        profiles_dir = os.path.join(ROOT_DIR, "profiles")
        for fname in os.listdir(profiles_dir):
            if fname.lower().endswith(".json"):
                with open(os.path.join(profiles_dir, fname), "r", encoding="utf-8") as f:
                    data = json.load(f)
                self.assertIsInstance(data, list, f"Profile {fname} is not a JSON list")

    def test_slot_types_normalization_and_strategy_folder(self):
        import gui

        self.assertEqual(gui.SLOT_TYPES, ["Troops", "Siege", "CC", "Hero", "Spells", "Empty"])
        self.assertNotIn("Naga", gui.SLOT_TYPES)
        self.assertNotIn("Balloon", gui.SLOT_TYPES)

        cases = [
            ("Naga", "Troops"),
            ("Balloon", "Troops"),
            ("Spell", "Spells"),
            ("Spells", "Spells"),
            ("Troops", "Troops"),
            ("Siege", "Siege"),
            ("CC", "CC"),
            ("Hero", "Hero"),
            ("Empty", "Empty"),
            ("", "Troops"),
            ("UnknownType", "Troops"),
        ]
        for raw, expected in cases:
            self.assertEqual(
                gui.normalize_unit_type(raw),
                expected,
                f"normalize_unit_type({raw!r}) expected {expected!r}",
            )

        self.assertEqual(
            os.path.normpath(gui.resolve_strategy_folder("Spells")),
            os.path.normpath(os.path.join("strategies", "Spell")),
        )
        self.assertTrue(gui.pattern_exists("Spells", "Spell_152"))

    def test_zero_em_dashes_in_gui(self):
        for fname in ("gui.py", "i18n.py"):
            fpath = os.path.join(ROOT_DIR, fname)
            with open(fpath, "r", encoding="utf-8") as f:
                content = f.read()
            self.assertNotIn("\u2014", content, f"Found forbidden em-dash ('—') in {fname}")

    def test_live_ctk_profile_normalization_and_slot_reorder(self):
        app = self._get_shared_app(visible=False)
        app.load_profile("baru")
        app.update_idletasks()

        self.assertEqual(len(app.troop_slots), 10)
        types = [f.opt_type.get() for f in app.troop_slots]
        self.assertEqual(
            types,
            [
                "Troops", "Troops",
                "Hero", "Hero", "Hero", "Hero",
                "Spells", "Spells", "Spells", "Spells",
            ],
        )
        for t in types:
            self.assertIn(t, ("Troops", "Hero", "Spells"))

        def assert_invariants():
            n = len(app.troop_slots)
            for idx, f in enumerate(app.troop_slots):
                self.assertEqual(f.lbl_num.cget("text"), f"S{idx + 1}")
                expected_up = "disabled" if idx == 0 else "normal"
                expected_down = "disabled" if idx == n - 1 else "normal"
                self.assertEqual(f.btn_up.cget("state"), expected_up, f"Slot {idx} btn_up state mismatch")
                self.assertEqual(f.btn_down.cget("state"), expected_down, f"Slot {idx} btn_down state mismatch")
            snap_slots = app.get_current_settings()["slots"]
            expected_snap = [
                {
                    "type": f.opt_type.get(),
                    "qty": f.ent_qty.get(),
                    "pattern": f.opt_pat.get(),
                    "interval": f.interval_var.get(),
                }
                for f in app.troop_slots
            ]
            self.assertEqual(snap_slots, expected_snap)

        assert_invariants()

        slot0, slot1, slot2, slot3 = app.troop_slots[:4]

        # Boundary no-ops
        self.assertFalse(app.move_slot(slot0, -1))
        self.assertFalse(app.move_slot(app.troop_slots[-1], +1))

        # move_slot(slot0, +1): [slot1, slot0, slot2, slot3, ...]
        self.assertTrue(app.move_slot(slot0, +1))
        self.assertEqual(app.troop_slots[:4], [slot1, slot0, slot2, slot3])
        assert_invariants()

        # Move slot0 back up so slot1 is at index 1, then test move_slot(slot1, -1)
        self.assertTrue(app.move_slot(slot0, -1))
        self.assertEqual(app.troop_slots[:4], [slot0, slot1, slot2, slot3])
        assert_invariants()

        self.assertTrue(app.move_slot(slot1, -1))
        self.assertEqual(app.troop_slots[:4], [slot1, slot0, slot2, slot3])
        assert_invariants()

        # move_slot_to(slot0, 3): [slot1, slot2, slot3, slot0, ...]
        self.assertTrue(app.move_slot_to(slot0, 3))
        self.assertEqual(app.troop_slots[:4], [slot1, slot2, slot3, slot0])
        assert_invariants()
        self.assertEqual(app.get_current_settings()["slots"][3]["qty"], "18")
        self.assertEqual(app.get_current_settings()["slots"][3]["type"], "Troops")

    def test_gui_hold_and_move_drag_lifecycle(self):
        import types

        app = self._get_shared_app(visible=True)
        app.load_profile("baru")
        app.update_idletasks()
        app.update()

        # 1. Verify every slot row has grip_canvas, lbl_num, btn_up, btn_down
        for f in app.troop_slots:
            self.assertTrue(hasattr(f, "grip_canvas"))
            self.assertTrue(hasattr(f, "lbl_num"))
            self.assertTrue(hasattr(f, "btn_up"))
            self.assertTrue(hasattr(f, "btn_down"))

        slot0, slot1, slot2 = app.troop_slots[:3]
        y0 = slot0.winfo_rooty() + slot0.winfo_height() // 2
        y2_below = slot2.winfo_rooty() + slot2.winfo_height() - 2

        # 2. Hold & move slot0 down past slot2 -> S1 moves to S3
        app._on_slot_drag_start(slot0, types.SimpleNamespace(x_root=100, y_root=y0))
        app._activate_slot_drag(slot0)
        self.assertIs(app._drag_slot, slot0)
        self.assertIsNotNone(app._drag_ghost)

        app._on_slot_drag_motion(slot0, types.SimpleNamespace(x_root=100, y_root=y2_below))
        self.assertEqual(app.troop_slots.index(slot0), 2)
        self.assertEqual(slot0.lbl_num.cget("text"), "S3")

        app._on_slot_drag_end(slot0)
        self.assertIsNone(app._drag_slot)
        self.assertIsNone(app._drag_ghost)
        self.assertEqual(app.troop_slots.index(slot0), 2)
        self.assertEqual(app.get_current_settings()["slots"][2]["qty"], "18")

        # 3. Escape cancel: drag slot0 from index 2 up to index 0, then cancel -> reverts to 2
        y0_top = app.troop_slots[0].winfo_rooty() + 2
        y2_mid = slot0.winfo_rooty() + slot0.winfo_height() // 2
        app._on_slot_drag_start(slot0, types.SimpleNamespace(x_root=100, y_root=y2_mid))
        app._activate_slot_drag(slot0)
        app._on_slot_drag_motion(slot0, types.SimpleNamespace(x_root=100, y_root=y0_top))
        self.assertEqual(app.troop_slots.index(slot0), 0)

        app._cancel_slot_drag()
        self.assertIsNone(app._drag_slot)
        self.assertIsNone(app._drag_ghost)
        self.assertEqual(app.troop_slots.index(slot0), 2)
        self.assertEqual(slot0.lbl_num.cget("text"), "S3")

    def test_i18n_parity_and_live_language_switch(self):
        import i18n

        # 1. Key parity & cleanliness across ID and EN
        id_keys = set(i18n.STRINGS["ID"].keys())
        en_keys = set(i18n.STRINGS["EN"].keys())
        self.assertEqual(id_keys, en_keys, f"Key mismatch: {id_keys ^ en_keys}")
        self.assertEqual(set(i18n.STATE_LABELS["ID"].keys()), set(i18n.STATE_LABELS["EN"].keys()))
        for lang_code in ("ID", "EN"):
            for k, v in i18n.STRINGS[lang_code].items():
                self.assertTrue(isinstance(v, str) and len(v) > 0, f"Empty translation {lang_code}.{k}")
                self.assertNotIn("\u2014", v, f"Em-dash found in {lang_code}.{k}")

        # 2. Live switching in CustomTkinter without mutating config.ini on disk
        app = self._get_shared_app(visible=False)
        app.load_profile("baru")
        app.set_engine_state("SEARCHING")
        app.update()

        # Switch to pure English
        app.on_language_change("EN")
        app.update()
        self.assertEqual(app.lang, "EN")
        self.assertEqual(app.lbl_card_loot.cget("text"), "Target Loot")
        self.assertEqual(app.lbl_card_battle.cget("text"), "Battle Rules")
        self.assertEqual(app.lbl_card_slots.cget("text"), "Army Slots")
        self.assertEqual(app.btn_test_ocr.cget("text"), "Test OCR")
        self.assertEqual(app.btn_calib.cget("text"), "Calibrate")
        self.assertEqual(app.btn_start.cget("text"), "▸  Start Bot")
        self.assertEqual(app.btn_stop.cget("text"), "■  Stop")
        self.assertEqual(app.state_pill.cget("text"), " SEARCHING ")
        self.assertEqual(app.profile_menu.get(), "baru")
        # Slot 9 (index 8) in 'baru' has interval "Default" -> "Auto"
        self.assertEqual(app.troop_slots[8].btn_interval.cget("text"), "Auto")

        # Switch to Recorder tab, then toggle back to pure Indonesian
        app._select_tab("recorder")
        app.on_language_change("ID")
        app.update()
        self.assertEqual(app.lang, "ID")
        self.assertEqual(app._active_tab_key, "recorder")
        self.assertEqual(app.lbl_card_loot.cget("text"), "Target Jarahan")
        self.assertEqual(app.lbl_card_battle.cget("text"), "Aturan Perang")
        self.assertEqual(app.lbl_card_slots.cget("text"), "Slot Pasukan")
        self.assertEqual(app.btn_test_ocr.cget("text"), "Uji OCR")
        self.assertEqual(app.btn_calib.cget("text"), "Kalibrasi")
        self.assertEqual(app.btn_start.cget("text"), "▸  Mulai Bot")
        self.assertEqual(app.btn_stop.cget("text"), "■  Berhenti")
        self.assertEqual(app.state_pill.cget("text"), " MENCARI ")
        self.assertEqual(app.profile_menu.get(), "baru")
        self.assertEqual(app.troop_slots[8].btn_interval.cget("text"), "Otomatis")

    def test_gui_slot_calibration_max_30_and_partial_apply(self):
        import gui

        self.assertEqual(gui.MAX_SLOTS, 30)
        self.assertEqual(gui.MAX_CALIB_SLOTS, 30)

        app = self._get_shared_app(visible=False)
        with patch.object(gui.messagebox, "showwarning") as mock_warn:
            app.load_profile("baru")
            app.update_idletasks()

            # Uncalibrated default limit is 30
            self.assertEqual(app._effective_slot_limit(), 30)
            self.assertEqual(app.lbl_slot_count.cget("text"), "10 / 30")

            # Partial calibration with only 10 slots (out of max 30) auto-applies immediately
            ten_pts = [(150 + i * 90, 650) for i in range(10)]
            applied = app.apply_calibrated_slots(ten_pts, persist=True)
            self.assertEqual(len(applied), 10)
            self.assertEqual(app.logic.slot_coords, ten_pts)
            self.assertEqual(app._effective_slot_limit(), 10)
            self.assertEqual(app.lbl_slot_count.cget("text"), "10 / 10")

            # Trying to add an 11th slot interactively is blocked with calibrated-limit warning
            extra = app.add_new_slot()
            self.assertIsNone(extra)
            self.assertEqual(len(app.troop_slots), 10)
            self.assertEqual(mock_warn.call_count, 1)

            # If calibrated down to 8 slots while 10 exist, S9 & S10 badges turn red
            app.apply_calibrated_slots(ten_pts[:8], persist=False)
            self.assertEqual(app._effective_slot_limit(), 8)
            self.assertEqual(app.lbl_slot_count.cget("text"), "10 / 8")
            self.assertEqual(app.troop_slots[7].lbl_num.cget("text_color"), gui.C_ACCENT)
            self.assertEqual(app.troop_slots[8].lbl_num.cget("text_color"), gui.C_RED_TXT)
            self.assertEqual(app.troop_slots[9].lbl_num.cget("text_color"), gui.C_RED_TXT)

            # Clearing calibration restores limit to 30 and allows adding >10 slots
            app.apply_calibrated_slots([], persist=False)
            self.assertEqual(app._effective_slot_limit(), 30)
            self.assertEqual(app.lbl_slot_count.cget("text"), "10 / 30")
            added_11 = app.add_new_slot()
            self.assertIsNotNone(added_11)
            self.assertEqual(len(app.troop_slots), 11)
            self.assertEqual(app.lbl_slot_count.cget("text"), "11 / 30")

    def test_gui_event_reward_auto_zoom_i18n_and_reward_calibration(self):
        import json
        import i18n

        # Verify all 4 new event state labels exist in both ID and EN
        for state in ("EVENT_CHEST", "EVENT_CONTINUE", "PICK_REWARD", "STAR_BONUS"):
            self.assertIn(state, i18n.STATE_LABELS["ID"])
            self.assertIn(state, i18n.STATE_LABELS["EN"])

        app = self._get_shared_app(visible=False)

        # 1. Default settings snapshot includes canonical reward_mode and bool auto_zoom_out
        snap = app.get_current_settings()
        self.assertEqual(snap["reward_mode"], "Focus")
        self.assertIs(snap["auto_zoom_out"], True)

        # 2. Switch to Random in Indonesian ("Acak") -> canonical value MUST still be "Random"
        app.reward_mode_switch.set(app._t("reward_mode_random"))
        app._on_reward_mode_change(app._t("reward_mode_random"))
        app.auto_zoom_out_var.set(False)
        app._on_auto_zoom_toggle()
        snap_id = app.get_current_settings()
        self.assertEqual(snap_id["reward_mode"], "Random")
        self.assertIs(snap_id["auto_zoom_out"], False)
        self.assertEqual(app.lbl_event_reward.cget("text"), "Hadiah Event")
        self.assertEqual(app.switch_auto_zoom.cget("text"), "Auto Zoom Out")

        # 3. Live switch ID -> EN preserves "Random" and updates labels cleanly
        app.on_language_change("EN")
        app.update()
        self.assertEqual(app.lbl_event_reward.cget("text"), "Event Reward")
        self.assertEqual(app.reward_mode_switch.get(), "Random")
        self.assertEqual(app.get_current_settings()["reward_mode"], "Random")
        self.assertIs(app.get_current_settings()["auto_zoom_out"], False)

        # Switch back to Focus in EN, re-enable Auto Zoom Out, and verify save_settings() writes config
        app.reward_mode_switch.set("Focus")
        app._on_reward_mode_change("Focus")
        app.auto_zoom_out_var.set(True)
        app._on_auto_zoom_toggle()
        app.save_settings()
        self.assertEqual(app.config["Settings"]["event_reward_mode"], "Focus")
        self.assertEqual(app.config["Settings"]["auto_zoom_out"], "true")

        # Live switch EN -> ID preserves "Focus" -> displays "Fokus"
        app.on_language_change("ID")
        app.update()
        self.assertEqual(app.reward_mode_switch.get(), "Fokus")
        self.assertEqual(app.get_current_settings()["reward_mode"], "Focus")

        # Verify new event state pill renders cleanly in ID and EN
        app.set_engine_state("EVENT_CHEST")
        app.update()
        self.assertEqual(app.state_pill.cget("text"), " PETI EVENT ")
        app.on_language_change("EN")
        app.update()
        self.assertEqual(app.state_pill.cget("text"), " EVENT CHEST ")

        # 4. Reward calibration via apply_calibrated_slots(..., reward_points=...)
        reward_pts = [(385, 375), (650, 380), (910, 382)]
        app.apply_calibrated_slots([(150, 650), (250, 650)], reward_points=reward_pts, persist=True)
        self.assertEqual(app.logic.reward_coords, reward_pts)
        self.assertEqual(app.logic.coords["reward_x"], 385)
        self.assertEqual(app.logic.coords["reward_y"], 375)
        self.assertEqual(
            json.loads(app.config["Coordinates"]["reward_coords"]),
            [[385, 375], [650, 380], [910, 382]],
        )
        self.assertEqual(app.config["Coordinates"]["reward_x"], "385")
        self.assertEqual(app.config["Coordinates"]["reward_y"], "375")

        # Backwards compatibility: omitting reward_points preserves existing reward_coords
        app.apply_calibrated_slots([], persist=False)
        self.assertEqual(app.logic.reward_coords, reward_pts)

        # Passing reward_points=[] clears reward_coords
        app.apply_calibrated_slots([], reward_points=[], persist=False)
        self.assertEqual(app.logic.reward_coords, [])


if __name__ == "__main__":
    unittest.main(verbosity=2)
