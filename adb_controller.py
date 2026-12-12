import random
import re
import subprocess
import time

import cv2
import numpy as np

# Port ADB umum untuk emulator populer (LDPlayer, MEmu, Nox, BlueStacks, dst)
COMMON_PORTS = [5555, 5556, 5554, 21503, 62001, 62025, 5557, 5558]

# Hindari jendela konsol berkedip di Windows
_SUBPROCESS_FLAGS = getattr(subprocess, "CREATE_NO_WINDOW", 0)


def _interruptible_sleep(seconds, stop_check=None, step=0.05):
    """Sleep dengan pengecekan stop_check berkala agar Stop terasa instan."""
    if seconds <= 0:
        return not (stop_check and stop_check())
    end = time.monotonic() + seconds
    while True:
        if stop_check and stop_check():
            return False
        remaining = end - time.monotonic()
        if remaining <= 0:
            return True
        time.sleep(min(step, remaining))


# Kode Linux input event untuk gestur multitouch (sendevent)
_EV_SYN = 0
_EV_KEY = 1
_EV_ABS = 3
_SYN_REPORT = 0
_SYN_MT_REPORT = 2
_BTN_TOUCH = 330
_ABS_MT_SLOT = 47
_ABS_MT_POSITION_X = 53
_ABS_MT_POSITION_Y = 54
_ABS_MT_TRACKING_ID = 57


class ADBController:
    def __init__(self, preferred=None):
        self.preferred = preferred  # None/"auto" = deteksi otomatis
        self.device_id = None
        self._screen_size = None
        self._touch_cache = {}
        self.connect()

    # ---------- KONEKSI ----------

    def _run(self, *args, device=True, timeout=15):
        """Jalankan satu perintah adb, balikin (sukses, stdout, stderr)."""
        cmd = ["adb"]
        if device and self.device_id:
            cmd += ["-s", self.device_id]
        cmd += list(args)
        try:
            res = subprocess.run(
                cmd,
                capture_output=True,
                timeout=timeout,
                creationflags=_SUBPROCESS_FLAGS,
            )
            return res.returncode == 0, res.stdout, res.stderr
        except (subprocess.TimeoutExpired, FileNotFoundError, OSError):
            return False, b"", b""

    def list_devices(self):
        """Daftar device yang online & authorized."""
        try:
            subprocess.run(
                ["adb", "start-server"],
                capture_output=True,
                timeout=15,
                creationflags=_SUBPROCESS_FLAGS,
            )
        except (subprocess.TimeoutExpired, FileNotFoundError, OSError):
            return []
        ok, out, _ = self._run("devices", device=False)
        if not ok:
            return []
        devices = []
        for line in out.decode(errors="ignore").strip().splitlines()[1:]:
            parts = line.split()
            if len(parts) >= 2 and parts[1] == "device":
                devices.append(parts[0])
        return devices

    def _pick_device(self):
        devices = self.list_devices()
        if not devices:
            return None
        if self.preferred and self.preferred != "auto" and self.preferred in devices:
            return self.preferred
        # Prioritaskan emulator
        for d in devices:
            if d.startswith("emulator-"):
                return d
        return devices[0]

    def _invalidate_touch_cache(self):
        cache = getattr(self, "_touch_cache", None)
        if isinstance(cache, dict):
            cache.clear()
        else:
            self._touch_cache = {}

    def connect(self):
        """Auto-detect device; kalau kosong, coba adb connect ke port emulator umum."""
        self._screen_size = None
        self._invalidate_touch_cache()
        self.device_id = self._pick_device()
        if self.device_id is None:
            for port in COMMON_PORTS:
                try:
                    subprocess.run(
                        ["adb", "connect", f"127.0.0.1:{port}"],
                        capture_output=True,
                        timeout=5,
                        creationflags=_SUBPROCESS_FLAGS,
                    )
                except (subprocess.TimeoutExpired, FileNotFoundError, OSError):
                    pass
            self.device_id = self._pick_device()
        return self.device_id

    def reconnect(self):
        """Paksa cek ulang koneksi (dipanggil saat perintah gagal)."""
        self._screen_size = None
        self._invalidate_touch_cache()
        return self.connect()

    def is_connected(self):
        if not self.device_id:
            return False
        ok, _, _ = self._run("get-state", timeout=5)
        return ok

    def set_device(self, device_id):
        self.preferred = None if (not device_id or device_id == "auto") else device_id
        self._invalidate_touch_cache()
        return self.connect()

    # ---------- KONTROL ----------

    def _exec(self, *args, retries=1, timeout=15):
        """Jalankan perintah langsung dengan auto-reconnect hanya jika gagal."""
        for attempt in range(retries + 1):
            if not self.device_id:
                self.reconnect()
                if not self.device_id:
                    return False, b"", b""
            ok, out, err = self._run(*args, timeout=timeout)
            if ok:
                return True, out, err
            if attempt < retries:
                self.reconnect()
        return False, b"", b""

    def _to_device_xy(self, x, y, base_w=1280, base_h=720, screen_size=None):
        """Konversi koordinat kanonik ke pixel layar aktif."""
        w, h = screen_size if screen_size is not None else self.get_screen_size()
        if w and h:
            dx = int(round(x * w / base_w))
            dy = int(round(y * h / base_h))
            dx = max(0, min(w - 1, dx))
            dy = max(0, min(h - 1, dy))
            return dx, dy
        return int(round(x)), int(round(y))

    def click(self, x, y):
        self._exec("shell", "input", "tap", str(int(round(x))), str(int(round(y))))

    def click_canonical(self, x, y, base_w=1280, base_h=720):
        """Klik memakai koordinat kanonik 1280x720; diskalakan ke resolusi layar aktif.
        Semua koordinat tersimpan (config & pattern) memakai sistem kanonik ini."""
        dx, dy = self._to_device_xy(x, y, base_w=base_w, base_h=base_h)
        self.click(dx, dy)

    def tap_batch_canonical(
        self,
        points,
        delay=0.0,
        base_w=1280,
        base_h=720,
        stop_check=None,
        jitter=0,
        delay_jitter=0.0,
        chunk_size=8,
    ):
        """Deploy banyak titik kanonik dengan cepat dan aman.

        - `points`: iterable of `(x, y)` atau `{"x": x, "y": y}` dalam koordinat kanonik.
        - `delay`: jeda per tap (detik). Jika `<= 0.08`, digabung ke batch `adb shell`
          (6-10 tap per pemanggilan) agar 5-10x lebih cepat tanpa lag subprocess.
          Jika `> 0.08`, dikirim satu per satu dengan interruptible sleep.
        - `stop_check`: callable opsional yang mengembalikan True jika harus berhenti.
        - Return: jumlah tap yang dieksekusi.
        """
        if not points:
            return 0

        screen_size = self.get_screen_size()
        device_points = []
        for pt in points:
            if isinstance(pt, dict):
                px, py = pt["x"], pt["y"]
            else:
                px, py = pt[0], pt[1]
            if jitter and jitter > 0:
                px += random.randint(-jitter, jitter)
                py += random.randint(-jitter, jitter)
            device_points.append(
                self._to_device_xy(px, py, base_w=base_w, base_h=base_h, screen_size=screen_size)
            )

        delay = max(0.0, float(delay or 0.0))
        executed = 0

        if delay <= 0.08:
            batch_len = max(1, int(chunk_size))
            for start in range(0, len(device_points), batch_len):
                if stop_check and stop_check():
                    return executed
                chunk = device_points[start : start + batch_len]
                parts = []
                for idx, (dx, dy) in enumerate(chunk):
                    parts.append(f"input tap {dx} {dy}")
                    if delay > 0.005 and idx < len(chunk) - 1:
                        d = delay
                        if delay_jitter > 0:
                            d = max(0.01, delay + random.uniform(-delay_jitter, delay_jitter))
                        parts.append(f"sleep {d:.3f}")
                cmd_str = " ; ".join(parts)
                self._exec("shell", cmd_str, timeout=20)
                executed += len(chunk)

                if start + batch_len < len(device_points) and delay > 0.0:
                    d = delay
                    if delay_jitter > 0:
                        d = max(0.01, delay + random.uniform(-delay_jitter, delay_jitter))
                    if not _interruptible_sleep(d, stop_check=stop_check):
                        return executed
        else:
            total = len(device_points)
            for idx, (dx, dy) in enumerate(device_points):
                if stop_check and stop_check():
                    return executed
                self.click(dx, dy)
                executed += 1
                if idx < total - 1:
                    d = delay
                    if delay_jitter > 0:
                        d = max(0.05, delay + random.uniform(-delay_jitter, delay_jitter))
                    if not _interruptible_sleep(d, stop_check=stop_check):
                        return executed

        return executed

    def send_cmd(self, cmd):
        self._exec("shell", cmd)

    # ---------- AUTO ZOOM OUT (MULTITOUCH PINCH) ----------

    @staticmethod
    def _parse_getevent_devices(text):
        """Parse output `adb shell getevent -p` dan temukan device touchscreen multitouch.

        Return dict:
            {"device": str, "min_x": int, "max_x": int, "min_y": int, "max_y": int,
             "protocol": "B" | "A", "has_tracking_id": bool, "has_btn_touch": bool}
        atau None jika tidak ada device multitouch.
        """
        if not text:
            return None

        candidates = []
        current = None
        section = None

        re_dev = re.compile(r"add\s+device\s+\d+\s*:\s*(/dev/input/\S+)")
        re_sec = re.compile(r"^\s*([A-Z]+)\s*\([0-9a-fA-F]+\)\s*:(.*)$")
        re_min = re.compile(r"\bmin\s+(-?\d+)")
        re_max = re.compile(r"\bmax\s+(-?\d+)")
        re_abs_x = re.compile(r"^\s*(?:0*35|ABS_MT_POSITION_X)\b(.*)$", re.IGNORECASE)
        re_abs_y = re.compile(r"^\s*(?:0*36|ABS_MT_POSITION_Y)\b(.*)$", re.IGNORECASE)
        re_abs_slot = re.compile(r"^\s*(?:0*2f|ABS_MT_SLOT)\b", re.IGNORECASE)
        re_abs_tid = re.compile(r"^\s*(?:0*39|ABS_MT_TRACKING_ID)\b", re.IGNORECASE)
        re_btn_touch = re.compile(r"\b(?:0*14a|BTN_TOUCH)\b", re.IGNORECASE)

        def _flush():
            if current is not None:
                if (
                    current["max_x"] is not None
                    and current["max_y"] is not None
                    and current["max_x"] > current["min_x"]
                    and current["max_y"] > current["min_y"]
                ):
                    candidates.append(current)

        for raw_line in text.splitlines():
            m_dev = re_dev.search(raw_line)
            if m_dev:
                _flush()
                current = {
                    "device": m_dev.group(1).strip(),
                    "min_x": 0,
                    "max_x": None,
                    "min_y": 0,
                    "max_y": None,
                    "has_slot": False,
                    "has_tracking_id": False,
                    "has_btn_touch": False,
                    "is_direct": False,
                }
                section = None
                continue

            if current is None:
                continue

            stripped = raw_line.strip()
            if not stripped:
                continue

            if stripped.startswith(("name:", "events:", "input props:")):
                section = "PROPS" if stripped.startswith("input props:") else None
                continue

            m_sec = re_sec.match(raw_line)
            if m_sec:
                section = m_sec.group(1).upper()
                line_body = m_sec.group(2)
            else:
                line_body = raw_line

            if section == "PROPS":
                if "INPUT_PROP_DIRECT" in stripped:
                    current["is_direct"] = True
                continue

            if section == "KEY":
                if re_btn_touch.search(line_body):
                    current["has_btn_touch"] = True
                continue

            if section == "ABS":
                if re_abs_slot.match(line_body):
                    current["has_slot"] = True
                elif re_abs_tid.match(line_body):
                    current["has_tracking_id"] = True
                else:
                    mx = re_abs_x.match(line_body)
                    if mx:
                        rest = mx.group(1)
                        m_max = re_max.search(rest)
                        if m_max:
                            current["max_x"] = int(m_max.group(1))
                            m_min = re_min.search(rest)
                            if m_min:
                                current["min_x"] = int(m_min.group(1))
                        continue
                    my = re_abs_y.match(line_body)
                    if my:
                        rest = my.group(1)
                        m_max = re_max.search(rest)
                        if m_max:
                            current["max_y"] = int(m_max.group(1))
                            m_min = re_min.search(rest)
                            if m_min:
                                current["min_y"] = int(m_min.group(1))
                        continue

        _flush()
        if not candidates:
            return None

        # Prioritaskan device dengan INPUT_PROP_DIRECT lalu Protocol B
        candidates.sort(key=lambda c: (c["is_direct"], c["has_slot"]), reverse=True)
        best = candidates[0]
        return {
            "device": best["device"],
            "min_x": best["min_x"],
            "max_x": best["max_x"],
            "min_y": best["min_y"],
            "max_y": best["max_y"],
            "protocol": "B" if best["has_slot"] else "A",
            "has_tracking_id": best["has_tracking_id"],
            "has_btn_touch": best["has_btn_touch"],
        }

    def _discover_touch_device(self):
        """Deteksi dan cache metadata touchscreen per device_id via `adb shell getevent -p`."""
        cache = getattr(self, "_touch_cache", None)
        if not isinstance(cache, dict):
            cache = {}
            self._touch_cache = cache

        dev_key = self.device_id or "__default__"
        if dev_key in cache:
            return cache[dev_key]

        ok, out, _ = self._exec("shell", "getevent", "-p", timeout=10)
        if not ok:
            return None

        text = out.decode(errors="ignore") if isinstance(out, (bytes, bytearray)) else str(out or "")
        info = self._parse_getevent_devices(text)
        cache[self.device_id or dev_key] = info
        return info

    def _build_pinch_zoom_out_cmd(self, info, steps=6, repeat=2):
        """Bangun satu perintah shell `sendevent` untuk pinch-in 2 jari simetris di tengah layar.

        Titik tengah `(cx, cy)` invarian terhadap orientasi digitizer (landscape maupun portrait),
        dan pinch diagonal `(cx +- dx, cy +- dy)` bekerja konsisten di kedua orientasi.
        """
        dev = info["device"]
        min_x, max_x = info["min_x"], info["max_x"]
        min_y, max_y = info["min_y"], info["max_y"]
        span_x = max(1, max_x - min_x)
        span_y = max(1, max_y - min_y)

        cx = min_x + span_x // 2
        cy = min_y + span_y // 2

        # Mulai dari 20% & 80% layar (aman dari HUD pinggir), tarik simetris ke 44% & 56% sekitar tengah
        dx_start = max(2, int(round(span_x * 0.30)))
        dy_start = max(2, int(round(span_y * 0.30)))
        dx_end = max(1, int(round(span_x * 0.06)))
        dy_end = max(1, int(round(span_y * 0.06)))

        def _clamp(val, lo, hi):
            return max(lo, min(hi, int(val)))

        def _ev(etype, code, val):
            return f"sendevent {dev} {etype} {code} {val}"

        protocol = info.get("protocol", "B")
        parts = []

        for rep in range(repeat):
            if rep > 0:
                parts.append("sleep 0.08")

            tid0 = 100 + rep * 2
            tid1 = 101 + rep * 2

            # Pre-compute frame koordinat simetris untuk langkah 0..steps
            frames = []
            for k in range(steps + 1):
                t = k / float(steps)
                dx = int(round(dx_start + (dx_end - dx_start) * t))
                dy = int(round(dy_start + (dy_end - dy_start) * t))
                x0 = _clamp(cx - dx, min_x, max_x)
                y0 = _clamp(cy - dy, min_y, max_y)
                x1 = _clamp(cx + dx, min_x, max_x)
                y1 = _clamp(cy + dy, min_y, max_y)
                frames.append((x0, y0, x1, y1))

            if protocol == "B":
                x0, y0, x1, y1 = frames[0]
                parts.extend([
                    _ev(_EV_ABS, _ABS_MT_SLOT, 0),
                    _ev(_EV_ABS, _ABS_MT_TRACKING_ID, tid0),
                    _ev(_EV_ABS, _ABS_MT_POSITION_X, x0),
                    _ev(_EV_ABS, _ABS_MT_POSITION_Y, y0),
                    _ev(_EV_ABS, _ABS_MT_SLOT, 1),
                    _ev(_EV_ABS, _ABS_MT_TRACKING_ID, tid1),
                    _ev(_EV_ABS, _ABS_MT_POSITION_X, x1),
                    _ev(_EV_ABS, _ABS_MT_POSITION_Y, y1),
                    _ev(_EV_KEY, _BTN_TOUCH, 1),
                    _ev(_EV_SYN, _SYN_REPORT, 0),
                ])

                for x0, y0, x1, y1 in frames[1:]:
                    parts.append("sleep 0.02")
                    parts.extend([
                        _ev(_EV_ABS, _ABS_MT_SLOT, 0),
                        _ev(_EV_ABS, _ABS_MT_POSITION_X, x0),
                        _ev(_EV_ABS, _ABS_MT_POSITION_Y, y0),
                        _ev(_EV_ABS, _ABS_MT_SLOT, 1),
                        _ev(_EV_ABS, _ABS_MT_POSITION_X, x1),
                        _ev(_EV_ABS, _ABS_MT_POSITION_Y, y1),
                        _ev(_EV_SYN, _SYN_REPORT, 0),
                    ])

                parts.append("sleep 0.02")
                parts.extend([
                    _ev(_EV_ABS, _ABS_MT_SLOT, 0),
                    _ev(_EV_ABS, _ABS_MT_TRACKING_ID, -1),
                    _ev(_EV_ABS, _ABS_MT_SLOT, 1),
                    _ev(_EV_ABS, _ABS_MT_TRACKING_ID, -1),
                    _ev(_EV_KEY, _BTN_TOUCH, 0),
                    _ev(_EV_SYN, _SYN_REPORT, 0),
                ])
            else:
                # Multitouch Protocol A (menggunakan SYN_MT_REPORT per jari)
                for idx, (x0, y0, x1, y1) in enumerate(frames):
                    if idx > 0:
                        parts.append("sleep 0.02")
                    parts.extend([
                        _ev(_EV_ABS, _ABS_MT_TRACKING_ID, 0),
                        _ev(_EV_ABS, _ABS_MT_POSITION_X, x0),
                        _ev(_EV_ABS, _ABS_MT_POSITION_Y, y0),
                        _ev(_EV_SYN, _SYN_MT_REPORT, 0),
                        _ev(_EV_ABS, _ABS_MT_TRACKING_ID, 1),
                        _ev(_EV_ABS, _ABS_MT_POSITION_X, x1),
                        _ev(_EV_ABS, _ABS_MT_POSITION_Y, y1),
                        _ev(_EV_SYN, _SYN_MT_REPORT, 0),
                    ])
                    if idx == 0:
                        parts.append(_ev(_EV_KEY, _BTN_TOUCH, 1))
                    parts.append(_ev(_EV_SYN, _SYN_REPORT, 0))

                parts.append("sleep 0.02")
                parts.extend([
                    _ev(_EV_SYN, _SYN_MT_REPORT, 0),
                    _ev(_EV_KEY, _BTN_TOUCH, 0),
                    _ev(_EV_SYN, _SYN_REPORT, 0),
                ])

        return " ; ".join(parts)

    def zoom_out(self, steps=6, repeat=2):
        """Pinch zoom-out 2 jari simetris yang berpusat di tengah layar.

        Jika tidak ada device multitouch yang ditemukan, fallback aman ke
        `input keyevent 169` (KEYCODE_ZOOM_OUT) sebanyak 2x dan return False.
        """
        steps = max(1, int(steps))
        repeat = max(1, int(repeat))

        info = self._discover_touch_device()
        if not info:
            self._exec("shell", "input", "keyevent", "169", timeout=10)
            self._exec("shell", "input", "keyevent", "169", timeout=10)
            return False

        cmd_str = self._build_pinch_zoom_out_cmd(info, steps=steps, repeat=repeat)
        ok, _, _ = self._exec("shell", cmd_str, timeout=15)
        return bool(ok)

    def get_screen_size(self):
        if self._screen_size and self._screen_size[0] > 0 and self._screen_size[1] > 0:
            return self._screen_size
        ok, out, _ = self._exec("shell", "wm", "size")
        if not ok or not out:
            return (0, 0)
        text = out.decode(errors="ignore")
        # Prioritaskan Override size daripada Physical size
        m = re.search(r"Override\s+size:\s*(\d+)x(\d+)", text, re.IGNORECASE)
        if not m:
            m = re.search(r"Physical\s+size:\s*(\d+)x(\d+)", text, re.IGNORECASE)
        if not m:
            m = re.search(r"(\d+)x(\d+)", text)
        if not m:
            return (0, 0)
        w, h = int(m.group(1)), int(m.group(2))
        # Clash of Clans selalu landscape: pastikan lebar >= tinggi
        if h > w:
            w, h = h, w
        self._screen_size = (w, h)
        return self._screen_size

    # ---------- SCREENSHOT ----------

    def capture_bytes(self):
        """Screencap cepat via exec-out (tanpa simpan ke sdcard). Return ndarray BGR atau None."""
        for _ in range(2):
            ok, out, _ = self._exec("exec-out", "screencap", "-p", timeout=20)
            if ok and out:
                img = cv2.imdecode(np.frombuffer(out, dtype=np.uint8), cv2.IMREAD_COLOR)
                if img is not None:
                    h, w = img.shape[:2]
                    if w > 0 and h > 0:
                        self._screen_size = (int(w), int(h))
                    return img
            self.reconnect()
        return None

    def capture_screen(self, filename=None):
        """Tanpa filename: return ndarray (dipakai engine, jauh lebih cepat).
        Dengan filename: simpan PNG lalu return path-nya (dipakai recorder GUI)."""
        img = self.capture_bytes()
        if img is None:
            return None
        if filename:
            try:
                cv2.imwrite(filename, img)
                return filename
            except cv2.error:
                return None
        return img
