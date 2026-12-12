# COC Auto Farm — Pro Commander Edition

Bot auto-farming Clash of Clans berbasis ADB + OpenCV + Tesseract OCR dengan GUI CustomTkinter gelap yang ringan, cepat, dan aman untuk sesi farming panjang.

## Fitur Utama

- **Alur Serangan CoC Terbaru (7 Langkah + Self-Healing)**
  1. **Home** (`Battle` / `Attack` fallback)
  2. **Menu Attack** (`Find a Match` — tidak salah klik Ranked Battle)
  3. **My Army Confirm** (`Attack!`)
  4. **Scouting** (deteksi `Available Loot` + tombol `Next`, aman dari awan/clouds)
  5. **In Battle** (deploy bertahap: Troops → Siege/CC → Hero → Spell + Hero Ability timer + Auto Surrender)
  6. **Surrender Modal** (`Okay`)
  7. **Battle End** (`Return Home` → kembali ke Home)
- **Target Loot Fleksibel**: dukung format angka ramah manusia (`300k`, `1.5m`, `1,5m`, `300.000`, `300,000`) dan 3 mode filter (`AND`, `OR`, `TOTAL`).
- **Unit Slots & Profil**: hingga 10 slot dengan tipe `Troops`, `Naga`, `Balloon`, `Siege`, `CC`, `Hero`, `Spell`, `Empty`, custom interval per klik, simpan/muat/hapus profil, serta penandaan merah otomatis jika file pattern hilang.
- **Attack Pattern Recorder**: rekam titik deploy secara visual di atas screenshot emulator (koordinat kanonik `1280x720`, otomatis diskalakan ke resolusi emulator apa pun) lengkap dengan **Undo** dan nama pattern kustom.
- **Battle Controls**: atur `Surrender` (`Off`, `40s`–`90s`), `Ability` (`Off`, `10s`–`25s` dihitung setelah Hero turun), dan `Max Atk` (`0` = tanpa batas).
- **Test OCR & Kalibrasi Visual**: uji deteksi layar + bacaan loot secara instan langsung dari toolbar, serta kalibrasi koordinat Slot 1, Slot 2, Surrender, Confirm, dan Return Home tanpa mengedit `config.ini` manual.
- **Live Session Stats**: pantau state bot aktif, jumlah serangan, skip, estimasi loot (Gold / Elixir / Dark), dan timer sesi secara real-time.

## Persyaratan & Setup

1. **Python 3.10+**
   ```bash
   pip install -r requirements.txt
   ```
2. **ADB (Android Debug Bridge)**
   - Pastikan `adb` tersedia di `PATH` sistem.
   - Aktifkan **ADB Debugging** pada emulator (LDPlayer, BlueStacks, MEmu, Nox, dll.) dan jalankan emulator dalam mode landscape.
3. **Tesseract OCR**
   - Install [Tesseract OCR](https://github.com/UB-Mannheim/tesseract/wiki) (Windows default: `C:\Program Files\Tesseract-OCR\tesseract.exe` atau tambahkan ke `PATH`).
4. **Jalankan Aplikasi**
   ```bash
   python gui.py
   ```

## Panduan Singkat

1. **Pilih Device**: nyalakan emulator lalu klik `⟳` di toolbar atas. Klik **`Test OCR`** untuk memverifikasi deteksi layar dan pembacaan loot.
2. **Kalibrasi (opsional)**: klik **`Kalibrasi`** saat berada di layar battle untuk menyelaraskan posisi Slot 1, Slot 2, Surrender, Confirm, dan Return Home (otomatis tersimpan ke `config.ini`).
3. **Atur Target Loot & Mode**: isi target Gold / Elixir / Dark (`0` = diabaikan), pilih `AND` / `OR` / `TOTAL`, lalu klik **`SIMPAN`**.
4. **Susun Unit Slots & Pattern**:
   - Pilih kategori (`Troops` / `Hero` / `Spell`), tekan **`F3`** (atau klik **`REKAM TITIK`**), tandai titik deploy, lalu **`SIMPAN PATTERN`**.
   - Tambahkan slot unit, atur jumlah & pattern, lalu simpan sebagai **Profil** agar mudah digunakan kembali.
5. **Mulai Farming**: atur `Surrender`, `Ability`, dan `Max Atk`, lalu klik **`MULAI BOT`**. Klik **`STOP`** kapan saja untuk berhenti seketika.

## Shortcut

| Shortcut | Fungsi |
| --- | --- |
| `F3` | Buka Visual Picker untuk merekam titik pattern pada kategori aktif |
| `Klik Kiri` (di Picker / Kalibrasi) | Tambah titik koordinat |
| `Klik Kanan` (di Picker / Kalibrasi) | **Undo** titik terakhir |
| `Enter` / `Esc` (di dialog input) | Konfirmasi / Batal |
