"""
Profil konsentrasi dan lokasi beban di atas infrastruktur baseline-v2 (di luar skenario baseline; stress test sintetis).

Pertanyaan: dengan infrastruktur, total laju request, dan deadline yang sama, bagaimana tingkat konsentrasi beban dan lokasi
hotspot memengaruhi kinerja algoritma service placement? Tidak diasumsikan algoritma tertentu harus unggul.

Yang tetap: topologi (dibangun dari beban NOMINAL baseline dan dipakai ulang di semua kondisi; jumlah node TIDAK dihitung ulang
dari FPS hotspot), 40 kamera, satu modul DET per kamera, biaya DET, ukuran frame/respons, deadline 200 ms, total 400
request/detik, placement statis, emisi 10 s + drain 10 s.
Yang berubah: laju frame per kamera. FPS_hotspot = FPS_BASE x k; FPS_lain = (total - N_hot x FPS_hotspot) / (N - N_hot).
Pola kedatangan tetap periodik dengan fase awal acak; FPS tiap kamera konstan dalam satu run.

Asal tiap angka: Desain = pilihan penelitian ini (asumsi, bukan data kepadatan kendaraan).
Nilai ditetapkan sebelum hasil sapuan dilihat; faktor dipilih dari batas kapasitas perangkat profil CPU-only (batas satu layanan
L1 Pi 5 10,75 FPS, L2 Orin Nano 15,69 FPS; L3 menampung 4 layanan sampai 16,21 FPS, 3 sampai 21,62 FPS, 2 sampai 32,4 FPS;
IPT L2/L3 turunan rasio MIPS 7-Zip), bukan dari hasil pilot.
"""
import random

from config.users_params import DEADLINE_MS, FPS_BASE

PROFILE_VERSION = 'concentration-location-v2'

# Desain: kelompok hotspot per ID persimpangan di data/cameras_CITYFLOW_EST.csv; masing-masing tepat 12 kamera.
HOTSPOT_LOCATIONS = {
    'H1': ('i02', 'i03'),          # 6 + 6; zona S03 dan S04
    'H2': ('i03', 'i06', 'i07'),   # 6 + 3 + 3; seluruhnya S04 (zona dengan 10 L2)
    'H3': ('i00', 'i01', 'i06'),   # 5 + 4 + 3; S01, S02, dan S04 (zona S01 dan S02 masing-masing 2 L2)
}
HOTSPOT_CAMERAS = 12
CONCENTRATION_FACTORS = (1.5, 1.6, 2.0, 2.25)   # Desain: k; 1,0 adalah kondisi merata. 1,5/1,6 mengapit batas L2 (15,69 FPS)
UNIFORM = 'uniform'

# Validasi tambahan (bukan matriks utama): hotspot HETEROGEN dengan rata-rata tetap 10 k = 16 FPS (k = 1,6). Dari 12 kamera hotspot,
# 6 "berat" mengirim 16 + s FPS dan 6 "ringan" 16 - s FPS; kamera non-hotspot tetap (400 - 192) / 28 = 52/7 FPS. Rata-rata 16 FPS dipilih
# karena hotspot ringan (15, 14, 12 FPS) berada di bawah batas L2 15,69 FPS, sedangkan rata-ratanya di atas batas itu. Kamera berat dipilih acak
# per run dengan SEED POLA tersendiri (bukan seed fase atau seed pencarian); dalam satu lokasi dan run, kamera berat yang sama dipakai untuk
# semua nilai s. H1 dan H3 adalah dua pola yang sengaja dipilih untuk membatasi biaya (Desain).
HETEROGENEOUS_LOCATIONS = ('H1', 'H3')
HETEROGENEOUS_FACTOR = 1.6
HETEROGENEOUS_SPREADS = (1.0, 2.0, 4.0)   # Desain: s (FPS)
HEAVY_HOTSPOT_CAMERAS = 6


def condition_name(location, factor):
    return f"{location}_k{factor:.2f}".replace('.', 'p')


def conditions():
    """Nama seluruh kondisi: merata (sekali) lalu tiap lokasi x tiap faktor."""
    return [UNIFORM] + [condition_name(loc, k) for loc in HOTSPOT_LOCATIONS for k in CONCENTRATION_FACTORS]


def heterogeneous_name(location, spread):
    return f"{condition_name(location, HETEROGENEOUS_FACTOR)}_s{spread:.0f}"


def heterogeneous_conditions():
    return [heterogeneous_name(loc, s) for loc in HETEROGENEOUS_LOCATIONS for s in HETEROGENEOUS_SPREADS]


def all_conditions():
    return conditions() + heterogeneous_conditions()


def parse_condition(name):
    """(lokasi, faktor) untuk kondisi non-merata, atau None untuk 'uniform'. Kondisi heterogen: lihat parse_spread."""
    if name == UNIFORM:
        return None
    for loc in HETEROGENEOUS_LOCATIONS:
        for spread in HETEROGENEOUS_SPREADS:
            if name == heterogeneous_name(loc, spread):
                return loc, HETEROGENEOUS_FACTOR
    for loc in HOTSPOT_LOCATIONS:
        for k in CONCENTRATION_FACTORS:
            if name == condition_name(loc, k):
                return loc, k
    raise ValueError(f'Kondisi beban tidak dikenal: {name}')


def parse_spread(name):
    """Sebaran s untuk kondisi heterogen, atau None."""
    for loc in HETEROGENEOUS_LOCATIONS:
        for spread in HETEROGENEOUS_SPREADS:
            if name == heterogeneous_name(loc, spread):
                return spread
    return None


def per_camera_load(condition, cameras, deadline_ms=DEADLINE_MS, pattern_seed=None):
    """Laju frame, deadline, dan penanda hotspot per kamera (urutan sama dengan `cameras`). Kesalahan manifest menghentikan proses.
    Kondisi heterogen membutuhkan pattern_seed (seed pola, terpisah dari seed fase dan seed pencarian)."""
    parsed = parse_condition(condition)
    spread = parse_spread(condition)
    heavy = []
    n = len(cameras)
    fps = [float(FPS_BASE)] * n
    hot = [False] * n
    location = factor = None
    if parsed is not None:
        location, factor = parsed
        known = {cam['intersection_id'] for cam in cameras}
        missing = sorted(set(HOTSPOT_LOCATIONS[location]) - known)
        if missing:
            raise ValueError(f'Persimpangan {missing} untuk {location} tidak ada di manifest kamera')
        ids = [cam['cam_id'] for cam in cameras]
        if len(set(ids)) != n:
            raise ValueError('cam_id pada manifest harus unik')
        hot = [cam['intersection_id'] in HOTSPOT_LOCATIONS[location] for cam in cameras]
        n_hot = sum(hot)
        if n_hot != HOTSPOT_CAMERAS:
            raise ValueError(f'{location} harus menghasilkan tepat {HOTSPOT_CAMERAS} kamera hotspot, ditemukan {n_hot}')
        hot_fps = FPS_BASE * factor
        other_fps = (FPS_BASE * n - n_hot * hot_fps) / (n - n_hot)
        if other_fps <= 0:
            raise ValueError('Faktor terlalu besar: total request/detik tidak bisa dijaga sama')
        fps = [hot_fps if h else other_fps for h in hot]
        if spread is not None:
            if pattern_seed is None:
                raise ValueError('Kondisi heterogen membutuhkan pattern_seed')
            hot_idx = [i for i, h in enumerate(hot) if h]
            heavy_idx = set(random.Random(f'{pattern_seed}|heavy').sample(hot_idx, HEAVY_HOTSPOT_CAMERAS))
            fps = [(hot_fps + spread if i in heavy_idx else hot_fps - spread) if h else other_fps for i, h in enumerate(hot)]
            heavy = [cameras[i]['cam_id'] for i in sorted(heavy_idx)]
    return dict(version=PROFILE_VERSION, condition=condition, location=location, factor=factor, spread=spread,
                pattern_seed=pattern_seed if spread is not None else None, heavy_hotspot_cameras=heavy,
                hotspot_class=[('heavy' if c['cam_id'] in heavy else ('light' if spread is not None else 'hotspot')) if h else None
                               for c, h in zip(cameras, hot)],
                hotspot_intersections=list(HOTSPOT_LOCATIONS[location]) if location else [],
                fps=fps, deadline=[float(deadline_ms)] * n, hotspot=hot, nominal_requests_per_second=sum(fps),
                hotspot_cameras=[cam['cam_id'] for cam, h in zip(cameras, hot) if h])
