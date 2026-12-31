"""
Source kamera: periodik, 1000/fps ms, dengan fase awal acak per kamera.
Asal tiap angka ditulis di komentarnya: Sumber (literatur) atau Desain (pilihan penelitian ini).
"""
FPS_BASE = 10   # Sumber: mayoritas video CityFlow 10 FPS (Tang et al., 2019). Desain: semua kamera diseragamkan

# Deadline untuk desain "deadline tetap" (ms), per layanan (satu request = satu deteksi per frame).
# Sumber: Samani et al. (2023), Table V, "Video processing": deadline layanan 100-300 ms. Tabel itu tidak punya
# entri deteksi kendaraan; Desain: kategori video processing, titik tengah rentang, nilai tunggal untuk semua kamera.
DEADLINE_MS = 200.0

# Desain beban: satu level (jumlah modul, pengali fps, deadline tetap?) = satu modul DET pada fps nominal, deadline tetap
# DEADLINE_MS. Konsentrasi beban (uji stres) didefinisikan terpisah di config/load_profiles.py.
DESIGNS = {
    "normal": [(1, 1.0, True)],
}


def level_label(design: str, level: tuple):
    """Nilai pada sumbu yang berubah (jumlah modul atau pengali fps); dipakai sebagai 'workload' pada hasil."""
    return level[0] if design == "app-layering" else level[1]
