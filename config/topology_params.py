"""
Parameter topologi hierarkis smart city (OpenFog RA Sec. 7.1, IEEE 1934).

Perangkat (profil CPU-only): L1 = Raspberry Pi 5, L2 = NVIDIA Jetson Orin Nano (CPU), L3 = mini PC AMD Ryzen 9 7940HS,
cloud = AWS EC2 m8a.8xlarge. Link mengikuti Samani et al. (2023), Table IV.

Asal tiap angka ditulis di komentarnya:
  Sumber      = diambil dari literatur
  Turunan     = dihitung dari angka bersumber
  Desain      = pilihan penelitian ini
  Placeholder = perkiraan sementara, belum ada dasar

Satuan: BW bytes/ms (1 Mbit/s = 125 bytes/ms; adapter YAFS membaginya dengan 1e6),
IPT inst/ms, RAM MB, waktu ms. Jumlah core tidak dimodelkan (node hanya punya IPT dan RAM).
"""
from config.app_params import DET_INSTRUCTIONS


def mbps(x: float) -> float:
    return x * 125


# Kapasitas CPU relatif: 7-Zip Compression Rating multi-thread (MIPS), OpenBenchmarking.org (pts/compress-7zip).
# Hanya rasio antartier yang dipakai; ID hasil dicantumkan agar bisa dilacak.
# Catatan versi: L1 dan L2 berasal dari satu berkas dengan 7-Zip 22.01; L3 dan cloud dari berkas terpisah dengan 7-Zip 25.00.
# Rasio L3/L1 dan cloud/L1 jadi mencampur versi. Pi 5 pada 2,4 GHz dengan 7-Zip 25.00: 12138 MIPS (2510074-NE-RPIBENCHL17);
# 24.05: 12133 (2512269-NE-BROADCOMB20), sekitar 8,7% di atas nilai 22.01. Rasio L3 versi-sama -> IPT L3 sekitar 5547
# (profil utama dipertahankan).
MIPS = {
    "L1": 11163,     # Sumber: Raspberry Pi 5 (bcm2712), 7-Zip 22.01, rata-rata 15 run, hasil 2406280-NE-2405073NE12
    "L2": 16282,     # Sumber: Jetson Orin Nano 8GB (Cortex-A78AE 6C), 7-Zip 22.01, rata-rata 4 run, hasil 2406280-NE-2405073NE12
    "L3": 67322,     # Sumber: AMD Ryzen 9 7940HS (8C/16T), 7-Zip 25.00, hasil 2602262-NE-BENCHMARK23
    "CLOUD": 265671, # Sumber: AWS EC2 m8a.8xlarge (32 vCPU), 7-Zip 25.00, hasil 2510154-NE-2510142NE60
}
RAM_MB = {
    "L1": 8 * 1024,      # Sumber: Raspberry Pi 5 varian 8 GB (Desain: pilihan varian)
    "L2": 8 * 1024,      # Sumber: Jetson Orin Nano 8 GB
    "L3": 32 * 1024,     # Placeholder: RAM mini PC 7940HS tidak tercantum di hasil acuan; Desain 32 GB
    "CLOUD": 128 * 1024, # Sumber: AWS m8a.8xlarge 128 GiB (admission cloud tetap tidak dibatasi)
}

# Jangkar waktu DET (SSD MobileNet V1, 300x300, CPU-only, TensorFlow Lite) pada Raspberry Pi 5: 93 ms.
# Sumber: Alqahtani et al., arXiv 2409.16808, Fig. 4(e). Semua tier diasumsikan menjalankan DET di CPU (GPU tidak dimodelkan).
PI5_DET_MS = 93

# Turunan: IPT L1 = DET_INSTRUCTIONS / waktu DET Pi 5 (terukur). Tier lain = IPT L1 x rasio MIPS 7-Zip terhadap L1
# (turunan, bukan speedup terukur; rasio MIPS Pi 5 / Pi 4 = 2,45 vs rasio waktu DET terukur 209/93 = 2,25 di [14]).
_L1_IPT = DET_INSTRUCTIONS / PI5_DET_MS


def _ipt_cpu(tier: str) -> int:
    return round(_L1_IPT * MIPS[tier] / MIPS["L1"])


NODE_CLASSES = {
    "L1": {"hw": "Raspberry Pi 5", "IPT": round(_L1_IPT), "RAM": RAM_MB["L1"]},
    "L2": {"hw": "Jetson Orin Nano (CPU)", "IPT": _ipt_cpu("L2"), "RAM": RAM_MB["L2"]},
    "L3": {"hw": "Mini PC Ryzen 9 7940HS", "IPT": _ipt_cpu("L3"), "RAM": RAM_MB["L3"]},
}
CLOUD_ATTRS = {"hw": "AWS m8a.8xlarge", "IPT": _ipt_cpu("CLOUD"), "RAM": RAM_MB["CLOUD"], "type": "CLOUD"}

# Samani hanya memberi rentang, jadi dipakai nilai tengahnya (Desain).
# Semua node fog memakai rentang link lokal (AAU) Samani Table IV.
# Latensi Samani diukur dengan ICMP echo, yaitu RTT. ASUMSI EKSPLISIT (Desain), berlaku sama untuk semua link: nilai tengah
# rentang diperlakukan sebagai RTT dan PR satu arah = RTT / 2. YAFS menghitung PR satu arah dan melewatkannya dua kali pada
# request-response.
FOG_RTT_MS = (1 + 2) / 2                      # Sumber: 1-2 ms; nilai tengah = Desain
_FOG_LINK = {"BW": mbps((300 + 920) / 2), "PR": FOG_RTT_MS / 2}   # Sumber: 300-920 Mbit/s; PR = RTT/2 = 0,75 ms (Asumsi)
CLOUD_RTT_MS = (15 + 100) / 2                 # Sumber: 15-100 ms; nilai tengah = Desain
CLOUD_PR_MS = CLOUD_RTT_MS / 2                # Asumsi RTT/2 = 28,75 ms

# Ukuran topologi (aturan di generator/hierarchical_topology.py).
# Desain: batas pengelompokan kamera per L1 (keputusan deployment). BUKAN batas port perangkat L1 dan bukan ketentuan
# OpenFog/IEEE; detektor sebuah kamera boleh ditempatkan di tier lain, jadi ini bukan batas kapasitas detektor.
C_ATTACH = 2
# Desain: target pemanfaatan IPT saat PERENCANAAN (sizing): aliran per node tier t = lantai(RHO_MAX x IPT_t / beban).
# Admission penempatan tetap menerima sampai 100% IPT; jadi RHO_MAX < 1 adalah cadangan perencanaan, belum batas
# yang ditegakkan. Skenario tunggal memakai 1,0; nilai lain hanya lewat opsi CLI di luar skenario.
RHO_MAX = 1.0

# Desain: pohon murni. Tidak ada link L1-L1 atau L2-L2; lalu lintas antarnode setingkat lewat induknya.
# PR = propagasi satu arah (ms); pada request-response dihitung dua kali.
LINK_CLASSES = {
    "L1-L2": dict(_FOG_LINK),
    "L2-L3": dict(_FOG_LINK),
    "L3-CLOUD": {"BW": mbps((100 + 710) / 2), "PR": CLOUD_PR_MS},   # Sumber: 100-710 Mbit/s
}
