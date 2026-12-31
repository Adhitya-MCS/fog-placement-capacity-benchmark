"""Study settings. The camera experiments use seed 101 and ten runs per condition."""
PROTOCOL_VERSION = "v6"
NORMAL_RUNS = 10            # Camera study
EXPLORATION_SEED = 101      # Desain: seed master eksplorasi, terpisah dari konfirmasi
CONFIRMATION_SEED = 202
CONFIRMATION_RUNS = 30

ONTIME_TARGET = 0.95   # Desain: target tercapai bila on-time delivery >= 0,95
ONTIME_SEVERE = 0.50   # Desain: degradasi berat bila on-time delivery < 0,50

# Desain: enam algoritma. Greedy, Nearest, MinLatency = pembanding konstruktif; GA dan PSO = dua pendekatan pencarian
# (klaim dibatasi pada algoritma yang diuji); Random = pencarian acak best-of-budget (anggaran evaluasi yang sama), batas bawah
# pencarian terarah.
CONFIRMATION_ALGORITHMS = ("Greedy", "Nearest", "MinLatency", "GA", "PSO", "Random")
BUDGET = 3000
EMISSION_MS = 10000.0   # Desain: jendela pembangkitan trafik
DRAIN_MS = 10000.0      # Desain: waktu tambahan agar request yang tertunda dapat selesai

