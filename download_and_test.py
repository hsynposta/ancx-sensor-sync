"""
IRIS Gerçek Veri — İki Ayrı Fiziksel İstasyon
===============================================
1. ANMO'ya en yakın istasyonları otomatik bul (FDSN station servisi)
2. En yakın çiftten veri indir
3. Bandpass + spectral whitening
4. Yapay offset ekle → cross-correlation ile kurtar → karşılaştır
"""

import urllib.request
import urllib.parse
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import os, math

OUTDIR = os.path.dirname(os.path.abspath(__file__))
BASE_TS  = "http://service.iris.edu/irisws/timeseries/1/query"
BASE_STA = "http://service.iris.edu/fdsnws/station/1/query"

# Tohoku P-dalgası penceresi — yüksek SNR
TSTART = "2011-03-11T05:54:30"
TEND   = "2011-03-11T05:57:30"

# ─────────────────────────────────────────────
# ADIM 1: ANMO'ya yakın istasyonları bul
# ─────────────────────────────────────────────

ANMO_LAT, ANMO_LON = 34.946, -106.457

def haversine(lat1, lon1, lat2, lon2):
    R = 6371
    dlat = math.radians(lat2 - lat1)
    dlon = math.radians(lon2 - lon1)
    a = math.sin(dlat/2)**2 + math.cos(math.radians(lat1)) * math.cos(math.radians(lat2)) * math.sin(dlon/2)**2
    return R * 2 * math.asin(math.sqrt(a))

def find_nearby(lat, lon, maxrad_deg=2.0):
    url = (f"{BASE_STA}?latitude={lat}&longitude={lon}"
           f"&maxradius={maxrad_deg}&channel=BHZ"
           f"&starttime={TSTART}&endtime={TEND}"
           f"&format=text&level=station")
    print(f"Yakın istasyonlar aranıyor (r < {maxrad_deg}° ≈ {int(maxrad_deg*111)}km)...")
    try:
        with urllib.request.urlopen(url, timeout=20) as r:
            lines = r.read().decode().strip().split("\n")
        stations = []
        for line in lines[1:]:
            p = line.split("|")
            if len(p) >= 6:
                net, sta = p[0].strip(), p[1].strip()
                try:
                    slat, slon = float(p[2]), float(p[3])
                    dist = haversine(lat, lon, slat, slon)
                    if not (net == "IU" and sta == "ANMO"):
                        stations.append((dist, net, sta, slat, slon))
                except ValueError:
                    pass
        stations.sort()
        print(f"  Bulunan {len(stations)} istasyon:")
        for dist, net, sta, slat, slon in stations[:6]:
            print(f"    {net}.{sta:6s}  {dist:6.1f} km  ({slat:.2f}°N, {slon:.2f}°E)")
        return stations
    except Exception as e:
        print(f"  Arama hatası: {e}")
        return []

nearby = find_nearby(ANMO_LAT, ANMO_LON, maxrad_deg=2.0)

# ─────────────────────────────────────────────
# ADIM 2: Veri indir
# ─────────────────────────────────────────────

def fetch(net, sta, loc, cha, t1, t2):
    url = (f"{BASE_TS}?net={net}&sta={sta}&loc={loc}&cha={cha}"
           f"&starttime={t1}&endtime={t2}&output=ascii")
    print(f"  İndiriliyor: {net}.{sta}.{loc}.{cha} ...", end=" ", flush=True)
    try:
        with urllib.request.urlopen(url, timeout=30) as r:
            raw = r.read().decode()
        lines = [l for l in raw.strip().split("\n") if l.strip()]
        data_lines = [l for l in lines
                      if l.strip() and not l.startswith('#') and not l[0].isalpha()]
        vals = [float(l.split()[-1]) for l in data_lines
                if len(l.split()) >= 1]
        data = np.array(vals, dtype=float)
        fs = 20.0
        for l in lines:
            if l[0].isalpha() or l.startswith('#'):
                for p in l.split(','):
                    try:
                        v = float(p.strip())
                        if 1.0 < v < 1000.0:
                            fs = v; break
                    except ValueError:
                        pass
        if len(data) > 100:
            print(f"OK ({len(data)} samples, {fs}Hz)")
            return data, float(fs)
        else:
            print(f"Yetersiz ({len(data)} sample)")
            return None, None
    except Exception as e:
        print(f"HATA: {e}")
        return None, None

# ANMO önce
print("\n=== Veri İndirme ===")
da, fsa = fetch("IU", "ANMO", "00", "BHZ", TSTART, TEND)
records = []
if da is not None:
    records.append({"data": da, "fs": fsa, "label": "IU.ANMO", "dist_km": 0})

# Yakın istasyonlardan ilk başarılı olanı al
# Hem loc=00 hem loc="" dene
second = None
for dist, net, sta, slat, slon in nearby[:8]:
    for loc in ["00", "", "  ", "--"]:
        d, fs = fetch(net, sta, loc, "BHZ", TSTART, TEND)
        if d is not None:
            second = {"data": d, "fs": fs,
                      "label": f"{net}.{sta} ({dist:.0f}km away)",
                      "dist_km": dist}
            break
    if second:
        break

if second:
    records.append(second)
    print(f"\n✓ İki ayrı fiziksel istasyon bulundu!")
    print(f"  A: {records[0]['label']}")
    print(f"  B: {records[1]['label']}")
else:
    print("\nYakın ikinci istasyon bulunamadı.")
    print("Fallback: ANMO loc=10 (farklı vault derinliği — aynı yer, farklı sensör)")
    d10, fs10 = fetch("IU", "ANMO", "10", "BHZ", TSTART, TEND)
    if d10 is not None:
        records.append({"data": d10, "fs": fs10,
                        "label": "IU.ANMO.10.BHZ (farklı vault)", "dist_km": 0})
    else:
        print("ANMO.10 de yok — self-coherence testi")
        records.append({
            "data": records[0]["data"].copy(), "fs": records[0]["fs"],
            "label": "IU.ANMO (kopya)", "dist_km": 0
        })

# ─────────────────────────────────────────────
# ADIM 3: Ön işleme
# ─────────────────────────────────────────────

def bandpass(x, fs, flo=1.0, fhi=8.0):
    N = len(x)
    X = np.fft.rfft(x)
    freqs = np.fft.rfftfreq(N, 1.0/fs)
    X *= (freqs >= flo) & (freqs <= fhi)
    return np.fft.irfft(X, n=N)

def whiten(x, eps=1e-3):
    X = np.fft.rfft(x)
    X /= (np.abs(X) + eps * np.abs(X).max())
    return np.fft.irfft(X, n=len(x))

def preprocess(x, fs):
    x = x - np.mean(x)
    x = bandpass(x, fs)
    x = whiten(x)
    return x / (np.std(x) + 1e-9)

N  = min(len(r["data"]) for r in records)
fs = records[0]["fs"]
xr = records[0]["data"][:N]
yr = records[1]["data"][:N]
x  = preprocess(xr.copy(), fs)
y  = preprocess(yr.copy(), fs)

# ─────────────────────────────────────────────
# ADIM 4: Cross-korelasyon
# ─────────────────────────────────────────────

def xcorr(x, y):
    N = len(x)
    Fx = np.fft.rfft(x, n=2*N)
    Fy = np.fft.rfft(y, n=2*N)
    cc = np.fft.irfft(np.conj(Fx) * Fy)
    lags = np.concatenate([np.arange(0, N+1), np.arange(-N+1, 0)])
    peak = np.argmax(cc[:2*N])
    return lags[peak], cc[:2*N], lags[:2*N]

d0, _, _ = xcorr(x, y)  # doğal gecikme (propagasyon veya 0)

print(f"\n=== Cross-Korelasyon Deneyi ===")
print(f"A: {records[0]['label']}  |  B: {records[1]['label']}")
print(f"Doğal gecikme (offset=0): {d0/fs*1000:.1f}ms")
print(f"\n{'Gerçek offset':>14} | {'Tahmin':>10} | {'Hata':>10} | {'Durum':>8}")
print("-" * 52)

test_offsets = [0.0, 0.5, 1.0, 2.0, 3.0, 5.0, 10.0]
results = []
for true_s in test_offsets:
    samp = int(true_s * fs)
    d, cc, lags = xcorr(x, np.roll(y, samp))
    net_d = d - d0
    est_s = net_d / fs
    err_ms = abs(true_s - est_s) * 1000
    ok = "✓" if err_ms < 2 * (1000/fs) else "✗"
    results.append({"true_s": true_s, "est_s": est_s, "err_ms": err_ms, "ok": ok})
    print(f"  {true_s:>8.1f}s    | {est_s:>8.3f}s   | {err_ms:>7.1f}ms  | {ok}")

# ─────────────────────────────────────────────
# FİGÜR
# ─────────────────────────────────────────────

fig, axes = plt.subplots(2, 2, figsize=(14, 9))

# (0,0) Ham sinyal
ax = axes[0,0]
t = np.arange(min(int(30*fs), N)) / fs
ax.plot(t, xr[:len(t)]/(np.std(xr)+1e-9), 'b-', lw=0.6, alpha=0.8,
        label=records[0]['label'])
ax.plot(t, yr[:len(t)]/(np.std(yr)+1e-9)+5, 'r-', lw=0.6, alpha=0.8,
        label=records[1]['label'])
ax.set_title("Ham Sismik Kayıt — Tohoku P-dalgası\n(IRIS, 2011-03-11 ~05:55 UTC)",
             fontsize=9, fontweight='bold')
ax.set_xlabel("Zaman (s)"); ax.legend(fontsize=8); ax.grid(alpha=0.3)

# (0,1) İşlenmiş sinyal
ax = axes[0,1]
ax.plot(t, x[:len(t)], 'b-', lw=0.6, alpha=0.8, label=f'{records[0]["label"]} (işlenmiş)')
ax.plot(t, y[:len(t)]+3, 'r-', lw=0.6, alpha=0.8, label=f'{records[1]["label"]} (işlenmiş)')
ax.set_title("Bandpass (1-8 Hz) + Spectral Whitening",
             fontsize=9, fontweight='bold')
ax.set_xlabel("Zaman (s)"); ax.legend(fontsize=8); ax.grid(alpha=0.3)

# (1,0) Cross-corr peak (2s örneği)
ax = axes[1,0]
true_ex = 2.0
d_ex, cc_ex, lags_ex = xcorr(x, np.roll(y, int(true_ex*fs)))
w = int(8*fs)
ctr = len(lags_ex)//2
lag_ms = np.roll(lags_ex, ctr)/fs*1000
cc_r   = np.roll(cc_ex, ctr)
ax.plot(lag_ms[ctr-w:ctr+w], cc_r[ctr-w:ctr+w], 'b-', lw=1.3)
net_ex = (d_ex - d0)/fs*1000
ax.axvline(net_ex, color='red', lw=2.5, ls='--',
           label=f'Tahmin: {net_ex:.0f}ms')
ax.axvline(true_ex*1000, color='green', lw=2.5, ls=':',
           label=f'Gerçek: {true_ex*1000:.0f}ms')
ax.set_title("Cross-Korelasyon Tepe Noktası\n(2s offset)", fontsize=9, fontweight='bold')
ax.set_xlabel("Gecikme (ms)"); ax.legend(fontsize=9); ax.grid(alpha=0.3)

# (1,1) Hata özeti
ax = axes[1,1]
true_v = [r["true_s"] for r in results]
err_v  = [r["err_ms"] for r in results]
colors = ['#2ecc71' if r["ok"]=="✓" else '#e74c3c' for r in results]
bars = ax.bar(range(len(true_v)), err_v, color=colors, edgecolor='black', alpha=0.85)
ax.axhline(2*1000/fs, color='orange', ls='--', lw=1.5,
           label=f'2 sample = {2*1000/fs:.0f}ms eşiği')
ax.set_xticks(range(len(true_v)))
ax.set_xticklabels([f'{v:.1f}s' for v in true_v])
ax.set_xlabel("Gerçek offset"); ax.set_ylabel("Tahmin hatası (ms)")
ax.set_title("Offset Tahmin Hatası\nYeşil = başarılı", fontsize=9, fontweight='bold')
ax.legend(fontsize=9); ax.grid(axis='y', alpha=0.3)
for bar, e in zip(bars, err_v):
    ax.text(bar.get_x()+bar.get_width()/2,
            max(bar.get_height(), 1),
            f'{e:.0f}ms', ha='center', va='bottom', fontsize=8)

dist_str = f" ({records[1]['dist_km']:.0f}km uzakta)" if records[1]['dist_km'] > 0 else ""
fig.suptitle(
    f'Cross-Korelasyon ile Saat Ofseti Kurtarma — GERÇEK IRIS Verisi\n'
    f'{records[0]["label"]}  ×  {records[1]["label"]}{dist_str}\n'
    f'Tohoku 2011 P-dalgası, Bandpass 1-8Hz + Spectral Whitening',
    fontsize=10, fontweight='bold', y=1.02)
plt.tight_layout()
out = os.path.join(OUTDIR, "fig_real_data.png")
plt.savefig(out, dpi=150, bbox_inches='tight')
print(f"\nFigür: {out}")
