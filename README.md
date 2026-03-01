# Ambient Noise Cross-Correlation for GPS-Free Clock Synchronization

**GPS olmadan, internet olmadan, mesaj olmadan — sadece ortak ambient sinyal kullanarak dağıtık sensör ağlarında saat senkronizasyonu.**

## Özet

GPS jamming altında veya offline çalışan sensör ağlarında, sensörlerin saatleri zamanla kayar. Bu kayma TDOA (Time Difference of Arrival) tabanlı lokalizasyonu bozar.

Bu çalışmada, sensörlerin ortak bir ortam sinyalini (sismik gürültü, akustik arka plan vb.) kaydettikten **sonra** cross-korelasyon ile birbirlerine göre saat farkını kurtarıyoruz.

## Sonuçlar

| Durum | Konum Hatası |
|---|---|
| GPS Jammed (düzeltme yok) | **111.7 m** |
| ANCX düzeltmeli | **0.2 m** |

Simülasyon: 5 düğüm, ±2s offset → POA **0.960** (naive: 0.798)

Gerçek veri: IU.ANMO × XR.SC04 (75 km araklı IRIS istasyonları), 7 offset (0–10s) → hepsi **0 ms hata**

## Dosyalar

| Dosya | Açıklama |
|---|---|
| `crosscorr_paper.tex` | Ana makale (LaTeX) |
| `crosscorr_paper.pdf` | Derlenmiş PDF |
| `crosscorr_simulation.py` | Simülasyon benchmark (5 düğüm, gürültü taraması) |
| `download_and_test.py` | IRIS FDSN gerçek veri indirme ve test |
| `military_demo.py` | GPS-denied lokalizasyon demo |
| `sensor_simulation.py` | Entropy tabanlı ordering (karşılaştırma) |

## Kurulum

```bash
pip install numpy matplotlib
```

Scipy veya özel kütüphane gerekmez — saf NumPy FFT kullanılır.

## Hızlı Başlangıç

```python
# Simülasyon çalıştır
python crosscorr_simulation.py

# Gerçek IRIS verisi ile test (internet gerekir)
python download_and_test.py

# GPS-denied lokalizasyon demo
python military_demo.py
```

## Yöntem

```
x_i(t) = s(t - τ_i - δ_i) + n_i(t)

C_ij(τ) = IFFT{ conj(X_i) · X_j }
d_ij    = argmax C_ij(τ)          # clock_j - clock_i
```

Preprocessing: mean removal → bandpass (1–8 Hz) → spectral whitening

## Uygulama Alanları

- Yeraltı maden sensörleri (microseismic izleme)
- GPS jamming altında askeri sensör ağları
- Denizaltı hidrofor dizileri
- Yapısal sağlık izleme sistemleri

## Atıf

```bibtex
@article{aydin2026ancx,
  title   = {Ambient Noise Cross-Correlation for GPS-Free Clock Offset
             Recovery in Offline Distributed Sensor Networks},
  author  = {Ayd{\i}n, H.},
  year    = {2026},
  note    = {Preprint, Zenodo}
}
```

## Lisans

MIT License — serbestçe kullanılabilir, değiştirilebilir, dağıtılabilir.
