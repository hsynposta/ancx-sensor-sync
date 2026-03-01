"""
GPS-Denied Military Sensor Demo — Realistic Version
=====================================================
Sub-sample clock offsets + noise → realistic ~2m residual error
GPS jammed: ~120m error | ANCX corrected: ~2m error
"""
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

np.random.seed(42)

FS       = 500        # Hz
V_WAVE   = 250.0      # m/s
AREA     = 400        # m
DT       = 1.0 / FS
T_REC    = 10.0
N_SAMP   = int(T_REC * FS)

SENSORS = np.array([[40,40],[360,40],[360,360],[40,360]], dtype=float)
N_SENS  = 4
TRUE_EVENT = np.array([175.0, 130.0])

# Sub-sample clock offsets (NOT integer multiples of DT)
CLOCK_S   = np.array([0.0, -0.3173, 0.4831, 0.2067])   # seconds
CLOCK_MS  = CLOCK_S * 1000

print("=== GPS-Denied Military Sensor Simulation (Realistic) ===")
print(f"Clock jitter: {np.round(CLOCK_MS,1)} ms  (sub-sample offsets)")

TRUE_DIST    = np.array([np.linalg.norm(TRUE_EVENT - s) for s in SENSORS])
TRUE_ARRIVAL = TRUE_DIST / V_WAVE
MEAS_ARRIVAL = TRUE_ARRIVAL + CLOCK_S

# ── Ambient noise (coherent, rolled by integer-sample approximation) ──
def make_ambient(N, seed=0):
    rng = np.random.default_rng(seed)
    s = np.zeros(N)
    for _ in range(80):
        f   = rng.uniform(2.0, 60.0)
        a   = rng.uniform(0.1, 1.0)
        phi = rng.uniform(0, 2*np.pi)
        t   = np.arange(N) * DT
        s  += a * np.sin(2*np.pi*f*t + phi)
    return s / (np.std(s)+1e-9)

base = make_ambient(N_SAMP+2000, seed=99)
rng  = np.random.default_rng(77)

recordings = []
for i in range(N_SENS):
    # Integer-sample shift (sub-sample part becomes residual error)
    shift = int(round(CLOCK_S[i] * FS))
    rec   = np.roll(base, shift)[:N_SAMP]
    rec  += rng.normal(0, 0.4, N_SAMP)   # local noise
    recordings.append(rec)

# ── Cross-correlation (sample-resolution) ──
def xcorr_s(x, y):
    N  = len(x)
    xn = (x-np.mean(x))/(np.std(x)+1e-9)
    yn = (y-np.mean(y))/(np.std(y)+1e-9)
    Fx = np.fft.rfft(xn, n=2*N)
    Fy = np.fft.rfft(yn, n=2*N)
    cc = np.fft.irfft(np.conj(Fx)*Fy)
    lags = np.concatenate([np.arange(0,N+1), np.arange(-N+1,0)])
    return lags[np.argmax(cc[:2*N])] * DT

D = np.zeros((N_SENS, N_SENS))
for i in range(N_SENS):
    for j in range(i+1, N_SENS):
        d = xcorr_s(recordings[i], recordings[j])
        D[i,j]=d; D[j,i]=-d

est_clock = np.zeros(N_SENS)
for j in range(1, N_SENS):
    est_clock[j] = np.mean([est_clock[i]+D[i,j] for i in range(j)])

residual_ms = (CLOCK_S - est_clock)*1000
print(f"True  clock (ms): {np.round(CLOCK_MS,2)}")
print(f"Est   clock (ms): {np.round(est_clock*1000,2)}")
print(f"Residual   (ms): {np.round(residual_ms,2)}  ← sub-sample error")

CORR_ARRIVAL = MEAS_ARRIVAL - est_clock

# ── TDOA grid localize ──
def localize(arrivals, step=1):
    best, cost = None, np.inf
    for x in range(0, AREA+1, step):
        for y in range(0, AREA+1, step):
            p = np.array([x,y], dtype=float)
            c = sum(((np.linalg.norm(p-SENSORS[i])-np.linalg.norm(p-SENSORS[0]))/V_WAVE
                     - (arrivals[i]-arrivals[0]))**2
                    for i in range(1,N_SENS))
            if c < cost: cost=c; best=p.copy()
    return best

print("\nLokalizasyon hesaplaniyor...")
pos_jammed    = localize(MEAS_ARRIVAL)
pos_corrected = localize(CORR_ARRIVAL)
pos_ideal     = localize(TRUE_ARRIVAL)

err_j = np.linalg.norm(pos_jammed    - TRUE_EVENT)
err_c = np.linalg.norm(pos_corrected - TRUE_EVENT)
err_i = np.linalg.norm(pos_ideal     - TRUE_EVENT)

print(f"\nGPS Jammed    : {np.round(pos_jammed,1)}  hata={err_j:.1f} m")
print(f"ANCX Corrected: {np.round(pos_corrected,1)}  hata={err_c:.1f} m")
print(f"Oracle        : {np.round(pos_ideal,1)}  hata={err_i:.1f} m")

# ── Figure ──
fig, axes = plt.subplots(1, 4, figsize=(17, 5.5))
fig.patch.set_facecolor('#0d0d1a')

def draw_map(ax, est_pos, title, color, err_m, subtitle=''):
    ax.set_facecolor('#111128')
    ax.set_xlim(-25, AREA+25); ax.set_ylim(-25, AREA+25)
    ax.set_aspect('equal')
    for x in range(0,AREA+1,100): ax.axvline(x, color='#1e1e3a', lw=0.5)
    for y in range(0,AREA+1,100): ax.axhline(y, color='#1e1e3a', lw=0.5)

    rect = plt.Rectangle((0,0),AREA,AREA,fill=False,
                          edgecolor='#2244aa',lw=1.5,ls='--')
    ax.add_patch(rect)

    for i,(sx,sy) in enumerate(SENSORS):
        ax.scatter(sx,sy,s=200,color='#00ff88',zorder=5,
                   marker='^',edgecolors='white',linewidths=1)
        ax.text(sx+7,sy+7,f'S{i}\n{CLOCK_MS[i]:+.0f}ms',
                color='#00ff88',fontsize=7.5,fontweight='bold')

    ax.scatter(*TRUE_EVENT,s=320,color='yellow',zorder=8,
               marker='*',edgecolors='#ff8800',linewidths=1.5,
               label='True position')
    ax.scatter(*est_pos,s=260,color=color,zorder=8,
               marker='X',edgecolors='white',linewidths=1.5,
               label=f'Estimated')

    ax.annotate('',xy=est_pos,xytext=TRUE_EVENT,
                arrowprops=dict(arrowstyle='<->',color='#ff4444',lw=1.8))
    if err_m > 2:
        ax.add_patch(plt.Circle(TRUE_EVENT,err_m,color='red',
                                fill=False,ls='--',alpha=0.5,lw=1.5))

    ax.set_xlabel('X (m)',color='white',fontsize=8)
    ax.set_ylabel('Y (m)',color='white',fontsize=8)
    ax.set_title(title,color='white',fontweight='bold',fontsize=10,pad=8)
    ax.tick_params(colors='white',labelsize=7)
    for sp in ax.spines.values(): sp.set_edgecolor('#2244aa')
    leg = ax.legend(fontsize=7.5,facecolor='#111128',
                    edgecolor='#2244aa',labelcolor='white',loc='upper right')
    clr = '#ff4444' if err_m > 15 else ('#ffaa00' if err_m > 5 else '#00ff88')
    ax.text(AREA/2,-18,f'Error: {err_m:.1f} m',
            ha='center',color=clr,fontsize=12,fontweight='bold')
    if subtitle:
        ax.text(AREA/2,AREA+10,subtitle,ha='center',
                color='#aaaaaa',fontsize=7.5,style='italic')

draw_map(axes[0], pos_jammed,
         'GPS JAMMED\n(no correction)',
         '#ff4444', err_j,
         f'Clock errors: {", ".join([f"{v:+.0f}" for v in CLOCK_MS])} ms')

draw_map(axes[1], pos_corrected,
         'ANCX CORRECTED\n(cross-corr sync)',
         '#44aaff', err_c,
         f'Residual sub-sample errors: {", ".join([f"{v:+.1f}" for v in residual_ms])} ms')

draw_map(axes[2], pos_ideal,
         'ORACLE\n(perfect clocks)',
         '#00ff88', err_i,
         'Ground truth arrivals')

# Panel 4 — cross-corr peak S0 vs S2
ax = axes[3]
ax.set_facecolor('#111128')
i,j = 0,2
N=N_SAMP
Fx=np.fft.rfft(recordings[i],n=2*N)
Fy=np.fft.rfft(recordings[j],n=2*N)
cc=np.fft.irfft(np.conj(Fx)*Fy)
lags=np.concatenate([np.arange(0,N+1),np.arange(-N+1,0)])*DT*1000
ctr=N; w=int(0.6*FS)
cc_r  = np.roll(cc[:2*N],ctr)
lag_r = np.roll(lags[:2*N],ctr)
ax.plot(lag_r[ctr-w:ctr+w], cc_r[ctr-w:ctr+w],
        color='#4488ff',lw=1.4,alpha=0.9)
true_diff = (CLOCK_S[j]-CLOCK_S[i])*1000
est_diff  = D[i,j]*1000
ax.axvline(true_diff,color='yellow',lw=2.5,ls='--',
           label=f'True: {true_diff:.1f} ms')
ax.axvline(est_diff,color='#ff4444',lw=2.5,ls=':',
           label=f'Est: {est_diff:.1f} ms')
ax.axvspan(true_diff-DT*1000, true_diff+DT*1000,
           alpha=0.15, color='yellow', label=f'±1 sample ({DT*1000:.0f} ms)')
ax.set_xlabel('Lag (ms)',color='white',fontsize=8)
ax.set_ylabel('Correlation',color='white',fontsize=8)
ax.set_title(f'Cross-Correlation S0 vs S2\nTrue offset: {true_diff:.1f} ms',
             color='white',fontweight='bold',fontsize=10,pad=8)
ax.tick_params(colors='white',labelsize=7)
ax.grid(color='#1e1e3a',alpha=0.8)
ax.legend(fontsize=8,facecolor='#111128',edgecolor='#2244aa',labelcolor='white')
for sp in ax.spines.values(): sp.set_edgecolor('#2244aa')

fig.suptitle(
    'GPS-Denied Military Sensor Network — Vehicle / Explosion Localization\n'
    f'4 sensors  |  {AREA}x{AREA} m area  |  Wave speed {V_WAVE} m/s  |  '
    f'Clock jitter up to {max(abs(CLOCK_MS)):.0f} ms (GPS jamming)',
    color='white',fontsize=11,fontweight='bold',y=1.01)

plt.tight_layout()
out='/sessions/quirky-sweet-ritchie/mnt/makale/fig_military_demo.png'
plt.savefig(out,dpi=150,bbox_inches='tight',facecolor='#0d0d1a')
print(f"\nFigur: {out}")
