"""
rsa_pipeline.py: from raw ECG + respiration to time 1 vs time 2 scatterplots.

Written for the open test-retest dataset of Schumann et al. (2025, Scientific Data):
    https://doi.org/10.6084/m9.figshare.26359453.v1
    50 adults, two sessions one week apart, 15 min of ECG + respiration belt.
    Files are named 01_1.txt ... 51_2.txt  (participant_session).
    Columns: time (s), ECG (microvolts), respiration (volts).

SETUP     pip install numpy scipy pandas matplotlib
TRY IT    python rsa_pipeline.py --simulate demo_data        (makes fake data)
          python rsa_pipeline.py demo_data --out demo_results
REAL RUN  python rsa_pipeline.py path/to/figshare_folder --out results
INFANTS   add --age infant (to the simulation too); check the settings below first

SANITY CHECK on the real data: the authors report ICC = 0.81 for heart rate and 0.75
for RMSSD between sessions. Yours should land close; small differences are expected
because beat detection and artifact repair differ (they repaired nothing).

KNOWN BIAS: the heart samples breathing once per beat, so RSA is underestimated when
breathing is fast relative to heart rate. That is a limit of the signal, not a bug.

OUTPUT (in the --out folder)
    metrics.csv             one row per recording
    reliability.csv         r and ICC for every measure, between and within sessions
    fig1_check_*.png        one recording, step by step: LOOK AT THIS FIRST
    fig2_time1_time2.png    the scatterplots
    fig3_band_choice.png    does assuming a breathing band matter?
"""
import argparse
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import integrate, interpolate, signal

# ---------------------------------------------------------------- settings ---
# Everything you would change for another age group is here.
PRESETS = {
    "adult": dict(
        band=(0.12, 0.40),     # assumed breathing band, Hz
        min_ibi=0.40,          # shortest believable beat interval, s
        max_ibi=2.00,          # longest believable beat interval, s
        porges_hz=2.0,         # resampling rate for the Porges-style method
    ),
    # Starting values only. Check them against the methods section you want to match.
    "infant": dict(
        band=(0.24, 1.04),
        min_ibi=0.27,
        max_ibi=1.00,
        porges_hz=5.0,
    ),
}
RESAMPLE_HZ = 4.0       # even time base for the spectrum
WELCH_SECONDS = 64      # spectral window (frequency resolution = 1/64 Hz)
EPOCH_SECONDS = 30      # epoch length for the Porges-style method
MAX_PCT_FIXED = 5.0     # flag a recording if more than this % of beats were repaired

BLUE, ORANGE = "#257de0", "#f47230"
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e1e0d9"


# ------------------------------------------------------------ 1. load a file ---
def load_recording(path):
    """Return sampling rate (Hz), ECG, respiration. Copes with tabs, commas, headers."""
    with open(path, encoding="utf-8-sig", errors="replace") as f:
        head = [f.readline() for _ in range(20)]
    sample = head[-1] or head[0]
    if "\t" in sample:
        sep = "\t"
    elif ";" in sample:
        sep = ";"
    elif "," in sample:
        sep = ","
    else:
        sep = r"\s+"
    decimal = "," if ("," in sample and sep != ",") else "."

    def is_number_row(line):
        parts = re.split(sep, line.strip())
        try:
            [float(p.replace(",", ".")) for p in parts if p.strip()]
            return len(parts) >= 3
        except ValueError:
            return False

    skip = next((i for i, line in enumerate(head) if is_number_row(line)), None)
    if skip is None:
        raise ValueError("could not find three columns of numbers")
    x = pd.read_csv(path, sep=sep, decimal=decimal, header=None, skiprows=skip,
                    usecols=[0, 1, 2], encoding="utf-8-sig").dropna().to_numpy(float)
    t = x[:, 0]
    fs = (len(t) - 1) / (t[-1] - t[0])      # sampling rate from the time column
    if not 50 < fs < 20000:
        raise ValueError(f"sampling rate came out as {fs:.1f} Hz; is column 1 in seconds?")
    return fs, x[:, 1], x[:, 2]


# ------------------------------------------------------- 2. ECG -> beat times ---
def find_beats(ecg, fs, min_ibi):
    """Find R-waves: band-pass, emphasise steep slopes, pick peaks, refine."""
    sos = signal.butter(3, [5, 25], btype="band", fs=fs, output="sos")
    filtered = signal.sosfiltfilt(sos, ecg - np.median(ecg))
    energy = np.gradient(filtered) ** 2
    width = max(1, int(0.10 * fs))
    energy = np.convolve(energy, np.ones(width) / width, mode="same")

    # Threshold adapts: a fraction of the typical peak height in each 10 s block.
    block = int(10 * fs)
    starts = range(0, len(energy), block)
    heights = np.array([np.percentile(energy[s:s + block], 98) for s in starts])
    centres = np.array([s + block / 2 for s in starts])
    threshold = 0.25 * np.interp(np.arange(len(energy)), centres, signal.medfilt(heights, 3)
                                 if len(heights) >= 3 else heights)
    rough, _ = signal.find_peaks(energy, height=threshold, distance=int(min_ibi * fs))

    # Is the R-wave up or down in this lead? Decide once per recording.
    half = int(0.08 * fs)
    rough = rough[(rough > half) & (rough < len(ecg) - half - 1)]
    windows = np.array([filtered[r - half:r + half + 1] for r in rough])
    sign = 1 if np.median(windows.max(1)) >= np.median(-windows.min(1)) else -1
    peaks = rough - half + np.argmax(sign * windows, axis=1)
    peaks = np.unique(peaks)

    # Sub-sample timing with a parabola through the three points around each peak.
    y0, y1, y2 = (sign * filtered[peaks + k] for k in (-1, 0, 1))
    denom = y0 - 2 * y1 + y2
    shift = np.where(denom != 0, 0.5 * (y0 - y2) / np.where(denom == 0, 1, denom), 0)
    return (peaks + np.clip(shift, -0.5, 0.5)) / fs


# --------------------------------------------------- 3. beat times -> clean IBIs ---
def clean_ibis(beats, min_ibi, max_ibi):
    """Return beat times, repaired IBIs (ms), and a mask of the repaired ones.

    An IBI is suspect if it is impossible, or more than 25% away from the median of
    its neighbours. Suspect IBIs are interpolated. This is simple on purpose; for
    publication, inspect the beats by eye as well.
    """
    ibi = np.diff(beats)
    when = beats[1:]
    local = pd.Series(ibi).rolling(11, center=True, min_periods=3).median().to_numpy()
    bad = (ibi < min_ibi) | (ibi > max_ibi) | (np.abs(ibi - local) > 0.25 * local)
    fixed = ibi.copy()
    if bad.any() and (~bad).sum() > 10:
        fixed[bad] = np.interp(when[bad], when[~bad], ibi[~bad])
    return when, fixed * 1000.0, bad


def even_series(when, ibi_ms, hz):
    """Beats arrive unevenly, so interpolate IBIs onto an even time base."""
    grid = np.arange(when[0], when[-1], 1 / hz)
    return grid, interpolate.CubicSpline(when, ibi_ms)(grid)


# ------------------------------------------------------------ 4. respiration ---
def breathing(resp, fs):
    """Return belt signal at RESAMPLE_HZ, breaths/s, and the observed breathing band."""
    # Average down to 20 Hz first, then filter; fast and numerically safe.
    step = max(1, int(round(fs / 20)))
    n = len(resp) // step
    slow = resp[:n * step].reshape(n, step).mean(1)
    fs_slow = fs / step
    sos = signal.butter(2, [0.05, min(1.5, 0.45 * fs_slow)], btype="band",
                        fs=fs_slow, output="sos")
    slow = signal.sosfiltfilt(sos, slow - slow.mean())
    peaks, _ = signal.find_peaks(slow, prominence=0.5 * slow.std(), distance=int(0.6 * fs_slow))
    rates = fs_slow / np.diff(peaks)                # one rate per breath, Hz
    low, high = np.percentile(rates, [5, 95])
    band = (max(0.05, low - 0.02), high + 0.02)     # where this person really breathed
    return fs_slow, slow, float(np.median(rates)), band


# ------------------------------------------------------------ 5. RSA measures ---
def log_band_power(series, hz, band):
    """ln of spectral power (ms^2) within a band: the 'Fourier' route."""
    nper = min(len(series), int(WELCH_SECONDS * hz))
    f, p = signal.welch(series, hz, nperseg=nper, detrend="linear")
    fine = np.linspace(band[0], band[1], 400)       # integrate right up to the band edges
    return float(np.log(integrate.trapezoid(np.interp(fine, f, p), fine))), f, p


def porges_style(when, ibi_ms, hz, band):
    """Moving polynomial detrend, band-pass, ln variance per epoch, then average.

    'Porges-style', not the commercial software: expect close but not identical values.
    """
    _, x = even_series(when, ibi_ms, hz)
    x = x - signal.savgol_filter(x, window_length=21, polyorder=3)
    high = min(band[1], 0.48 * hz)
    sos = signal.butter(4, [band[0], high], btype="band", fs=hz, output="sos")
    x = signal.sosfiltfilt(sos, x)
    n = int(EPOCH_SECONDS * hz)
    epochs = x[:len(x) // n * n].reshape(-1, n)
    return float(np.mean(np.log(epochs.var(axis=1, ddof=1))))


def measures(when, ibi_ms, bad, resp, start, stop, cfg):
    """All measures for one stretch of a recording (start and stop in seconds)."""
    fs_slow, belt, rate, own_band = resp
    keep = (when >= start) & (when < stop)
    w, ibi, b = when[keep], ibi_ms[keep], bad[keep]
    grid, x = even_series(w, ibi, RESAMPLE_HZ)
    assumed, _, _ = log_band_power(x, RESAMPLE_HZ, cfg["band"])
    measured, _, _ = log_band_power(x, RESAMPLE_HZ, own_band)

    # Coupling: how tightly does heart period follow the belt at the breathing rate?
    belt_even = np.interp(grid, np.arange(len(belt)) / fs_slow, belt)
    f, coh = signal.coherence(x, belt_even, RESAMPLE_HZ,
                              nperseg=min(len(x), int(WELCH_SECONDS * RESAMPLE_HZ)))
    # RMSSD only uses pairs of neighbouring beats that were both left alone.
    d = np.diff(ibi)[~b[1:] & ~b[:-1]]
    return dict(
        heart_period_ms=ibi.mean(),
        heart_rate_bpm=60000 / ibi.mean(),
        rmssd_ms=float(np.sqrt(np.mean(d ** 2))),
        ln_rmssd=float(np.log(np.sqrt(np.mean(d ** 2)))),
        rsa_assumed=assumed,
        rsa_measured=measured,
        rsa_porges=porges_style(w, ibi, cfg["porges_hz"], cfg["band"]),
        coupling=float(np.interp(rate, f, coh)),
        breaths_per_min=rate * 60,
        pct_repaired=100 * b.mean(),
    )


def process(path, cfg):
    """One file in, one row out (plus the pieces needed for Figure 1)."""
    fs, ecg, belt = load_recording(path)
    beats = find_beats(ecg, fs, cfg["min_ibi"])
    when, ibi, bad = clean_ibis(beats, cfg["min_ibi"], cfg["max_ibi"])
    resp = breathing(belt, fs)
    total = len(ecg) / fs
    row = measures(when, ibi, bad, resp, 0, total + 1, cfg)
    row.update(band_low=resp[3][0], band_high=resp[3][1], minutes=total / 60)
    # The same measures for each half: reliability WITHIN a session. Breathing is
    # re-measured in each half, so the two halves are independent of one another.
    mid = int(len(ecg) // 2)
    for k, (a, b) in enumerate([(0, mid), (mid, len(ecg))], start=1):
        fs_slow, piece, rate, band = breathing(belt[a:b], fs)
        shifted = when - a / fs
        part = measures(shifted, ibi, bad, (fs_slow, piece, rate, band), 0, (b - a) / fs, cfg)
        row.update({f"{name}_half{k}": v for name, v in part.items()})
    return row, dict(fs=fs, ecg=ecg, beats=beats, when=when, ibi=ibi, bad=bad, resp=resp)


# ------------------------------------------------------------ 6. reliability ---
def icc_agreement(a, b):
    """ICC(A,1): two-way, absolute agreement, single measure."""
    x = np.column_stack([a, b])
    n, k = x.shape
    grand = x.mean()
    ms_rows = k * ((x.mean(1) - grand) ** 2).sum() / (n - 1)
    ms_cols = n * ((x.mean(0) - grand) ** 2).sum() / (k - 1)
    resid = x - x.mean(1, keepdims=True) - x.mean(0, keepdims=True) + grand
    ms_err = (resid ** 2).sum() / ((n - 1) * (k - 1))
    return (ms_rows - ms_err) / (ms_rows + (k - 1) * ms_err + k * (ms_cols - ms_err) / n)


def reliability(a, b, n_boot=2000, seed=1):
    """Pearson r and ICC, with percentile bootstrap 95% intervals."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    ok = np.isfinite(a) & np.isfinite(b)
    a, b = a[ok], b[ok]
    if len(a) < 4:
        return dict(n=len(a))
    rng = np.random.default_rng(seed)
    rows = [rng.integers(0, len(a), len(a)) for _ in range(n_boot)]
    rs = [np.corrcoef(a[i], b[i])[0, 1] for i in rows]
    iccs = [icc_agreement(a[i], b[i]) for i in rows]
    r_lo, r_hi = np.nanpercentile(rs, [2.5, 97.5])
    i_lo, i_hi = np.nanpercentile(iccs, [2.5, 97.5])
    return dict(n=len(a), r=np.corrcoef(a, b)[0, 1], r_low=r_lo, r_high=r_hi,
                icc=icc_agreement(a, b), icc_low=i_lo, icc_high=i_hi)


# ---------------------------------------------------------------- 7. figures ---
plt.rcParams.update({
    "figure.facecolor": "white", "axes.edgecolor": MUTED, "axes.labelcolor": MUTED,
    "axes.titlecolor": INK, "xtick.color": MUTED, "ytick.color": MUTED, "font.size": 10,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.7, "axes.axisbelow": True,
    "axes.titlelocation": "left", "axes.titlesize": 11, "figure.dpi": 150,
})


def figure_check(name, d, cfg, out, note):
    fig, ax = plt.subplots(4, 1, figsize=(9, 11), constrained_layout=True)
    fs, t0 = d["fs"], 60
    i = slice(int(t0 * fs), int((t0 + 10) * fs))
    t = np.arange(len(d["ecg"])) / fs
    ax[0].plot(t[i], d["ecg"][i], color=MUTED, lw=0.8)
    shown = d["beats"][(d["beats"] > t0) & (d["beats"] < t0 + 10)]
    ax[0].plot(shown, d["ecg"][(shown * fs).round().astype(int)], "o", color=BLUE, ms=6)
    ax[0].set(title="1. ECG with detected beats (10 s). Is every beat marked once?",
              xlabel="Seconds", ylabel="ECG")

    ok = ~d["bad"]
    ax[1].plot(d["when"] / 60, d["ibi"], color=BLUE, lw=0.8)
    ax[1].plot(d["when"][~ok] / 60, d["ibi"][~ok], "o", color=ORANGE, ms=5, label="repaired")
    ax[1].set(title=f"2. Interbeat intervals, {100 * (~ok).mean():.1f}% repaired",
              xlabel="Minutes", ylabel="IBI (ms)")
    if (~ok).any():
        ax[1].legend(frameon=False, loc="upper right")

    fs_slow, belt, rate, band = d["resp"]
    tb = np.arange(len(belt)) / fs_slow
    j = (tb > t0) & (tb < t0 + 60)
    m = (d["when"] > t0) & (d["when"] < t0 + 60)
    z = lambda v: (v - v.mean()) / v.std()
    ax[2].plot(tb[j], z(belt[j]), color=ORANGE, lw=1.8, label="Respiration belt")
    ax[2].plot(d["when"][m], z(d["ibi"][m]), color=BLUE, lw=1.8, marker="o", ms=3, label="IBI")
    ax[2].set(title="3. The loop itself: breathing and heart period (60 s, z-scored)",
              xlabel="Seconds", ylabel="z", ylim=(-3, 3.8))
    ax[2].legend(frameon=False, ncol=2, loc="upper right")

    _, x = even_series(d["when"], d["ibi"], RESAMPLE_HZ)
    _, f, p = log_band_power(x, RESAMPLE_HZ, cfg["band"])
    top = max(0.6, cfg["band"][1] * 1.25)
    ax[3].axvspan(*cfg["band"], color=BLUE, alpha=0.12, lw=0,
                  label=f"Assumed band {cfg['band'][0]:.2f}-{cfg['band'][1]:.2f} Hz")
    ax[3].axvspan(*band, color=ORANGE, alpha=0.25, lw=0,
                  label=f"Measured band {band[0]:.2f}-{band[1]:.2f} Hz")
    ax[3].plot(f, p, color=INK, lw=1.5)
    ax[3].set(title="4. IBI spectrum. Is the breathing peak inside the assumed band?",
              xlabel="Frequency (Hz)", ylabel="Power (ms²/Hz)", xlim=(0.03, top),
              ylim=(0, 1.1 * p[(f > 0.03) & (f < top)].max()))
    ax[3].legend(frameon=False, loc="upper right")
    fig.suptitle(f"Recording {name}{note}", x=0.01, ha="left", color=INK, fontsize=13)
    fig.savefig(out / f"fig1_check_{name}.png")
    plt.close(fig)


PANELS = [
    ("heart_period_ms", "Heart period (ms)"),
    ("breaths_per_min", "Breaths per minute"),
    ("ln_rmssd", "ln RMSSD"),
    ("rsa_assumed", "RSA, assumed band, ln(ms²)"),
    ("rsa_measured", "RSA, measured band, ln(ms²)"),
    ("coupling", "Breathing-heart coherence"),
]


def figure_scatter(wide, rel, out, note):
    fig, axes = plt.subplots(2, 3, figsize=(12, 8.6), constrained_layout=True)
    for ax, (key, label) in zip(axes.flat, PANELS):
        a, b = wide[key][1], wide[key][2]
        lo, hi = np.nanmin([a, b]), np.nanmax([a, b])
        pad = 0.06 * (hi - lo)
        lim = (lo - pad, hi + pad)
        ax.plot(lim, lim, color=MUTED, lw=1, ls="--", zorder=1)
        suspect = wide["pct_repaired"].max(axis=1) > MAX_PCT_FIXED
        ax.scatter(a[~suspect], b[~suspect], s=42, color=BLUE, edgecolor="white", lw=0.8, zorder=3)
        ax.scatter(a[suspect], b[suspect], s=42, facecolor="white", edgecolor=ORANGE, lw=1.6, zorder=3)
        q = rel[(rel.measure == key) & (rel.comparison == "session 1 vs 2")].iloc[0]
        ax.set(xlim=lim, ylim=lim, xlabel="Session 1", ylabel="Session 2")
        ax.set_aspect("equal")
        ax.set_title(f"{label}\nr = {q.r:.2f} [{q.r_low:.2f}, {q.r_high:.2f}]   ICC = {q.icc:.2f}")
    fig.suptitle(f"Time 1 vs time 2, one dot per person (n = {len(wide)}){note}\n"
                 f"Dashed = no change. Hollow orange = over {MAX_PCT_FIXED:.0f}% of beats repaired.",
                 x=0.01, ha="left", color=INK, fontsize=12)
    fig.savefig(out / "fig2_time1_time2.png")
    plt.close(fig)


def figure_band(df, wide, cfg, out, note):
    fig, ax = plt.subplots(1, 3, figsize=(13, 4.9), constrained_layout=True)
    kw = dict(s=34, color=BLUE, edgecolor="white", lw=0.7, zorder=3)
    lim = [df[["rsa_assumed", "rsa_measured"]].min().min() - 0.3,
           df[["rsa_assumed", "rsa_measured"]].max().max() + 0.3]
    ax[0].plot(lim, lim, color=MUTED, lw=1, ls="--")
    ax[0].scatter(df.rsa_measured, df.rsa_assumed, **kw)
    ax[0].set(xlim=lim, ylim=lim, xlabel="RSA, measured band", ylabel="RSA, assumed band",
              title="Do the two bands agree?\n(dashed = identical)")
    ax[1].axhline(0, color=MUTED, lw=1, ls="--")
    ax[1].axvline(cfg["band"][0] * 60, color=ORANGE, lw=1.5)
    ax[1].annotate(" assumed band\n starts here", (cfg["band"][0] * 60, 0.98),
                   xycoords=("data", "axes fraction"), va="top", fontsize=9, color=MUTED)
    ax[1].scatter(df.breaths_per_min, df.rsa_assumed - df.rsa_measured, **kw)
    ax[1].set(xlabel="Breaths per minute", ylabel="Assumed minus measured",
              title="Who is misjudged?\n(one dot per recording)")
    dr = wide["rsa_measured"][2] - wide["rsa_measured"][1]
    db = wide["breaths_per_min"][2] - wide["breaths_per_min"][1]
    ok = dr.notna() & db.notna()
    ax[2].axhline(0, color=MUTED, lw=0.8)
    ax[2].axvline(0, color=MUTED, lw=0.8)
    ax[2].scatter(db[ok], dr[ok], **kw)
    ax[2].set(xlabel="Change in breaths per minute", ylabel="Change in RSA, measured band",
              title="Does RSA shift when breathing does?\n"
                    f"(session 2 minus 1, r = {np.corrcoef(db[ok], dr[ok])[0, 1]:.2f})")
    if note:
        fig.suptitle(note.strip(" ,"), x=0.01, ha="left", color=INK)
    fig.savefig(out / "fig3_band_choice.png")
    plt.close(fig)


# ---------------------------------------------------------- 8. simulated data ---
SIM = {  # mean, SD, and limits for: heart period (ms), ln RSA, breathing (Hz); a slow breather
    "adult": dict(hp=(900, 90, 40), ln=(6.0, 0.9), br=(0.24, 0.05, 0.14, 0.38), slow=0.10),
    "infant": dict(hp=(430, 30, 15), ln=(3.5, 0.9), br=(0.55, 0.08, 0.35, 0.80), slow=0.20),
}


def simulate(folder, age="adult", n_people=16, minutes=15, fs=1000, seed=3):
    """Write fake recordings in the figshare format, with KNOWN true values.

    The stability built in here is arbitrary. It tests the code, not the world.
    """
    s = SIM[age]
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    truth = []
    t = np.arange(int(minutes * 60 * fs)) / fs
    for person in range(1, n_people + 1):
        hp_trait, ln_trait = rng.normal(*s["hp"][:2]), rng.normal(*s["ln"])
        noise_trait = rng.uniform(0.1, 0.5)      # heart-period changes unrelated to breathing
        br_trait = np.clip(rng.normal(*s["br"][:2]), *s["br"][2:])
        if person == 1:
            br_trait = s["slow"]                 # a slow breather, below the assumed band
        for session in (1, 2):
            hp = hp_trait + rng.normal(0, s["hp"][2])
            ln_rsa = ln_trait + rng.normal(0, 0.5)
            br = br_trait if person == 1 else np.clip(br_trait + rng.normal(0, 0.02), *s["br"][2:])
            wander = np.interp(t, np.arange(0, minutes * 60 + 10, 10),
                               rng.normal(0, 0.012, int(minutes * 6) + 1))
            phase = 2 * np.pi * np.cumsum(br + wander) / fs
            amp = np.sqrt(2 * np.exp(ln_rsa))                       # variance = amp^2 / 2
            other = np.interp(t, np.arange(0, minutes * 60 + 1), rng.normal(0, 1, minutes * 60 + 1))
            period = (hp + amp * np.sin(phase) + noise_trait * amp / np.sqrt(2) * other
                      + 0.02 * hp * np.sin(2 * np.pi * 0.03 * t))
            cycles = np.cumsum(1000 / period) / fs                  # heart phase
            beat_at = np.interp(np.arange(1, int(cycles[-1])), cycles, t)
            if person == 2 and session == 2:                        # premature beats
                for k in rng.choice(np.arange(5, len(beat_at) - 5), 60, replace=False):
                    beat_at[k] -= 0.35 * (beat_at[k] - beat_at[k - 1])
            ecg = rng.normal(0, 15, len(t)) + 80 * np.sin(2 * np.pi * 0.2 * t)
            for centre, width, height in [(-0.16, .02, 100), (-0.03, .008, -100), (0, .010, 1000),
                                          (0.03, .010, -200), (0.25, .04, 250)]:
                for b in beat_at:
                    i0 = int((b + centre - 4 * width) * fs)
                    i1 = int((b + centre + 4 * width) * fs)
                    i0, i1 = max(i0, 0), min(i1, len(t))
                    ecg[i0:i1] += height * np.exp(-0.5 * ((t[i0:i1] - b - centre) / width) ** 2)
            belt = np.sin(phase) + rng.normal(0, 0.05, len(t))
            name = f"{person:02d}_{session}"
            pd.DataFrame({"t": t, "e": ecg, "r": belt}).to_csv(
                folder / f"{name}.txt", sep="\t", header=False, index=False, float_format="%.4f")
            truth.append(dict(file=name, true_hp=hp, true_ln_rsa=ln_rsa, true_bpm=br * 60,
                              true_beats=len(beat_at)))
    pd.DataFrame(truth).to_csv(folder / "simulated_truth.csv", index=False)
    print(f"Wrote {2 * n_people} simulated recordings to {folder}/")


# ------------------------------------------------------------------- 9. main ---
def main():
    ap = argparse.ArgumentParser(description="Raw ECG + respiration to time 1 vs time 2 plots")
    ap.add_argument("folder", nargs="?", help="folder holding 01_1.txt, 01_2.txt, ...")
    ap.add_argument("--out", default="results")
    ap.add_argument("--age", choices=PRESETS, default="adult")
    ap.add_argument("--check", default=None, help="recording to draw as Figure 1, e.g. 51_2")
    ap.add_argument("--simulate", metavar="FOLDER", help="write fake data here and stop")
    args = ap.parse_args()
    if args.simulate:
        return simulate(args.simulate, args.age)
    if not args.folder:
        ap.error("give the data folder, or use --simulate FOLDER")

    folder, out, cfg = Path(args.folder), Path(args.out), PRESETS[args.age]
    out.mkdir(parents=True, exist_ok=True)
    note = ", SIMULATED DATA" if (folder / "simulated_truth.csv").exists() else ""
    files = sorted(p for p in folder.rglob("*.txt") if re.fullmatch(r"\d+_[12]", p.stem))
    if not files:
        raise SystemExit(f"No files named like 01_1.txt found in {folder}")
    check = args.check or files[0].stem

    rows = []
    for k, path in enumerate(files, start=1):
        person, session = path.stem.split("_")
        try:
            row, detail = process(path, cfg)
        except Exception as problem:                # report it and keep going
            print(f"[{k}/{len(files)}] {path.name}: SKIPPED ({problem})")
            continue
        rows.append(dict(file=path.stem, person=int(person), session=int(session), **row))
        flag = "  <- check this one" if row["pct_repaired"] > MAX_PCT_FIXED else ""
        print(f"[{k}/{len(files)}] {path.name}: HR {row['heart_rate_bpm']:.0f}, "
              f"RSA {row['rsa_assumed']:.2f}, {row['breaths_per_min']:.0f} breaths/min, "
              f"{row['pct_repaired']:.1f}% repaired{flag}")
        if path.stem == check:
            figure_check(path.stem, detail, cfg, out, note)

    df = pd.DataFrame(rows)
    df.to_csv(out / "metrics.csv", index=False)
    wide = df.pivot(index="person", columns="session")
    both = wide["heart_period_ms"].notna().all(axis=1)      # people with both sessions
    wide = wide[both]
    if len(wide) < 4:
        raise SystemExit("Fewer than 4 people have both sessions, so no reliability figures.")

    names = ["heart_period_ms", "heart_rate_bpm", "breaths_per_min", "rmssd_ms", "ln_rmssd",
             "rsa_assumed", "rsa_measured", "rsa_porges", "coupling"]
    rel = []
    for m in names:
        rel.append(dict(measure=m, comparison="session 1 vs 2",
                        **reliability(wide[m][1], wide[m][2])))
        rel.append(dict(measure=m, comparison="halves of session 1",
                        **reliability(wide[f"{m}_half1"][1], wide[f"{m}_half2"][1])))
    rel = pd.DataFrame(rel)
    rel.to_csv(out / "reliability.csv", index=False)
    figure_scatter(wide, rel, out, note)
    figure_band(df, wide, cfg, out, note)

    print("\n" + rel.round(2).to_string(index=False))
    print(f"\nFigures and tables are in {out}/")


if __name__ == "__main__":
    main()
