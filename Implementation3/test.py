from itertools import product
from pathlib import Path
import sys

import numpy as np
from scipy import signal
from scipy.io import wavfile


PAIRS = (1, 2, 3)
N_VALUES = (3, 6, 9, 15, 25, 50)
MU_VALUES = (0.00075, 0.003, 0.0075, 0.01, 0.02, 0.2, 0.3, 0.5, 0.75)
RUN_TONE_EXPERIMENT = True

SCRIPT_DIR = Path(__file__).resolve().parent
INPUT_DIR = SCRIPT_DIR / "Inputs"
OUTPUT_DIR = SCRIPT_DIR / "sweep_outputs"


def read_wav(filename):
    fs, samples = wavfile.read(filename)

    # Convert PCM samples to a common floating-point scale.
    if samples.dtype == np.uint8:
        samples = (samples.astype(float) - 128) / 128
    elif np.issubdtype(samples.dtype, np.signedinteger):
        scale = -float(np.iinfo(samples.dtype).min)
        samples = samples.astype(float) / scale

    return fs, samples


def save_wav(filename, fs, samples):
    samples = 0.99 * samples / np.max(np.abs(samples))
    wavfile.write(filename, fs, np.round(32767 * samples).astype(np.int16))


def cancel_noise(reference, primary, taps, mu):
    """Estimate and subtract noise with a single LMS pass."""
    weights = np.zeros(taps)
    output = np.zeros(len(primary))
    reference = np.pad(reference, (taps - 1, 0))

    for n in range(len(primary)):
        # Get d[n], d[n-1], ..., d[n-taps+1].
        delayed_samples = reference[n:n + taps][::-1]
        noise_estimate = np.dot(weights, delayed_samples)
        error = primary[n] - noise_estimate
        output[n] = error

        # Update the FIR weights for the next sample.
        weights += 2 * mu * error * delayed_samples

    return output


def tone_experiment(folder):
    folder.mkdir(parents=True, exist_ok=True)
    fs = 44_100
    time = np.arange(fs) / fs
    tones = np.sin(2 * np.pi * 440 * time) + np.sin(2 * np.pi * 660 * time)
    noise = np.random.default_rng(42).choice([-1.0, 1.0], size=fs)
    noisy_tones = tones + noise
    save_wav(folder / "tones_noisy.wav", fs, noisy_tones)

    bands = [
        ("wide", (220, 4000), (200, 4020)),
        ("narrow", (420, 680), (400, 700)),
    ]
    for name, passband, stopband in bands:
        sos = signal.iirdesign(
            passband, stopband, gpass=0.5, gstop=24,
            ftype="ellip", output="sos", fs=fs,
        )
        filtered = signal.sosfilt(sos, noisy_tones)
        save_wav(folder / f"tones_{name}.wav", fs, filtered)


def run_sweep():
    recordings = {}
    for pair in PAIRS:
        _, reference = read_wav(INPUT_DIR / f"noise_{pair}.wav")
        fs, primary = read_wav(INPUT_DIR / f"signal_and_noise_{pair}.wav")
        recordings[pair] = (fs, reference, primary)

    for taps, mu in product(N_VALUES, MU_VALUES):
        folder = OUTPUT_DIR / f"N = {taps},u = {mu:g}"
        folder.mkdir(parents=True, exist_ok=True)
        print(f"Running {folder.name}", flush=True)

        for pair, (fs, reference, primary) in recordings.items():
            denoised = cancel_noise(reference, primary, taps, mu)
            save_wav(folder / f"denoised_{pair}.wav", fs, denoised)


if __name__ == "__main__":
    if RUN_TONE_EXPERIMENT:
        tone_experiment(OUTPUT_DIR / "tones")
    #run_sweep()
    #run with: python test.py Inputs/noise.wave Inputs/sigandnoise.wav
    _, reference = read_wav(sys.argv[1])
    fs, primary = read_wav(sys.argv[2])
    #recommended for noise 1,2,3 respectively (3,.2), (6, .0075), (9, .02)
    denoised = cancel_noise(reference, primary, taps=sys.argv[3], mu=sys.argv[4])
    save_wav("denoised.wav", fs, denoised)
    
