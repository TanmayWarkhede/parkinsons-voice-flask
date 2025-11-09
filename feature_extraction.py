# feature_extraction.py
import math
import numpy as np
import parselmouth
from parselmouth.praat import call
import nolds
import warnings

def load_sound(path):
    return parselmouth.Sound(path)

def safe_call_float(*args):
    try:
        return float(call(*args))
    except Exception:
        return float('nan')

def get_pitch_stats(snd, fmin=75, fmax=600):
    try:
        pitch = call(snd, "To Pitch", 0.0, fmin, fmax)
        mean_f0 = safe_call_float(pitch, "Get mean", 0, 0, "Hertz")
        max_f0 = safe_call_float(pitch, "Get maximum", 0, 0, "Hertz")
        min_f0 = safe_call_float(pitch, "Get minimum", 0, 0, "Hertz")
        return mean_f0, max_f0, min_f0
    except Exception:
        return float('nan'), float('nan'), float('nan')

def select_voiced_region(snd, energy_threshold_ratio=0.25, min_region_sec=0.6):
    try:
        sr = snd.sampling_frequency
        samples = snd.values.T.flatten()
        if samples.size < 100:
            return snd
        frame_len = int(0.025 * sr)
        hop = int(0.01 * sr)
        pad = (frame_len - (len(samples) % hop)) % hop
        if pad:
            samples = np.concatenate([samples, np.zeros(pad)])
        frames = []
        for i in range(0, len(samples) - frame_len + 1, hop):
            frame = samples[i:i+frame_len]
            frames.append(np.sqrt(np.mean(frame**2) + 1e-12))
        frames = np.array(frames)
        peak = frames.max() if frames.size>0 else 0.0
        if peak <= 0:
            return snd
        threshold = peak * energy_threshold_ratio
        voiced = frames > threshold
        if voiced.size == 0 or not voiced.any():
            return snd
        max_len = 0
        max_start = 0
        cur_start = None
        cur_len = 0
        for i, v in enumerate(voiced):
            if v:
                if cur_start is None:
                    cur_start = i
                    cur_len = 1
                else:
                    cur_len += 1
            else:
                if cur_start is not None:
                    if cur_len > max_len:
                        max_len = cur_len
                        max_start = cur_start
                    cur_start = None
                    cur_len = 0
        if cur_start is not None and cur_len > max_len:
            max_len = cur_len
            max_start = cur_start
        start_sec = max_start * hop / sr
        end_sec = (max_start * hop + max_len * hop + frame_len - hop) / sr
        if (end_sec - start_sec) < min_region_sec:
            total_dur = snd.get_total_duration()
            if total_dur <= min_region_sec:
                return snd
            center = total_dur / 2.0
            start_sec = max(0.0, center - min_region_sec/2.0)
            end_sec = min(total_dur, center + min_region_sec/2.0)
        try:
            return snd.extract_part(from_time=start_sec, to_time=end_sec, preserve_times=False)
        except Exception:
            return snd
    except Exception:
        return snd

def compute_mdvp_features_for_vowel(wav_path):
    feature_names = ['MDVP:Fo(Hz)', 'MDVP:Fhi(Hz)', 'MDVP:Flo(Hz)',
                     'MDVP:Jitter(%)', 'MDVP:Jitter(Abs)', 'MDVP:RAP',
                     'MDVP:PPQ', 'Jitter:DDP', 'MDVP:Shimmer', 'MDVP:Shimmer(dB)',
                     'Shimmer:APQ3', 'Shimmer:APQ5', 'MDVP:APQ', 'Shimmer:DDA',
                     'NHR', 'HNR', 'RPDE', 'DFA', 'spread1', 'spread2', 'D2', 'PPE']

    features = {k: 0.0 for k in feature_names}

    snd = load_sound(wav_path)
    snd_v = select_voiced_region(snd, energy_threshold_ratio=0.25, min_region_sec=0.6)

    fmean, fhi, flo = get_pitch_stats(snd_v)
    features['MDVP:Fo(Hz)'] = 0.0 if math.isnan(fmean) else fmean
    features['MDVP:Fhi(Hz)'] = 0.0 if math.isnan(fhi) else fhi
    features['MDVP:Flo(Hz)'] = 0.0 if math.isnan(flo) else flo

    try:
        features['MDVP:Jitter(%)'] = safe_call_float(snd_v, "Get jitter (local)", 0.0001, 0.02, 1.3)
    except:
        features['MDVP:Jitter(%)'] = 0.0
    try:
        features['MDVP:Jitter(Abs)'] = safe_call_float(snd_v, "Get jitter (local, absolute)", 0.0001, 0.02, 1.3)
    except:
        features['MDVP:Jitter(Abs)'] = 0.0
    try:
        features['MDVP:RAP'] = safe_call_float(snd_v, "Get jitter (rap)", 0.0001, 0.02, 1.3)
    except:
        features['MDVP:RAP'] = 0.0
    try:
        features['MDVP:PPQ'] = safe_call_float(snd_v, "Get jitter (ppq5)", 0.0001, 0.02, 1.3)
    except:
        features['MDVP:PPQ'] = 0.0
    try:
        features['Jitter:DDP'] = safe_call_float(snd_v, "Get jitter (ddp)", 0.0001, 0.02, 1.3)
    except:
        features['Jitter:DDP'] = 0.0

    try:
        features['MDVP:Shimmer'] = safe_call_float(snd_v, "Get shimmer (local)", 0.0001, 0.02, 1.3)
    except:
        features['MDVP:Shimmer'] = 0.0
    try:
        features['MDVP:Shimmer(dB)'] = safe_call_float(snd_v, "Get shimmer (dB)", 0.0001, 0.02, 1.3)
    except:
        features['MDVP:Shimmer(dB)'] = 0.0
    try:
        features['Shimmer:APQ3'] = safe_call_float(snd_v, "Get shimmer (apq3)", 0.0001, 0.02, 1.3)
    except:
        features['Shimmer:APQ3'] = 0.0
    try:
        features['Shimmer:APQ5'] = safe_call_float(snd_v, "Get shimmer (apq5)", 0.0001, 0.02, 1.3)
    except:
        features['Shimmer:APQ5'] = 0.0
    try:
        features['MDVP:APQ'] = safe_call_float(snd_v, "Get shimmer (apq)", 0.0001, 0.02, 1.3)
    except:
        features['MDVP:APQ'] = 0.0
    try:
        features['Shimmer:DDA'] = safe_call_float(snd_v, "Get shimmer (dda)", 0.0001, 0.02, 1.3)
    except:
        features['Shimmer:DDA'] = 0.0

    try:
        harm = call(snd_v, "To Harmonicity (cc)", 0.01, 75, 0.1, 1.0)
        hnr_mean = safe_call_float(harm, "Get mean", 0, 0)
        features['HNR'] = 0.0 if math.isnan(hnr_mean) else hnr_mean
    except:
        features['HNR'] = 0.0
    try:
        if features['HNR'] and not math.isnan(features['HNR']):
            features['NHR'] = 10 ** (-features['HNR'] / 10.0)
        else:
            features['NHR'] = 0.0
    except:
        features['NHR'] = 0.0

    try:
        samples = snd_v.values.T.flatten()
    except:
        samples = np.array([])

    try:
        features['DFA'] = float(nolds.dfa(samples)) if samples.size > 100 else 0.0
    except:
        features['DFA'] = 0.0

    try:
        features['D2'] = float(nolds.corr_dim(samples, emb_dim=10)) if samples.size > 1000 else 0.0
    except:
        features['D2'] = 0.0

    try:
        if samples.size > 1000:
            m = 3
            X = np.array([samples[i: i + (len(samples) - m + 1)] for i in range(m)]).T
            dists = np.sqrt(((X[1:] - X[:-1]) ** 2).sum(axis=1))
            hist, _ = np.histogram(dists, bins=50, density=True)
            hist = hist[hist > 0]
            rpde_val = -np.sum(hist * np.log(hist)) if hist.size > 0 else 0.0
            features['RPDE'] = float(rpde_val)
        else:
            features['RPDE'] = 0.0
    except:
        features['RPDE'] = 0.0

    try:
        if samples.size > 256:
            fft = np.abs(np.fft.rfft(samples))
            freqs = np.fft.rfftfreq(len(samples), d=1.0 / snd_v.sampling_frequency)
            centroid = np.sum(freqs * fft) / (np.sum(fft) + 1e-8)
            m2 = np.sum(((freqs - centroid) ** 2) * fft) / (np.sum(fft) + 1e-8)
            m3 = np.sum(((freqs - centroid) ** 3) * fft) / (np.sum(fft) + 1e-8)
            features['spread1'] = float(m2)
            features['spread2'] = float(m3)
        else:
            features['spread1'] = 0.0
            features['spread2'] = 0.0
    except:
        features['spread1'] = 0.0
        features['spread2'] = 0.0

    try:
        pitch = call(snd_v, "To Pitch", 0.0, 75, 600)
        try:
            freq = pitch.selected_array['frequency']
            freq = np.array([np.nan if f == 0 else f for f in freq])
            periods = 1.0 / freq[~np.isnan(freq)]
            if periods.size > 5:
                hist, _ = np.histogram(periods, bins=20, density=True)
                hist = hist[hist > 0]
                features['PPE'] = float(-np.sum(hist * np.log(hist))) if hist.size > 0 else 0.0
            else:
                features['PPE'] = 0.0
        except:
            features['PPE'] = 0.0
    except:
        features['PPE'] = 0.0

    vector = np.array([0.0 if (features[n] is None or (isinstance(features[n], float) and (math.isnan(features[n])))) else features[n] for n in feature_names], dtype=np.float64)
    return vector, feature_names

def extract_from_file(path):
    return compute_mdvp_features_for_vowel(path)
