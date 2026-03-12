"""
EchoGuard — Personalized Cough Detection Trainer

Records the patient's cough samples at different decibels, extracts
audio features (MFCC, spectral), trains a RandomForest classifier,
and provides live cough probability on incoming audio windows.

Training workflow:
    1. record_sample("cough")      — patient coughs into mic (3s)
    2. record_sample("not_cough")  — capture background noise (3s)
    3. Repeat 10+ times each
    4. train_model()               — trains + saves to models/cough_model.pkl
    5. predict(audio_window)       — returns 0.0–1.0 probability

Feature vector (per sample):
    - MFCC (13 coefficients, mean + std = 26 features)
    - Spectral centroid (mean)
    - Spectral rolloff (mean)
    - Zero-crossing rate (mean)
    - RMS energy (decibel level)
    Total: 30 features
"""

import os
import time
import json
import numpy as np
import threading
from datetime import datetime
from utils.logger import get_logger
from utils.config import Config

log = get_logger("COUGH")

# ── Feature extraction constants ─────────────────────────────────
N_MFCC = 13
HOP_LENGTH = 512
N_FFT = 2048


def _compute_mfcc(audio: np.ndarray, sr: int, n_mfcc: int = N_MFCC) -> np.ndarray:
    """Compute MFCC features without librosa (pure numpy + scipy)."""
    try:
        import librosa
        mfcc = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=n_mfcc,
                                     hop_length=HOP_LENGTH, n_fft=N_FFT)
        return mfcc
    except ImportError:
        # Fallback: manual MFCC via scipy
        from scipy.fft import dct
        from scipy.signal import spectrogram as sp_spectrogram

        # Power spectrogram
        freqs, times, Sxx = sp_spectrogram(audio, fs=sr, nperseg=N_FFT,
                                            noverlap=N_FFT - HOP_LENGTH)

        # Mel filter bank (simplified)
        n_mels = 40
        mel_low = 0
        mel_high = 2595 * np.log10(1 + (sr / 2) / 700)
        mel_points = np.linspace(mel_low, mel_high, n_mels + 2)
        hz_points = 700 * (10 ** (mel_points / 2595) - 1)

        bin_points = np.floor((N_FFT + 1) * hz_points / sr).astype(int)
        mel_filter = np.zeros((n_mels, len(freqs)))

        for i in range(n_mels):
            for j in range(bin_points[i], min(bin_points[i + 1], len(freqs))):
                mel_filter[i, j] = (j - bin_points[i]) / max(1, (bin_points[i + 1] - bin_points[i]))
            for j in range(bin_points[i + 1], min(bin_points[i + 2], len(freqs))):
                mel_filter[i, j] = (bin_points[i + 2] - j) / max(1, (bin_points[i + 2] - bin_points[i + 1]))

        mel_spec = np.dot(mel_filter, Sxx)
        mel_spec = np.log(mel_spec + 1e-10)

        # DCT to get MFCC
        mfcc = dct(mel_spec, type=2, axis=0, norm='ortho')[:n_mfcc]
        return mfcc


def _extract_features(audio: np.ndarray, sr: int) -> np.ndarray:
    """
    Extract a 30-dimensional feature vector from an audio sample.

    Features:
        [0:13]  — MFCC means (13)
        [13:26] — MFCC stds  (13)
        [26]    — Spectral centroid mean
        [27]    — Spectral rolloff mean
        [28]    — Zero-crossing rate mean
        [29]    — RMS energy (dB level)
    """
    # MFCC
    mfcc = _compute_mfcc(audio, sr, N_MFCC)
    mfcc_mean = np.mean(mfcc, axis=1)
    mfcc_std = np.std(mfcc, axis=1)

    # Spectral centroid
    magnitudes = np.abs(np.fft.rfft(audio, n=N_FFT))
    freqs = np.fft.rfftfreq(N_FFT, d=1.0 / sr)
    spectral_centroid = np.sum(magnitudes * freqs) / (np.sum(magnitudes) + 1e-10)

    # Spectral rolloff (85th percentile)
    cumsum = np.cumsum(magnitudes)
    rolloff_threshold = 0.85 * cumsum[-1]
    rolloff_idx = np.searchsorted(cumsum, rolloff_threshold)
    spectral_rolloff = freqs[min(rolloff_idx, len(freqs) - 1)]

    # Zero-crossing rate
    zcr = np.mean(np.abs(np.diff(np.sign(audio)))) / 2

    # RMS energy → decibels
    rms = np.sqrt(np.mean(audio ** 2))
    db_level = 20 * np.log10(rms + 1e-10)

    features = np.concatenate([
        mfcc_mean, mfcc_std,
        [spectral_centroid, spectral_rolloff, zcr, db_level]
    ])

    return features


def compute_decibel(audio: np.ndarray) -> float:
    """Compute approximate decibel level from audio array."""
    audio = np.nan_to_num(audio, nan=0.0, posinf=1.0, neginf=-1.0)
    rms = np.sqrt(np.mean(audio.astype(np.float64) ** 2))
    db = 20 * np.log10(rms + 1e-10)
    # Normalize to approximate dB SPL (rough mapping)
    db_spl = max(0, db + 96)  # -96 dBFS ≈ 0 dB SPL
    return round(db_spl, 1)


class CoughTrainer:
    """
    Personalized cough detection model.

    Records audio samples, extracts features, trains a classifier,
    and provides live prediction on audio windows.

    Usage:
        trainer = CoughTrainer()
        trainer.record_sample("cough", audio_data)      # ×10+
        trainer.record_sample("not_cough", audio_data)   # ×10+
        result = trainer.train_model()
        prob = trainer.predict(audio_window)
    """

    def __init__(self):
        self._sample_rate = Config.AUDIO_SAMPLE_RATE
        self._model = None
        self._scaler = None
        self._is_trained = False
        self._accuracy = 0.0
        self._lock = threading.Lock()

        # Sample storage
        self._samples_dir = Config.COUGH_TRAINING_SAMPLES_DIR
        self._model_path = Config.COUGH_MODEL_PATH
        self._recording = False

        # Ensure directories
        os.makedirs(self._samples_dir, exist_ok=True)
        os.makedirs(os.path.dirname(self._model_path) or "models", exist_ok=True)

        # Try loading existing model
        self._load_model()

        log.info("CoughTrainer initialized")

    # ── Sample Recording ─────────────────────────────────────────

    def record_sample(self, label: str, audio_data: np.ndarray) -> dict:
        """
        Store a labeled audio sample for training.

        Args:
            label: "cough" or "not_cough"
            audio_data: 1D float32 array (3s of audio at 16kHz)

        Returns:
            {"status": "saved", "label": label, "sample_id": str, "db_level": float}
        """
        sample_id = f"{label}_{int(time.time() * 1000)}"
        sample_dir = os.path.join(self._samples_dir, label)
        os.makedirs(sample_dir, exist_ok=True)

        # Save raw audio
        audio_path = os.path.join(sample_dir, f"{sample_id}.npy")
        np.save(audio_path, audio_data)

        # Extract and save features
        features = _extract_features(audio_data, self._sample_rate)
        feat_path = os.path.join(sample_dir, f"{sample_id}_features.npy")
        np.save(feat_path, features)

        db_level = compute_decibel(audio_data)

        # Save metadata
        meta = {
            "sample_id": sample_id,
            "label": label,
            "db_level": db_level,
            "timestamp": datetime.now().isoformat(),
            "duration_sec": len(audio_data) / self._sample_rate,
            "sample_rate": self._sample_rate,
        }
        meta_path = os.path.join(sample_dir, f"{sample_id}_meta.json")
        with open(meta_path, "w") as f:
            json.dump(meta, f, indent=2)

        log.info(f"Sample saved: {sample_id} (label={label}, dB={db_level})")

        return {"status": "saved", "label": label, "sample_id": sample_id, "db_level": db_level}

    def capture_from_mic(self, label: str, duration: float = 3.0) -> dict:
        """
        Record a sample directly from the microphone.

        Args:
            label: "cough" or "not_cough"
            duration: recording duration in seconds

        Returns:
            Result dict from record_sample()
        """
        try:
            import sounddevice as sd
            self._recording = True
            log.info(f"Recording {label} sample ({duration}s)...")

            n_frames = int(self._sample_rate * duration)
            stream = sd.InputStream(
                samplerate=self._sample_rate,
                channels=1,
                dtype="float32",
            )
            stream.start()
            audio, _ = stream.read(n_frames)
            stream.stop()
            stream.close()
            self._recording = False

            audio = audio.flatten()
            # Normalize
            peak = np.max(np.abs(audio))
            if peak > 0:
                audio = audio / peak

            return self.record_sample(label, audio)

        except Exception as e:
            self._recording = False
            log.error(f"Mic recording failed: {e}")
            return {"status": "error", "message": str(e)}

    # ── Training ─────────────────────────────────────────────────

    def train_model(self) -> dict:
        """
        Train the cough classifier on all collected samples.

        Returns:
            {"status": "trained", "accuracy": float, "samples": {"cough": int, "not_cough": int}}
        """
        from sklearn.ensemble import RandomForestClassifier
        from sklearn.preprocessing import StandardScaler
        from sklearn.model_selection import cross_val_score
        import joblib

        X, y = [], []
        sample_counts = {"cough": 0, "not_cough": 0}

        for label in ["cough", "not_cough"]:
            label_dir = os.path.join(self._samples_dir, label)
            if not os.path.exists(label_dir):
                continue

            for fname in os.listdir(label_dir):
                if fname.endswith("_features.npy"):
                    feat = np.load(os.path.join(label_dir, fname))
                    X.append(feat)
                    y.append(1 if label == "cough" else 0)
                    sample_counts[label] += 1

        total = sum(sample_counts.values())
        if total < Config.COUGH_MIN_SAMPLES:
            return {
                "status": "insufficient_data",
                "message": f"Need at least {Config.COUGH_MIN_SAMPLES} samples, have {total}",
                "samples": sample_counts,
            }

        if sample_counts["cough"] == 0 or sample_counts["not_cough"] == 0:
            return {
                "status": "missing_class",
                "message": "Need both cough and not_cough samples",
                "samples": sample_counts,
            }

        X = np.array(X)
        y = np.array(y)

        # Scale features
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)

        # Train RandomForest
        clf = RandomForestClassifier(
            n_estimators=100,
            max_depth=10,
            random_state=42,
            class_weight="balanced",
        )

        # Cross-validation accuracy
        if total >= 6:
            cv_folds = min(5, min(sample_counts.values()))
            cv_folds = max(2, cv_folds)
            scores = cross_val_score(clf, X_scaled, y, cv=cv_folds, scoring="accuracy")
            accuracy = round(float(np.mean(scores)), 3)
        else:
            accuracy = 0.0

        # Final training on all data
        clf.fit(X_scaled, y)

        # Save model
        with self._lock:
            self._model = clf
            self._scaler = scaler
            self._is_trained = True
            self._accuracy = accuracy

        joblib.dump({"model": clf, "scaler": scaler, "accuracy": accuracy}, self._model_path)

        log.info(f"Cough model trained — accuracy: {accuracy:.1%}, samples: {sample_counts}")

        return {
            "status": "trained",
            "accuracy": accuracy,
            "samples": sample_counts,
        }

    # ── Prediction (live inference) ──────────────────────────────

    def predict(self, audio_window: np.ndarray) -> dict | None:
        """
        Predict cough probability on an audio window.

        Args:
            audio_window: 1D float32 array (audio from mic)

        Returns:
            {"is_cough": bool, "probability": float, "db_level": float} or None
        """
        if not self._is_trained or self._model is None:
            return None

        try:
            features = _extract_features(audio_window, self._sample_rate)
            features_scaled = self._scaler.transform(features.reshape(1, -1))

            with self._lock:
                prob = self._model.predict_proba(features_scaled)[0]

            cough_prob = float(prob[1]) if len(prob) > 1 else float(prob[0])
            db_level = compute_decibel(audio_window)

            return {
                "is_cough": cough_prob >= Config.COUGH_CONFIDENCE_THRESHOLD,
                "probability": round(cough_prob, 3),
                "db_level": db_level,
            }

        except Exception as e:
            log.error(f"Prediction error: {e}")
            return None

    # ── Model Persistence ────────────────────────────────────────

    def _load_model(self):
        """Load a previously trained model from disk."""
        if not os.path.exists(self._model_path):
            return

        try:
            import joblib
            data = joblib.load(self._model_path)
            self._model = data["model"]
            self._scaler = data["scaler"]
            self._accuracy = data.get("accuracy", 0)
            self._is_trained = True
            log.info(f"Loaded cough model (accuracy: {self._accuracy:.1%})")
        except Exception as e:
            log.warning(f"Could not load cough model: {e}")

    # ── Status ───────────────────────────────────────────────────

    @property
    def is_trained(self) -> bool:
        return self._is_trained

    @property
    def is_recording(self) -> bool:
        return self._recording

    @property
    def accuracy(self) -> float:
        return self._accuracy

    def get_sample_counts(self) -> dict:
        """Count samples in each label directory."""
        counts = {"cough": 0, "not_cough": 0}
        for label in counts:
            label_dir = os.path.join(self._samples_dir, label)
            if os.path.exists(label_dir):
                counts[label] = len([
                    f for f in os.listdir(label_dir)
                    if f.endswith("_features.npy")
                ])
        return counts

    def get_status(self) -> dict:
        """Full status report."""
        return {
            "is_trained": self._is_trained,
            "accuracy": self._accuracy,
            "recording": self._recording,
            "samples": self.get_sample_counts(),
            "model_path": self._model_path,
        }
