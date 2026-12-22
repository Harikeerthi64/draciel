import subprocess

import imageio_ffmpeg
import librosa
import numpy as np
import soundfile as sf
from xgboost import XGBClassifier


def test_audio_pipeline(tmp_path):
    tone = 0.25 * np.sin(2 * np.pi * 440 * np.arange(44100) / 44100)
    source = tmp_path / "test tone.wav"
    target = tmp_path / "mono.flac"
    sf.write(source, np.column_stack([tone, tone]), 44100)
    subprocess.run([
        imageio_ffmpeg.get_ffmpeg_exe(), "-v", "error", "-i", str(source),
        "-ac", "1", "-ar", "16000", str(target)
    ], check=True)
    audio, rate = sf.read(target, dtype="float32")
    assert rate == 16000 and audio.shape == (16000,)
    features = librosa.feature.mfcc(y=audio, sr=rate, n_mfcc=13)
    assert features.shape[0] == 13 and np.isfinite(features).all()


def test_cpu_classifier():
    # Toy data only checks library integration.
    x = np.arange(20).reshape(-1, 1)
    model = XGBClassifier(n_estimators=2, n_jobs=1, device="cpu")
    model.fit(x, x[:, 0] >= 10)
    assert model.predict_proba(x).shape == (20, 2)
