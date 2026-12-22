import hashlib
import io
import json
import subprocess
from pathlib import Path

import imageio_ffmpeg
import numpy as np
import pytest
import soundfile as sf

from backend.preprocessing import InvalidAudio, prepare_audio, read_audio


def wav(data, sr=16000):
    buf = io.BytesIO()
    sf.write(buf, data, sr, format='WAV', subtype='FLOAT')
    return buf.getvalue()


@pytest.mark.parametrize('rate', [22050, 24000, 32000, 44100, 48000, 88200, 96000])
def test_upper_band_preservation_and_alias_rejection(rate):
    from backend.preprocessing.pipeline import downsample
    t = np.arange(rate + 37) / rate
    signal = .2 * np.sin(2*np.pi*7900*t) + .2 * np.sin(2*np.pi*9400*t)
    y = downsample(signal.astype('float32'), rate)
    assert y.dtype == np.float32
    assert len(y) == round(len(t)*16000/rate)
    expected = .2 * np.sin(2*np.pi*7900*np.arange(len(y))/16000)
    assert np.sqrt(np.mean((y[800:-800] - expected[800:-800])**2)) < .001


@pytest.mark.parametrize('suffix', ['wav', 'mp3', 'flac', 'ogg', 'm4a'])
def test_formats(tmp_path, suffix):
    x = .1 * np.sin(np.arange(44100) * 440 * 2 * np.pi / 44100)
    src = tmp_path / 'source.wav'
    src.write_bytes(wav(np.column_stack([x, x]), 44100))
    path = tmp_path / ('audio file.' + suffix)
    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), '-v', 'error', '-i', str(src), str(path)], check=True)
    data = path.read_bytes()
    a = prepare_audio(path)
    assert path.read_bytes() == data
    assert a.report['original']['sha256'] == hashlib.sha256(data).hexdigest()
    assert a.report['original']['channels'] == 2
    assert a.report['original']['sample_rate'] == 44100
    assert a.samples.dtype == np.float32 and a.samples.ndim == 1
    assert abs(len(a.samples) - 16000) < 1024
    assert np.max(np.abs(a.samples)) == pytest.approx(.1, abs=.03)
    json.dumps(a.report, allow_nan=False)


@pytest.mark.parametrize('args', [['-b:a', '128k', '-write_xing', '0'], ['-q:a', '4', '-write_xing', '0']])
def test_mp3_without_xing_header(tmp_path, args):
    x = .2 * np.sin(np.arange(44100 * 3) * 440 * 2 * np.pi / 44100)
    src = tmp_path / 'source.wav'
    src.write_bytes(wav(x, 44100))
    mp3 = tmp_path / 'noxing.mp3'
    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), '-v', 'error', '-i', str(src), *args, str(mp3)], check=True)
    samples, meta = read_audio(mp3)
    assert meta['format'] == 'mp3'
    assert meta['sample_rate'] == 44100
    assert abs(len(samples) - 44100 * 3) < 2048


@pytest.mark.parametrize('data,name', [
    (b'', 'test.wav'), (b'corrupt', 'test.flac'), (b'bad', 'test.m4a'),
    (wav(np.zeros(100)), 'test.mp3'), (wav(np.zeros(100)), 'test.exe'),
    (wav(np.full(100, np.nan)), 'test.wav'), (wav(np.zeros((200, 3))), 'test.wav'),
    (wav(np.zeros(100), 4000), 'test.wav')])
def test_reject_invalid(data, name):
    with pytest.raises(InvalidAudio):
        read_audio(data, name)


def test_truncated_and_limits(monkeypatch):
    data = wav(np.ones(32000))
    with pytest.raises(InvalidAudio, match='Truncated'):
        read_audio(data[:-100], 'test.wav')
    monkeypatch.setattr('backend.preprocessing.audio_input.MAX_SECONDS', 1)
    with pytest.raises(InvalidAudio, match='five minutes'):
        read_audio(data, 'test.wav')
    monkeypatch.setattr('backend.preprocessing.audio_input.MAX_BYTES', 10)
    with pytest.raises(InvalidAudio, match='50 MiB'):
        read_audio(data, 'test.wav')


def test_multiblock_speech_and_state_reset():
    data = wav(np.zeros(17 * 16000))
    a = prepare_audio(data, 'quiet.wav')
    assert a.report['speech_regions'] == []
    assert len(a.report['segments']) == 8
    assert a.report['segments'][-1]['padding'] == 16000


@pytest.mark.parametrize('length,count', [(8000, 1), (64000, 1), (64001, 2), (96000, 2), (96001, 3)])
def test_silence_and_windows(length, count):
    result = prepare_audio(wav(np.zeros(length)), 'silent.wav', normalize=True)
    assert result.report['quality']['status'] == 'review'
    assert result.report['quality']['speech_seconds'] == 0
    assert len(result.report['segments']) == count
    assert all(len(x) == 64000 and not x.any() for x in result.segments())
    assert result.report['segments'][-1]['end'] == length


def test_normalization_and_clipping():
    signal = wav(np.full(16000, .1))
    np.testing.assert_allclose(prepare_audio(signal, 'x.wav', normalize=True).samples, .4)
    result = prepare_audio(wav(np.ones(16000)), 'x.wav')
    assert 'possible_clipping' in result.report['quality']['flags']


def test_training_clip():
    path = Path('datasets/ASVspoof2019_LA/LA/ASVspoof2019_LA_train/flac/LA_T_1138215.flac')
    if not path.exists():
        pytest.skip('ASVspoof dataset unavailable')
    result = prepare_audio(path)
    assert result.report['quality']['speech_seconds'] > 1
    np.testing.assert_array_equal(result.samples, sf.read(path, dtype='float32')[0])
    seg = next(result.segments())
    np.testing.assert_array_equal(seg[:len(result.samples)], result.samples)
    assert not seg[len(result.samples):].any()
