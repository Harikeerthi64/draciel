"""Generate a local waveform and playback preview using training examples only."""
import csv
from pathlib import Path
import numpy as np
import soundfile as sf
from download_la import ROOT


def main():
    with (ROOT/'train.csv').open() as f:
        rows = list(csv.DictReader(f))
    html = """<!doctype html><meta charset="utf-8"><title>ASVspoof LA | Training samples</title>
    <style>body{max-width:860px;margin:5% auto;background:#f4f7fa;color:#142b43;font:17px system-ui}
    section{background:white;padding:20px;margin:18px 0;border-radius:15px}audio,svg{width:100%}</style>
    <h1>ASVspoof 2019 LA</h1>Training samples from the same speaker. Labels come from the official protocol.
    Waveforms show amplitude over time and do not establish authenticity."""
    real = next(r for r in rows if r['target']=='0')
    fake = next(r for r in rows if r['target']=='1' and r['speaker_id']==real['speaker_id'])
    for row, color in [(real,'#008579'), (fake,'#8147cb')]:
        audio, sr = sf.read(ROOT/row['path'])
        bars = ''.join(f'M{i} {75-74*b.max():.2f}V{75-74*b.min():.2f}' for i,b in enumerate(np.array_split(audio,800)))
        html += f"""<section><b>{row['label'].upper()} &nbsp; {row['utterance_id']}</b>
        <p>Speaker {row['speaker_id']} &middot; {len(audio)/sr:.2f} seconds &middot; Attack ID {row['attack_id']}</p>
        <svg viewBox="0 0 800 150"><path stroke="{color}" d="{bars}"/></svg>
        <audio controls src="{row['path']}"></audio></section>"""
    (ROOT/'preview.html').write_text(html, encoding='utf8')


if __name__ == '__main__':
    main()
