"""Extract and audit the official ASVspoof 2019 logical access splits."""
import csv
import hashlib
import io
import json
import re
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from zipfile import ZipFile

import soundfile as sf
from download_la import ROOT, MD5, SIZE

EXPECTED = {'train': (2580, 22800), 'dev': (2548, 22296), 'eval': (7355, 63882)}
FIELDS = 'split speaker_id utterance_id environment attack_id label target path frames sample_rate duration_seconds'.split()


def require(ok, message):
    if not ok:
        raise ValueError(message)


def extract(z, name):
    data = z.read(name)
    path = ROOT / name
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        require(path.read_bytes() == data, f'Conflicting local file {name}')
    else:
        with path.open('xb') as out:
            out.write(data)
    return data


def inspect(task):
    z, split, fields, name = task
    data = extract(z, name)
    with sf.SoundFile(io.BytesIO(data)) as audio:
        require(audio.samplerate == 16000 and audio.channels == 1 and audio.format == 'FLAC', name)
        frames = len(audio.read(dtype='int16'))
        require(frames == audio.frames and frames > 0, name)
    return [split, *fields, int(fields[-1] == 'spoof'), name, frames, 16000, frames/16000]


def tasks(z, split, seen, speakers):
    suffix = 'trn' if split == 'train' else 'trl'
    protocol = f'LA/ASVspoof2019_LA_cm_protocols/ASVspoof2019.LA.cm.{split}.{suffix}.txt'
    lines = extract(z, protocol).decode().splitlines()
    folder = f'LA/ASVspoof2019_LA_{split}/flac/'
    files = {n for n in z.namelist() if n.startswith(folder) and n.endswith('.flac')}
    result = []
    for line in lines:
        fields = line.split()
        speaker, uid, env, attack, label = fields
        require(re.fullmatch('LA_[TDE]_[0-9]+', uid) and uid not in seen, line)
        seen.add(uid)
        require(speakers.setdefault(speaker, split) == split, speaker)
        require((label == 'bonafide' and attack == '-') or
                (label == 'spoof' and re.fullmatch('A[0-9]{2}', attack)), line)
        name = folder + uid + '.flac'
        files.remove(name)
        result.append((z, split, fields, name))
    enrollment = set()
    if split != 'train':
        for gender in ('male', 'female'):
            path = f'LA/ASVspoof2019_LA_asv_protocols/ASVspoof2019.LA.asv.{split}.{gender}.trn.txt'
            for line in extract(z, path).decode().splitlines():
                enrollment.update(folder + uid + '.flac' for uid in line.split()[1].split(','))
    require(files == enrollment, f'{len(files ^ enrollment)} unmatched recordings')
    for name in sorted(enrollment):
        inspect((z, split, ['-', '-', '-', '-', 'enrollment'], name))
    return result


def main():
    archive = next(p for p in [ROOT/'LA.verified.zip', ROOT/'LA.zip']
                   if p.exists() and p.stat().st_size == SIZE)
    with archive.open('rb') as stream:
        require(hashlib.file_digest(stream, 'md5').hexdigest() == MD5, 'Bad archive checksum')
    summary = {'md5': MD5, 'splits': {}}
    seen, speakers = set(), {}
    with ZipFile(archive) as z, ThreadPoolExecutor(6) as pool:
        require(len(set(z.namelist())) == len(z.namelist()), 'Duplicate ZIP entries')
        extract(z, 'LA/README.LA.txt')
        groups = {s: tasks(z, s, seen, speakers) for s in EXPECTED}
        for split, jobs in groups.items():
            print(split, len(jobs), flush=True)
            labels, attacks = Counter(), Counter()
            frames = 0
            with (ROOT/f'{split}.tmp').open('w', newline='') as f:
                writer = csv.writer(f)
                writer.writerow(FIELDS)
                for start in range(0, len(jobs), 512):
                    for row in pool.map(inspect, jobs[start:start+512]):
                        writer.writerow(row)
                        labels[row[5]] += 1
                        attacks[row[4]] += 1
                        frames += row[8]
            require((labels['bonafide'], labels['spoof']) == EXPECTED[split], labels)
            summary['splits'][split] = dict(labels=labels, attacks=attacks,
                speakers=list(speakers.values()).count(split), hours=round(frames/57600000, 3))
    with (ROOT/'metadata.tmp').open('w', newline='') as out:
        for i, split in enumerate(EXPECTED):
            path = ROOT/f'{split}.tmp'
            rows = path.read_text().splitlines(keepends=True)
            out.writelines(rows[int(i>0):])
            path.replace(ROOT/f'{split}.csv')
    (ROOT/'metadata.tmp').replace(ROOT/'metadata.csv')
    (ROOT/'summary.json').write_text(json.dumps(summary, indent=2))
    print(summary)


if __name__ == '__main__':
    main()
