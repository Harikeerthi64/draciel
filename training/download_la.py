"""Resume the official Edinburgh DataShare archive in verified byte ranges."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import hashlib
import subprocess
import time

ROOT = Path(__file__).resolve().parents[1] / 'datasets/ASVspoof2019_LA'
URL = 'https://datashare.ed.ac.uk/server/api/core/bitstreams/a9f87c35-f055-4015-80e2-2fdff0d46269/content'
SIZE = 7640952520
MD5 = '30c98f11d8b2bc21f2c257bfd78bb5c5'
STEP = 32 * 1024**2


def fetch(start):
    end = min(start + STEP, SIZE) - 1
    part = ROOT / 'parts' / str(start)
    if part.exists() and part.stat().st_size == end-start+1:
        return part
    tmp = part.with_suffix('.tmp')
    for attempt in range(5):
        offset = start + (tmp.stat().st_size if tmp.exists() else 0)
        if offset == end+1:
            tmp.replace(part)
            return part
        tail = part.with_suffix('.tail')
        result = subprocess.run(['curl.exe', '-fsSL', '--max-time', '1200',
                                 '-r', f'{offset}-{end}', URL, '-D', '-', '-o', str(tail)],
                                stdout=subprocess.PIPE, text=True)
        if f'content-range: bytes {offset}-{end}/{SIZE}' in result.stdout.lower():
            if tail.exists() and tail.stat().st_size <= end-offset+1:
                with tmp.open('ab') as f:
                    f.write(tail.read_bytes())
                tail.unlink()
        if tmp.exists() and tmp.stat().st_size == end-start+1:
            tmp.replace(part)
            return part
        print('Retry', start, result.returncode, flush=True)
        time.sleep(3*(attempt+1))
    raise RuntimeError(start)


if __name__ == '__main__':
    (ROOT/'parts').mkdir(parents=True, exist_ok=True)
    archive = ROOT/'LA.verified.zip'
    if archive.exists():
        with archive.open('rb') as stream:
            if hashlib.file_digest(stream, 'md5').hexdigest() == MD5:
                print('Verified archive already present')
                raise SystemExit(0)
        raise ValueError('Existing archive failed verification')
    digest = hashlib.md5()
    with ThreadPoolExecutor(12) as pool, archive.with_suffix('.tmp').open('wb') as out:
        for i, part in enumerate(pool.map(fetch, range(0, SIZE, STEP))):
            data = part.read_bytes()
            digest.update(data)
            out.write(data)
            if i % 10 == 0:
                print(out.tell(), SIZE, flush=True)
    if digest.hexdigest() != MD5:
        raise ValueError('Checksum mismatch')
    archive.with_suffix('.tmp').replace(archive)
