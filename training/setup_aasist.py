"""Fetch the official pinned AASIST weights if absent."""
import hashlib
from urllib.request import urlopen

from backend.detectors.dl import SOURCE, SHA, DIR

if __name__ == '__main__':
    DIR.mkdir(parents=True, exist_ok=True)
    path = DIR/'AASIST.pth'
    if path.exists():
        data = path.read_bytes()
    else:
        url = f'https://raw.githubusercontent.com/clovaai/aasist/{SOURCE}/models/weights/AASIST.pth'
        with urlopen(url, timeout=90) as response:
            data = response.read(2_000_000)
    if hashlib.sha256(data).hexdigest() != SHA:
        raise ValueError('Unexpected AASIST weights')
    if not path.exists():
        path.write_bytes(data)
    print('Verified', path)
