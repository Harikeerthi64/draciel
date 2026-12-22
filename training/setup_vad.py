"""Install just the pinned Silero model and license, without PyTorch."""
import hashlib
import subprocess
import sys
import zipfile
from pathlib import Path

root = Path(__file__).resolve().parents[1]
wheels = Path(sys.prefix) / 'wheels'
wheel = wheels / 'silero_vad-6.3-py3-none-any.whl'
if not wheel.exists():
    subprocess.run([sys.executable, '-m', 'pip', 'download', '--no-deps',
                    '--only-binary=:all:', 'silero-vad==6.3', '-d', str(wheels)], check=True)
if hashlib.sha256(wheel.read_bytes()).hexdigest() != '4ac390372ab796e13051684f3f61bb87e2ee49ed947626285f4d55a19e6a3b90':
    raise ValueError('Unexpected Silero wheel checksum')
with zipfile.ZipFile(wheel) as z:
    for name in ['silero_vad/data/silero_vad_16k_sequence.onnx',
                 'silero_vad-6.3.dist-info/licenses/LICENSE']:
        (root / 'models' / ('silero-' + Path(name).name)).write_bytes(z.read(name))
