"""Process a recording without modifying the input file."""
import argparse
import json
from pathlib import Path

import soundfile as sf

from . import prepare_audio, InvalidAudio


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('recording', type=Path)
    parser.add_argument('--normalize', action='store_true', help='target 0.95 peak with limited boost')
    parser.add_argument('--output', type=Path, default=Path('storage/processed'))
    args = parser.parse_args()
    try:
        audio = prepare_audio(args.recording, normalize=args.normalize)
    except (InvalidAudio, OSError) as exc:
        parser.error(str(exc))
    folder = args.output / audio.report['case_id']
    folder.mkdir(parents=True, exist_ok=False)
    sf.write(folder/'audio.wav', audio.samples, audio.report['sample_rate'], subtype='FLOAT')
    (folder/'report.json').write_text(json.dumps(audio.report, indent=2, allow_nan=False), encoding='utf8')
    print(folder.resolve(), audio.report['quality']['status'])


if __name__ == '__main__':
    main()
