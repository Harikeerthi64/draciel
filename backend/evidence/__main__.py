import argparse
import json
from pathlib import Path
from .collector import analyze


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('recording', type=Path)
    parser.add_argument('--output', type=Path, default=Path('storage/evidence'))
    args = parser.parse_args()
    package = analyze(args.recording)
    args.output.mkdir(parents=True, exist_ok=True)
    path = args.output/(package['case_id']+'.json')
    path.write_text(json.dumps(package,indent=2,allow_nan=False),encoding='utf8')
    print(package['assessment']['classification'], path.resolve())


if __name__ == '__main__':
    main()
