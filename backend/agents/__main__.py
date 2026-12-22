import argparse
import json
from pathlib import Path
from uuid import uuid4
from .workflow import investigate


def main():
    parser = argparse.ArgumentParser(description='Investigate a Phase 7 evidence JSON locally')
    parser.add_argument('package',type=Path)
    parser.add_argument('--source',type=Path,help='Original audio for conflict replay')
    parser.add_argument('--output',type=Path,default=Path('storage/investigations'))
    args = parser.parse_args()
    report = investigate(json.loads(args.package.read_text(encoding='utf-8-sig')),source=args.source)
    args.output.mkdir(parents=True,exist_ok=True)
    path = args.output/(uuid4().hex+'.json')
    path.write_text(json.dumps(report,indent=2,allow_nan=False),encoding='utf8')
    print(report['decision'],path.resolve())


if __name__ == '__main__':
    main()
