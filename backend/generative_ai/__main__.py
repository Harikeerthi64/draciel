import argparse
import json
from pathlib import Path
from uuid import uuid4
from .explanation import explain


def main():
    parser = argparse.ArgumentParser(description='Explain one validated Phase 9 assessment locally')
    parser.add_argument('assessment',type=Path)
    parser.add_argument('--require-ollama',action='store_true')
    parser.add_argument('--output',type=Path,default=Path('storage/explanations'))
    args = parser.parse_args()
    report = json.loads(args.assessment.read_text(encoding='utf-8-sig'))
    result = explain(report,require_ollama=args.require_ollama)
    args.output.mkdir(exist_ok=True,parents=True)
    path = args.output/(uuid4().hex+'.json')
    path.write_text(json.dumps(result,indent=2,allow_nan=False),encoding='utf8')
    print(result['generation']['mode'],result['summary'],path.resolve())


if __name__=='__main__':
    main()
