import argparse
from pathlib import Path
from uuid import uuid4
from .assessment import assess, load, save


def main():
    parser = argparse.ArgumentParser(description='Validate a matched case and write a forensic JSON assessment')
    parser.add_argument('evidence',type=Path)
    parser.add_argument('investigations',nargs='+',type=Path)
    parser.add_argument('--source',type=Path)
    parser.add_argument('--output',type=Path,default=Path('storage/assessments'))
    args = parser.parse_args()
    try:
        first,*more = map(load,args.investigations)
        report = assess(load(args.evidence),first,additional_runs=more,source=args.source)
        path = args.output/(uuid4().hex+'.json')
        save(report,path)
    except (ValueError,OSError) as exc:
        parser.error(str(exc))
    print(report['decision']['classification'],path.resolve())


if __name__=='__main__':
    main()
