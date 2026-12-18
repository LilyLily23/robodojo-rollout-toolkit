"""Render review frames, or replay the saved merge into a new directory."""
import argparse
from pathlib import Path
import json
import sys

HERE = Path(__file__).resolve().parent
DELIVERY = HERE.parents[1]
BATCHES = {
    'r1_r2': ('annotation_ab_r1_r2', 'r1_r2'),
    'round03_round04': ('annotation_ab_round03_round04', 'round03_round04'),
}

def setup(args):
    history = HERE / 'history' / args.batch
    sys.path.insert(0, str(history))
    import full
    full.ROOT = args.delivery.resolve()
    full.TMP = history
    return full, history

def baseline(history):
    with (history / 'stages.jsonl').open(encoding='utf-8') as source:
        return [json.loads(line) for line in source]

def overview(args, history):
    sys.path.insert(0, str(HERE / 'history' / 'r1_r2'))
    from overview import draw
    from PIL import Image
    episodes = [ep for ep in baseline(history) if ep['task'] == args.task]
    if not episodes:
        raise SystemExit(f'Unknown task: {args.task}')
    if args.start < 0 or args.count < 1 or not episodes[args.start:args.start+args.count]:
        raise SystemExit('The requested episode slice is empty or invalid.')
    drawn = [draw((i,ep)) for i,ep in enumerate(
        episodes[args.start:args.start+args.count], args.start)]
    w,h = drawn[0][0].size
    sheet = Image.new('RGB', (w,h*len(drawn)), '#17242b')
    for i,(row,_) in enumerate(drawn):
        sheet.paste(row,(0,i*h))
    args.out.parent.mkdir(parents=True,exist_ok=True)
    sheet.save(args.out,quality=91)
    records = [{'id':ep['id'],'offered_head_frames':frames}
               for ep,(_,frames) in zip(episodes[args.start:],drawn)]
    args.out.with_suffix('.json').write_text(json.dumps(records,ensure_ascii=False,indent=2)+'\n')

def detail(args, history):
    from audit import detail as render_detail
    from PIL import Image
    ep = next((e for e in baseline(history) if e['id'] == args.episode),None)
    if ep is None or any(not 0 <= f < ep['frames'] for f in args.centers):
        raise SystemExit('Episode or center frame out of range.')
    rows = render_detail((dict(ep,audit=''),args.centers))
    w,h=rows[0].size
    sheet=Image.new('RGB',(w,h*len(rows)),'#17242b')
    for i,row in enumerate(rows):
        sheet.paste(row,(0,i*h))
    args.out.parent.mkdir(parents=True,exist_ok=True)
    sheet.save(args.out,quality=92)

def replay(args, full):
    import combine_visual as merger
    out = args.out.resolve()
    if out.exists() and any(out.iterdir()):
        raise SystemExit('Choose an empty output directory to replay.')
    for name,_ in BATCHES.values():
        if out == full.ROOT / name:
            raise SystemExit('Choose an output directory separate from the delivery.')
    out.mkdir(parents=True,exist_ok=True)
    merger.DST = out
    if args.batch == 'round03_round04':
        import package
        package.DST = out
    merger.build()
    issued_dir = full.ROOT / BATCHES[args.batch][0]
    (out / 'AB_ANNOTATION_GUIDE.md').write_bytes((issued_dir / 'AB_ANNOTATION_GUIDE.md').read_bytes())
    issued = json.loads((issued_dir / merger.JSON_FILE).read_text())
    actual = json.loads((out / merger.JSON_FILE).read_text())
    if issued != actual:
        raise SystemExit('Replay JSON differs from the current issued JSON. Inspect changes before publishing.')
    print('Replay JSON matches the current issued JSON.')

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--batch',choices=BATCHES,required=True)
    parser.add_argument('--delivery',type=Path,default=DELIVERY)
    sub = parser.add_subparsers(dest='command',required=True)
    page = sub.add_parser('overview',help='Render one head-camera contact sheet.')
    page.add_argument('--task',required=True)
    page.add_argument('--start',type=int,default=0)
    page.add_argument('--count',type=int,default=12)
    page.add_argument('--out',type=Path,required=True)
    focus = sub.add_parser('detail',help='Render synchronized three-view frame windows.')
    focus.add_argument('--episode',required=True)
    focus.add_argument('--centers',nargs='+',type=int,required=True)
    focus.add_argument('--out',type=Path,required=True)
    merge = sub.add_parser('replay',help='Replay the historical reviewed ledgers.')
    merge.add_argument('--out',type=Path,required=True)
    args = parser.parse_args()
    full,history = setup(args)
    if args.command=='overview':
        overview(args,history)
    elif args.command=='detail':
        detail(args,history)
    else:
        replay(args,full)

if __name__ == '__main__':
    main()
