#!/usr/bin/env bash
set -euo pipefail
umask 022
base=/media/star/Work/Sim
baseline="$base/.delivery-20261126-stage"
stage="$base/.delivery-20261126-repaired"
remote=/mnt/public/hhx/Sim
remote_baseline="$remote/.delivery-20261126-stage"
remote_stage="$remote/.delivery-20261126-repaired"
plan="$stage/checks/SEALED-PLAN.jsonl"
opts=(-o BatchMode=yes -o StrictHostKeyChecking=yes -o ConnectTimeout=9 -o ServerAliveInterval=15 -o ServerAliveCountMax=3)
host=root@113.56.214.18
exec 8>>"$baseline/repair/release-orchestration.lock"
flock -n 8
exec 9>>"$baseline/publish.lock"
flock -x 9
python3 -EBu - "$baseline" "$stage" <<'PY'
from collections import Counter
import csv, hashlib, io, json, sys
from pathlib import Path

baseline, stage = map(Path, sys.argv[1:])
sys.path.insert(0, str(baseline / 'scripts'))
from publish_delivery import DATA, REVIEW_VERSION, check_ready, choose_root, read_plan, write_json_atomic


def require(condition, message):
    if not condition:
        raise ValueError(message)


def by_id(text):
    result = {}
    for line in text.splitlines():
        if line.strip():
            row = json.loads(line)
            require(row['id'] not in result, f"Duplicate candidate source {row['id']}")
            result[row['id']] = row
    return result


require((baseline / 'publish.hold.json').is_file(), 'Missing baseline publication hold')
old, new, bundle = choose_root(stage.parent, stage)
plan = stage / 'checks/SEALED-PLAN.jsonl'
receipt = stage / 'bundle-verified.json'
receipt_source = receipt if receipt.exists() or receipt.is_symlink() else stage / 'checks/bundle-verified.json'
_, _, roots, verified = check_ready(plan, old, new, bundle, receipt_source)
plan_sha, files = read_plan(plan)
require(plan_sha == verified['plan_sha256'], 'Plan changed during review')
root = roots[DATA]


def read_sealed(relative, reviewed_sha=None):
    name = Path(relative).as_posix()
    require(name in files, f'Review evidence is missing from the plan: {name}')
    entry = files[name]
    path = root / name
    require(path.is_file() and path.resolve(strict=True) == path, f'Review evidence path changed: {name}')
    content = path.read_bytes()
    sha = hashlib.sha256(content).hexdigest()
    require(sha == entry['sha256'] and len(content) == entry['bytes']
            and (reviewed_sha is None or sha == reviewed_sha), f'Review evidence hash mismatch: {name}')
    return content


def read_evidence(relative, reviewed_sha=None):
    return json.loads(read_sealed(relative, reviewed_sha))


catalog = by_id((baseline / 'catalog/accepted.jsonl').read_text())
qa = by_id(read_sealed(DATA / 'evidence/qa.jsonl').decode('utf-8'))
sources = by_id(read_sealed(DATA / 'SOURCES.jsonl').decode('utf-8'))
require(len(catalog) == 720 and qa.keys() == sources.keys() == catalog.keys(), 'Candidate QA is incomplete')
moving = {row['id'] for row in json.loads((baseline / 'repair/checks/vla-anchor-nonstationary.json').read_bytes())}
require(moving <= catalog.keys() and all('/dlaa_after_restore_motion' in (qa[key].get('rerender_json') or '') for key in moving),
        'A moving restore anchor has no corrected replay')
allowed = {'accepted', 'failed', 'clean-reuse'}
for identity, row in qa.items():
    outcome = row['outcome']
    source = sources[identity]
    require(outcome in allowed and source['outcome'] == outcome and source['qa'] == row
            and source['task'] == catalog[identity]['task'] and row.get('verified_terminal') is True,
            f'Unreviewed or inconsistent candidate {identity}')
    episode = DATA / 'sources' / identity / 'episode.json'
    require(source['source_paths']['episode'] == episode.as_posix()
            and read_evidence(episode)['success'] is False, f'Original source episode is invalid: {identity}')
    if outcome == 'failed':
        evidence = source['evidence']
        require(row['reasons'] and evidence['status'] == 'closed', f'Failure evidence is open for {identity}')
        profile = evidence['profile']
        prefix = DATA / 'evidence' / 'failed' / profile / identity
        receipt_name = prefix / 'rerender.json'
        require(row['rerender_json'] == f'results/{profile}/{identity}/rerender.json'
                and evidence['receipt'] == receipt_name.as_posix(), f'Failure receipt path differs for {identity}')
        outer = read_evidence(receipt_name, row.get('rerender_sha256'))
        inner_name = Path(outer['result'])
        require(not inner_name.is_absolute() and '..' not in inner_name.parts and len(inner_name.parts) > 1
                and inner_name.name == 'rerender.json' and evidence['result'] == (prefix / inner_name).as_posix(),
                f'Failure result path differs for {identity}')
        result = read_evidence(prefix / inner_name, row.get('result_sha256'))
        verdict = result['real_verdict']
        require(outer['id'] == result['id'] == result['source_traj_sha256'] == identity
                and isinstance(verdict, dict) and verdict == row['real_verdict']
                and verdict.get('verdict') in ('pass', 'fail')
                and outer.get('real_success') is result.get('real_success') is (verdict['verdict'] == 'pass'),
                f'Failure lacks a terminal same-run verdict for {identity}')
    elif outcome == 'accepted':
        requested = catalog[identity]['switch_step']
        observed = row['state']['metrics']['source_switch_step']
        require(row['picture']['gate'] in ('pass', 'pass_relaxed') and row['state']['gate'] == 'pass'
                and row['real_verdict']['verdict'] == 'pass', f'Admission gates disagree for {identity}')
        require(type(requested) is int and requested >= 0 and source['requested_switch_step'] == requested
                and type(observed) is int and observed == source['admission']['switch_step'] == max(1, requested),
                f'Archived source switch step disagrees with admission for {identity}')
    else:
        require(not row.get('risk_groups') and not source.get('risk_groups') and row['reuse_basis'],
                f'Clean reuse lacks a reviewed basis for {identity}')

admitted = {identity for identity, row in qa.items() if row['outcome'] in ('accepted', 'clean-reuse')}
summary = read_evidence(DATA / 'SUMMARY.json')
index = by_id(read_sealed(DATA / 'INDEX.jsonl').decode('utf-8'))
text = read_sealed(DATA / 'INDEX.tsv').decode('utf-8')
rows = list(csv.DictReader(io.StringIO(text, newline=''), delimiter='\t'))
require(index.keys() == admitted == {row['id'] for row in rows}
        and len(rows) == len(admitted) == summary['unique_vla_sources'] > 0, 'Published source counts disagree')
require(Counter(row['task'] for row in rows) == Counter(summary['by_task'])
        and Counter(row['outcome'] for row in qa.values()) == Counter(summary['by_outcome'])
        and summary['preserved_sources'] == len(catalog), 'Summary counts disagree with the sealed evidence')
for row in rows:
    identity = row['id']
    record = index[identity]
    require(row['task'] == record['task'] == catalog[identity]['task']
            and row['source_episode'] == record['delivery_source_paths']['episode'] == sources[identity]['source_paths']['episode'],
            f'Index source or task differs for {identity}')

if receipt_source != receipt:
    write_json_atomic(receipt, verified)
review = {'version': REVIEW_VERSION, 'plan_sha256': plan_sha, 'candidate_sources': len(catalog),
          'published_sources': len(admitted), 'pending_candidates': 0}
write_json_atomic(stage / 'release-reviewed.json', review)
print('Reviewed repaired delivery candidate', review)
PY
flock -u 9
exec 9>&-
ssh -T "${opts[@]}" -p 41275 "$host" "test -f '$remote_baseline/publish.hold.json' && test ! -L '$remote_stage' && test ! -L '$remote_stage/scripts' && test ! -L '$remote_stage/checks' && test ! -L '$remote_stage/bundle' && mkdir -p '$remote_stage/scripts' '$remote_stage/checks' '$remote_stage/bundle'"
scp -q "${opts[@]}" -P 41275 "$baseline/scripts/publish_delivery.py" "$baseline/scripts/stage_bundle.py" "$host:$remote_stage/scripts/"
scp -q "${opts[@]}" -P 41275 "$plan" "$host:$remote_stage/checks/"
scp -q "${opts[@]}" -P 41275 "$baseline/checks/SEALED-PLAN.jsonl" "$host:$remote_stage/checks/PRE-REPAIR-PLAN.jsonl"
if ! ssh -T "${opts[@]}" -p 41275 "$host" "python3 -EBu '$remote_stage/scripts/publish_delivery.py' check-ready '$remote' --repaired --plan '$remote_stage/checks/SEALED-PLAN.jsonl'"; then
    ssh -T "${opts[@]}" -p 41275 "$host" 'python3 -EBu -' >"$stage/checks/a100-repaired-missing.jsonl" <<'PY'
from pathlib import Path
from hashlib import file_digest
import json, os, shutil

base = Path('/mnt/public/hhx/Sim')
old = base / '.delivery-20261126-stage/bundle'
stage = base / '.delivery-20261126-repaired'
fresh = stage / 'bundle'
for path in (base / 'delivery_20261126', stage / 'publish-intent.json'):
    if path.exists() or path.is_symlink():
        raise ValueError(f'Cannot restage after publication has started: {path}')
if fresh.resolve(strict=True) != fresh:
    raise ValueError(f'Unsafe remote assembly directory: {fresh}')
os.umask(0o022)
prev = {r['relative']: r for r in map(json.loads, (stage / 'checks/PRE-REPAIR-PLAN.jsonl').read_text().splitlines())}


def good(path, row):
    if not path.is_file() or path.is_symlink() or path.stat().st_size != row['bytes']:
        return False
    with path.open('rb') as stream:
        return file_digest(stream, 'sha256').hexdigest() == row['sha256']


for row in map(json.loads, (stage / 'checks/SEALED-PLAN.jsonl').read_text().splitlines()):
    rel = row['relative']
    relative = Path(rel)
    if relative.is_absolute() or '..' in relative.parts:
        raise ValueError(f'Unsafe sealed path: {rel}')
    dest = fresh / rel
    if dest.resolve() != dest or dest.is_symlink():
        raise ValueError(f'Unsafe remote destination: {dest}')
    if good(dest, row) and dest.stat().st_mode & 0o444 == 0o444:
        continue
    old_row = prev.get(rel) or {}
    if dest.exists() or old_row.get('sha256') != row['sha256']:
        print(json.dumps(row))
        continue
    for source in [old / rel, *map(Path, (old_row.get('candidates') or {}).get('a100') or [])]:
        if source.resolve() != source or not source.is_relative_to('/mnt/public') or not good(source, row):
            continue
        dest.parent.mkdir(parents=True, exist_ok=True)
        with source.open('rb') as original, dest.open('xb') as copy:
            shutil.copyfileobj(original, copy, 2**21)
        dest.chmod(0o644)
        break
    else:
        print(json.dumps(row))

curated = fresh / 'data/valid_takeovers'
if curated.is_dir():
    for directory in (curated, *curated.rglob('*')):
        if directory.is_dir() and directory.resolve() == directory:
            directory.chmod(0o755)
PY
    python3 -EBu "$baseline/scripts/push_delivery.py" "$stage" "$stage/checks/a100-repaired-missing.jsonl" --repaired --lanes 5
    ssh -T "${opts[@]}" -p 41275 "$host" "python3 -EBu '$remote_stage/scripts/publish_delivery.py' verify '$remote' --repaired --plan '$remote_stage/checks/SEALED-PLAN.jsonl'"
fi
python3 -EBu "$baseline/scripts/publish_delivery.py" check-ready "$base" --repaired --plan "$plan"
scp -q "${opts[@]}" -P 41275 "$stage/release-reviewed.json" "$host:$remote_stage/"
ssh -T "${opts[@]}" -p 41275 "$host" "python3 -EBu '$remote_stage/scripts/publish_delivery.py' publish '$remote' --repaired --plan '$remote_stage/checks/SEALED-PLAN.jsonl'"
python3 -EBu "$baseline/scripts/publish_delivery.py" publish "$base" --repaired --plan "$plan"
python3 -EBu "$baseline/scripts/publish_delivery.py" check-published "$base" --repaired --plan "$plan" >"$stage/checks/published-local.json"
ssh -T "${opts[@]}" -p 41275 "$host" "python3 -EBu '$remote_stage/scripts/publish_delivery.py' check-published '$remote' --repaired --plan '$remote_stage/checks/SEALED-PLAN.jsonl'" >"$stage/checks/published-a100.json"
cmp -- "$stage/checks/published-local.json" "$stage/checks/published-a100.json"
printf 'Repaired delivery published with matching workstation and A100 receipts\n'
