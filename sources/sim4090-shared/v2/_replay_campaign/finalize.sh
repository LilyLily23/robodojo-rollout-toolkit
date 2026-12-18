#!/bin/bash
# End of campaign: verify the delta, merge, publish, and emit the report artefacts.
set -uo pipefail
camp=/mnt/public/hhx/Sim/v2/_replay_campaign
py=/mnt/public/cwy/robodojo-x1pro/env/bin/python
cd "$camp"
{ find out/n1 out/n2 -name rerender.json | sed -E "s|^(\./)?out/n[12]/||; s|/rerender.json$||"; } | sort > verify/done.txt
echo "done: $(wc -l < verify/done.txt)"
$py -c "
import json
old={r['cell'] for r in json.load(open('verify/batch5.json'))}
new=[l.strip() for l in open('verify/done.txt') if l.strip() and l.strip() not in old]
open('verify/delta.txt','w').write('\n'.join(new)+('\n' if new else ''))
print('delta', len(new))"
if [ -s verify/delta.txt ]; then
  $py verify_replay.py --queue verify/delta.txt --outs out/n1 out/n2 --json verify/delta.json 2>&1 | tail -2
  $py merge_verify.py verify/final.json verify/batch5.json verify/delta.json
else
  $py merge_verify.py verify/final.json verify/batch5.json
fi
$py publish_replay.py --verify verify/final.json --apply --report verify/final_report.json 2>&1 | tail -5
$py final_report.py > verify/final_summary.txt 2>&1
$py make_readme_section.py > /dev/null 2>&1
$py make_handoff_section.py > /dev/null 2>&1
$py verify_hosts.py | tail -12
echo "--- artefacts ---"; ls -la verify/final.json README_section_11.md handoff_section_494.md final_summary.json
