from full import TMP,ROOT
p=TMP/'review_template.html'
from pathlib import Path
s=Path('/tmp/sim-ab-r1/review_template.html').read_text()
s=s.replace('r1 · 问题事件标注','r1 / r2 · 问题事件标注').replace('RoboDojo · r1 问题事件标注','RoboDojo · r1 / r2 问题事件标注')
s=s.replace('<label>任务 <select id="task"></select></label>', '''<label>轮次 <select id="round"><option value="1">r1</option><option value="2">r2</option></select></label>
<label>任务 <select id="task"></select></label>''')
s=s.replace('<option value="pending">待复核</option><option value="labeled">已标注</option>','<option value="pending">优先复核</option><option value="automatic">自动初标</option><option value="labeled">视频抽帧复核</option>')
s=s.replace('<button id="prev" aria-label="上一条">','<label>搜索 <input id="search" type="search" placeholder="selector / layout / ID"></label>\n<button id="prev" aria-label="上一条">')
s=s.replace('sim-ab-r1-20261201-v1','sim-ab-r1-r2-20261202-v1')
s=s.replace("const stateText = {labeled: '已标注', pending: '待复核'};", "const stateText = {labeled: '视频抽帧复核', pending: '优先复核', automatic: '自动初标'};")
s=s.replace("  const done = data.episodes.filter(item => roundEvents(item).status === 'labeled').length;\n  $('totals').textContent = '6 个任务 · 每任务 50 条 · 已标注 ' + done + ' / ' + data.episodes.length;", """  const done = data.episodes.filter(item => roundEvents(item).status === 'labeled').length;
  const pending = data.episodes.filter(item => roundEvents(item).status === 'pending').length;
  $('totals').textContent = data.episodes.length + ' 条 · 视频抽帧复核 ' + done + ' · 优先复核 ' + pending;""")
s=s.replace("$('task').addEventListener('change', () => populate());","$('task').addEventListener('change', () => populate());\n$('round').addEventListener('change', () => populate());\n$('search').addEventListener('input', () => populate());")
s=s.replace("  pool = data.episodes.filter(item => item.task === $('task').value && (!filter || roundEvents(item).status === filter));","""  const find = $('search').value.trim().toLowerCase();
  pool = data.episodes.filter(item =>
    item.round === Number($('round').value) && item.task === $('task').value &&
    (!filter || roundEvents(item).status === filter) &&
    (!find || (item.id+' selector'+item.selector+' layout'+item.layout).toLowerCase().includes(find))
  );""")
s=s.replace("savedState === 'pending' ? '待复核。本条还没有可导出的结论。' : '本条的事件列表为空。';","savedState === 'labeled' ? '本条没有确认到可标事件。' : '尚未定位到事件。';")
s=s.replace("if (!current) return;\n  const h = current.hints;", "if (!current) { $('hint-section').hidden = true; return; }\n  const h = current.hints;")
s=s.replace("    const {id,task,selector,layout,success,frames} = item;","    const {id,task,round,selector,layout,success,frames} = item;")
s=s.replace("    const record = {id,task,selector,layout,success,frames,status:saved.status,method:saved.method,notes:saved.notes};\n    if (saved.status==='labeled') record.events=saved.events || [];","    const record = {id,task,round,selector,layout,success,frames,status:saved.status,method:saved.method,notes:saved.notes,events:saved.events || []};\n    if (!local[id] && item.evidence?.length) record.evidence=item.evidence;")
s=s.replace("const {round,frame_index_base,fps,selection,review_method} = data;\n  const payload = {round,frame_index_base,fps,selection,review_method,episodes};","const {rounds,frame_index_base,fps,review_method} = data;\n  const payload = {rounds,frame_index_base,fps,review_method,episodes};")
s=s.replace("link.download='event_points_ab_r1.json'","link.download='event_points_ab_r1_r2.json'")
p.write_text(s)
