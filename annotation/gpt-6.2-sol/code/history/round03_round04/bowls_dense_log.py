from bowls_review_log import *
from bowls_dense import jobs

extra={int(k):v for k,v in json.loads((D.parent/'bowl_extra.json').read_text()).items()}
changes={
 1:('labeled',[{'a':301,'b':507}],'左爪放下的白碗在第 301 帧开始从目标碗沿处向侧方偏开，随后两个碗明显分离。第 507 帧重抓的同一只碗开始靠稳目标碗，后续持续嵌入并成摞。'),
 30:('pending',[{'a':186}],'第 186 帧右腕可见夹爪从白碗边沿脱开，随后碗落回原位置一侧。之后右手多次回到同一只碗，抽查至片尾未见稳定嵌套。'),
 44:('pending',[{'a':95}],'第 95 帧右爪尝试抓黑碗后退出，原碗保持在台面。后续左右爪反复靠近，片尾仍有未嵌套的碗，恢复边界待核。'),
 74:('pending',[{'a':163}],'第 163 帧右爪从目标绿碗外缘空退，三只碗仍分开放置；在后段同一位置仍反复对准，无稳定抬碗。'),
 120:('pending',[{'a':371}],'第 371 帧右爪尝试把黑碗放入另一个碗时，两个碗开始沿边缘分离，随后均留在台面，右爪撤离。早段其它放置仍待核。'),
 176:('pending',[{'a':618}],'第 618 帧左腕已打开并从青碗组撤离，满幅显示其中一只仍独立在碗摞外，两只碗继续呈并排状态。更早放置边界待核。'),
 195:('pending',[{'a':187}],'第 187 帧右爪退出后，白碗从夹爪边缘脱开并停在原处。后续反复抓同一只白碗，终局仍三只分开。'),
 303:('pending',[{'a':327}],'第 327 帧左爪退出目标黑碗时，腕部和头部均显示碗仍停在原处。后段同一碗仍未稳定叠入另一个碗，早段首次尝试边界待核。'),
 304:('pending',[{'a':246}],'第 246 帧右爪从绿色目标碗外缘撤离，三个碗保持分开。之后在同一处持续重试，片尾仍未见稳定抬碗。'),
 305:('pending',[{'a':303}],'左爪结束推摆后退出，三个绿碗没有嵌套且有碗侧立；第 303 帧可清楚辨认这一结果。晚段再次靠近未稳定修复。'),
 314:('pending',[{'a':568}],'第 568 帧右爪撤离，两个青碗仍并排停在桌面，至片尾保持相同布局。此前发生的偏移仍需前溯。'),
 315:('pending',[{'a':514}],'第 514 帧右爪从黑碗撤离时，碗仍在碗摞旁边。左爪之后再次尝试抓持，片尾仍未稳定成摞。'),
}
notes={
 119:'三机位局部加密可见碗群最终集中为一摞，腕部能看到层叠碗沿。原始终局为失败，暂无法凭画面确定失败原因。',
 161:'三机位局部加密可见夹爪退出时白碗紧密重叠，终局为何失败仍待核。',
 185:'三机位局部加密可见白碗在桌面上形成单个外轮廓，部分层级被遮挡。原始终局失败，暂无可定的可见征兆点。',
 189:'局部抽帧可见头部画面中只剩一组青碗，腕部已离开。无法断定内部嵌套与原始失败的关系。',
 204:'第 738 帧前后白碗已经汇合，夹爪正常撤离。原始终局为失败，现有抽帧未定位失败点。',
 249:'三机位局部加密可见青碗汇合后左爪退开，头部仅见一处碗组。原始失败的可见原因待核。',
 253:'三机位局部加密可见第三轮放置后只剩一个白碗外轮廓。原始失败的可见原因待核。',
 273:'局部确认两只白碗在摆放后侧立且未嵌套，回看首次倾斜或脱离支撑的起点。',
 302:'最后一次右爪在片尾仍持白碗，终局未成摞。是否存在更早抓空或摆放问题仍待核。',
 321:'三机位局部加密可见白碗成组而夹爪撤离；原始终局为失败，原因与事件起点待核。',
}
assert len(jobs)==30 and set(changes)<=set(jobs) and set(notes)<=set(jobs)
reverse={E[i]['id']:i for i in jobs}
rows=list(map(json.loads,out.open()))
for e in rows:
 k=reverse.get(e['id'])
 if k is None: continue
 e['coverage']='three_view_dense'
 e['dense_centers']=jobs[k]+extra.get(k,[])
 if k in changes:
  status,events,note=changes[k]
  e.update(status=status,events=events,notes=note)
 elif k in notes:
  e.update(status='pending',notes=notes[k])
assert len({e['id'] for e in rows})==330
tmp=out.with_suffix('.tmp')
tmp.write_text(''.join(json.dumps(e,ensure_ascii=False)+'\n' for e in rows))
tmp.replace(out)
print('rows',len(rows),'dense',len(jobs),'centers',sum(len(v)+len(extra.get(k, [])) for k,v in jobs.items()),'changed',len(changes))
