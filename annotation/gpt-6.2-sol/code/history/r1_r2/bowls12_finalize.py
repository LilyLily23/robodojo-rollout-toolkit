from bowls12 import *
from bowls12_dense import jobs as core
from bowls12_extra import jobs as extra
records={
28:('pending',[(316,)],'第 316 帧附近左爪结束一次抓取尝试时，左侧白碗随开爪留在桌面，后续未确认它与中间碗稳定合并。先前抓放阶段仍需对照。'),
46:('labeled',[(267,363)],'左爪将白碗靠在另一碗上以后，碗沿错开，两个碗在第 267 帧可辨地相互分离。第 363 帧左爪重新稳住桌上的白碗并朝邻碗抬起移动，随后形成稳定碗摞。'),
87:('pending',None,'第 160 帧，夹爪附近的蓝碗发生倾斜并与另一只碗分离。由于后续两只蓝碗交错，恢复配对和第 612 帧的候选仍需确认。'),
111:('pending',None,'第 638 至 680 帧显示右爪持续托住黑碗，到退开时形成重叠碗摞。第 646 帧的初标可能是正常放置，请检查这一段更早的邻碗动作。'),
140:('pending',None,'右腕近景显示叠合碗沿发生转动，第 203 帧附近再次抓取，但未据此确认已恢复同一个叠放动作。'),
156:('pending',[(522,)],'第 522 帧左爪撤开时，两组白碗仍分离，近侧白碗沿桌面倾斜留下。后续右爪另有多次抓放，是否恢复同一叠放子目标需核对。'),
176:('pending',[(699,)],'左爪放下青碗后，第 699 帧已见碗沿相互错开、其中一只从叠合位置斜出。两个碗的错位持续到片尾。'),
184:('pending',[(351,)],'第 351 帧右爪向旁撤开，原来接触的青碗没有留在邻碗上。后续左爪反复尝试，未确认是哪一次持续推进同一叠放。'),
185:('pending',[(214,)],'右腕画面第 214 帧夹爪已经脱离碗沿，目标白碗仍留在原处；之后再次靠近仍未抓稳。后段另有抓取尝试，恢复关系待确认。'),
193:('pending',[(420,)],'第 420 帧，左爪从近侧白碗上撤开，碗仍在桌面且与另一组白碗分离。后续尝试没有形成清楚的稳定叠放。'),
209:('pending',[(718,)],'第 718 帧左爪准备撤开，近旁两个黑碗仍相互错开。直到片尾仍可看到分离；此前相似的抓放需进一步逐帧核对。'),
286:('labeled',[(346,)],'第 346 帧左爪撤离后，三只黑碗仍以碗沿立在桌上，未成为稳定的水平碗摞。后续无恢复动作。'),
296:('pending',None,'第 263 帧附近碗沿发生明显转动，但左爪持续控住碗摞，释放后逐渐立稳。需核对该候选是否只是正常放置。'),
297:('pending',[(283,628)],'初标附近右爪持黑碗靠近时，目标碗沿仍未套入邻碗。后半段左爪在第 628 帧把稳住的一组黑碗移向剩余黑碗，随后形成稳定叠放。'),
312:('pending',[(139,),(548,)],'第 139 帧右爪离开，右侧原目标碗仍留在桌上。第 548 帧左爪搬运另一只黑碗时与碗沿失去接触，碗滑回桌面。未确认各自的恢复配对。'),
317:('pending',None,'头部帧显示后段看似已经聚为一摞，左腕局部只有部分碗沿可见。现有视角不足以判断最终嵌套是否完全，未定位可确认事件。'),
319:('pending',None,'头部帧后段外观看似有重叠白碗，腕部加密帧仍不能确认最终每一只均稳定嵌套。保留待复核。'),
326:('pending',None,'抓取、搬运和放置阶段均可见，但末段白碗正面高度重叠，未确认独立的可见异常。'),
329:('pending',[(226,551)],'第 226 帧在左爪附近刚接触的白碗边缘错开，随后仍能看到两个白碗分离。第 551 帧右爪抓稳剩余白碗并朝另一组移动，之后完成嵌套。'),
}
extra_overview={
102:'后段头部抽帧仅能看到一个相互重叠的绿色碗组，未从该画面确认稳定嵌套，保留已有结论。',
269:'片尾头部抽帧由分离白碗变为重叠外观，不能从俯视图确认全部碗沿，保留已有结论。',
279:'片尾头部抽帧只剩一处重叠的白碗外观，腕部未在这一轮加查，保留已有结论。',
}
P=TMP/'visual_bowls.jsonl'
data=list(map(json.loads,P.read_text().splitlines()))
assert [x['id'] for x in data]==[e['id'] for e in E]
for k,text in extra_overview.items():
 data[k]['review_notes']=text
for k, (status,pts,text) in records.items():
 r=data[k]
 r['coverage']='three_view_dense'
 r['dense_centers']=sorted(set(core[k]+extra.get(k,[])))
 if pts is None or E[k]['status']=='labeled':
  r.update(status=status,review_notes=text)
 else:
  r.update(status=status,notes=text,events=[{'a':p[0],**({'b':p[1]} if len(p)==2 else {})} for p in pts])
assert all(len(r['head_frames'])>=10 for r in data)
assert sum(r['coverage']=='three_view_dense' for r in data)==len(core)
p=TMP/'visual_bowls.jsonl.tmp'
p.write_text(''.join(json.dumps(x,ensure_ascii=False)+'\n' for x in data))
p.replace(P)
print(len(data),sum(len(x['head_frames']) for x in data),len(core),sum(len(r.get('dense_centers',[])) for r in data),sum('events' in r for r in data),sum(r.get('status')=='labeled' for r in data))
