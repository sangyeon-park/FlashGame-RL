"""Summarize complete site replay against the recorded Ruffle reference."""
from pathlib import Path
import json,math
p=Path('measurements/dadnme_site_full_20261101');fields=json.loads((p/'fields.json').read_text());names=['tick']+['.'.join(x)for x in fields]
base=[s.split(',')for s in Path('measurements/dadnme_best_ten_20261101/js_trace.txt').read_text().splitlines()]
def eq(a,b):
 if a==b:return True
 try:return math.isclose(float(a),float(b),rel_tol=1e-10,abs_tol=1e-7)
 except:return False
report={}
for kind in ['training','website']:
 path=p/(kind+'.json')
 if not path.exists():continue
 raw=json.loads(path.read_text());rows=[x['state'].split(',')for x in raw['states']];terminal=next((r for r in rows if r[72] in ['5','6']),None)
 groups={'camera':[1,2],'player':list(range(3,14)),'progress':list(range(14,19))+[21,22,72],'enemies':list(range(23,71)),'rng':[71]};diffs={}
 for group,idx in groups.items():
  first=None;count=0
  for i,(a,b)in enumerate(zip(base,rows)):
   changes=[{'field':names[j],'reference':a[j],'actual':b[j]}for j in idx if not eq(a[j],b[j])]
   if changes:
    count+=1
    if first is None:first={'frame':i+1,'changes':changes}
  diffs[group]={'different_frames':count,'first':first}
 last=next((r for r in reversed(rows)if r[7]),None)
 deaths=0
 for a,b in zip(rows,rows[1:]):
  for j in range(26,69,6):
   try:deaths+=int(float(a[j])>0 and float(b[j])<=0)
   except ValueError:pass
 report[kind]={'observed_enemy_health_deaths':deaths,'frames':len(rows),'terminal_frame':terminal[0]if terminal else None,'root_frame':terminal[72]if terminal else rows[-1][72],'cleared':bool(terminal and terminal[72]=='5'),'last_player':dict(zip(names[7:10],last[7:10]))if last else None,'comparisons':diffs,'logic_hz':(len(rows)-1)*1000/(raw['states'][-1]['wall']-raw['states'][0]['wall'])}
if (p/'website_ruffle.txt').exists() and (p/'website.txt').exists():
 a=[r.split(',')for r in (p/'website_ruffle.txt').read_text().splitlines()];b=[r.split(',')for r in (p/'website.txt').read_text().splitlines()];d=[i+1 for i,(x,y)in enumerate(zip(a,b))if any(not eq(xx,yy)for xx,yy in zip(x,y))];report['website_runtime_comparison']={'frames':min(len(a),len(b)),'different_frames':len(d),'first_difference_frame':d[0]if d else None}
(p/'comparison.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
