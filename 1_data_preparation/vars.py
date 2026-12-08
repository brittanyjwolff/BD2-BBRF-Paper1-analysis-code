import re
from pathlib import Path
txt = (Path(__file__).resolve().parent / 'variable_list.txt').read_text()
toks=[t for t in re.split(r'\s+',txt) if re.match(r'^[a-z][a-z0-9_]*$',t) and ('_' in t or re.match(r'^[ap]\d+$|^(fast|smok)\d+$',t))]
REQ=[t for t in dict.fromkeys(toks) if t not in ('ymrs_total','fast_total','psqi_total','bipolarcare_managmentofbpcare_')]
BPC=['bipolarcare_managmentofbpcare_'+s for s in ['1','2','3','4','5','6','333','555','777']]
REQ=REQ[:REQ.index('bipolarcare_managmentofbpcare_5')]+BPC+REQ[REQ.index('bipolarcare_managmentofbpcare_5')+1:]
REQ=REQ[:4]+[c for c in ['demo_race_1_'+s for s in ['1','2','3','4','5','6','333','555','777']]]+[r for r in REQ[4:] if not r.startswith('demo_race')]
