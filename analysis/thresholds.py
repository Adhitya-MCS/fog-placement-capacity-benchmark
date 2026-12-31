"""Reproduce the independent capacity sweep with Python standard library only."""
from fractions import Fraction as F
import csv
from pathlib import Path
rows=[]
for k in [F(3,2),F(8,5),F(2),F(9,4)]:
 d=930*k
 for tier,C in [('L2',1459),('L3',6031)]:
  bp=[F(m)*d/C for m in range(1,20) if F(95,100)<=F(m)*d/C<=F(105,100)]
  for s in sorted(set([F(i,1000) for i in range(950,1051)]+bp)):
   c2=1459*(s if tier=='L2' else 1);c3=6031*(s if tier=='L3' else 1)
   slots=23*min(int(F(1000)//d),8192//300)+17*min(int(c2//d),8192//300)+min(int(c3//d),32768//300)
   rows.append(dict(k=float(k),tier_varied=tier,scale=float(s),scale_exact=str(s),slots=slots,H_star=max(0,12-slots)))
p=Path('results/validation_v2/capacity/threshold_sweep.csv')
p.parent.mkdir(parents=True,exist_ok=True)
with p.open('w') as f:
 w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
print(f"{len(rows)} analytical points written to {p}")
