"""Small offline checkpoint inventory. Never loads models."""
from revision_b_queue import order
from revision_b_blocks import *
p=verify()
require('audit')
print('Audit verified. Pause marker:',(B/'PAUSE').exists())
done=[]
for stage in order:
    if not (B/(stage+'.done')).exists():
        print('Next unfinished stage',stage)
        rows=0
        for file in sorted(B.glob(stage+'_*.gz')):
            if not file.stem.split('_')[-1].isnumeric():continue
            q=readb(file.name)
            assert q['stage']==stage and q['offset']==rows
            rows+=len(unpack(file.name,stage,rows,q['indices'],q['dependency']))
        print('Committed rows of current stage',rows)
        break
    require(stage)
    done.append(stage)
print('Verified stages',len(done),'of',len(order),done[-2:])
if (B/'verified.done').exists():require('verified');print('Final verification receipt present')
