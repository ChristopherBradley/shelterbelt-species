python -u -c "
import time, numpy as np, pandas as pd
from treespec import pilotlib, spectempfeat
t=time.time(); meta=pilotlib.crown_meta(min_n=300); print('meta', round(time.time()-t,1), flush=True)
t=time.time(); df,cols=pilotlib.attach_store(meta,'crown',(2023,)); print('attach', round(time.time()-t,1), len(df), df.shape[1], flush=True)
t=time.time()
names, interp, new = [], [], {}
for sig in spectempfeat.SIGNALS:
    M = spectempfeat._block(df, sig)
    s = spectempfeat.curve_stats(M)
print('curve_stats all signals', round(time.time()-t,1), flush=True)
t=time.time(); st,i=spectempfeat.build(df); print('build total', round(time.time()-t,1), len(st), df.shape[1], flush=True)
t=time.time(); c=pilotlib.monthly_cube(df); print('cube', round(time.time()-t,1), c.shape, flush=True)
" 2>&1 | grep -v Warning
