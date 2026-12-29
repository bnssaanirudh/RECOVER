"""Process-level peak RSS and wall time by simulated branch batch size."""
import os,sys,subprocess,json
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
if len(sys.argv)>1:
    import tank_cpu as t
    import resource,time,numpy as np
    n=int(sys.argv[1]);ids,m,p=t.all_ids(np.arange(len(t.sc)))
    start=time.perf_counter();tr,valid,u=t.simulate(ids[:n],m[:n],p[:n])
    seconds=time.perf_counter()-start
    print(json.dumps(dict(batch=n,wall_seconds=seconds,peak_process_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,output_array_mib=(tr.nbytes+valid.nbytes+u.nbytes)/1024**2)))
else:
    import pandas as pd
    from pathlib import Path
    out=[]
    for n in [1,8,32,128,512,2048]:
        out.append(json.loads(subprocess.check_output([sys.executable,__file__,str(n)],text=True)))
    pd.DataFrame(out).to_csv(Path(__file__).parent/'results/E8_process_memory.csv',index=False)
    print(pd.DataFrame(out).to_string(index=False))
