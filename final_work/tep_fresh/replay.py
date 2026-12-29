"""Replay all historical V3 protocols from archived protocol JSON, then compare."""
import importlib.util,sys,json,os,subprocess
from pathlib import Path
P=Path(__file__).resolve().parent;R=P.parents[1]
sys.path.insert(0,str(R/'inputs/v3/src'))
spec=importlib.util.spec_from_file_location('tep_v3',R/'inputs/v3/tep_benchmark_v3.py')
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
m.OUT=P/'evidence/tep_v3';m.OUT.mkdir(parents=True,exist_ok=True)
for tag in ('main','fine','fine_positive'):
    cfg=json.loads((R/'inputs/v3/evidence/tep_v3'/f'{tag}_protocol.json').read_text())
    m.FAULTS=tuple(cfg['fault_ids']);m.DURS=tuple(cfg['fault_durations']);m.CAL_SEEDS=tuple(cfg['calibration_seeds'])
    m.main(float(cfg['dt']),tuple(cfg['test_seeds']),tag)
subprocess.run([sys.executable,str(P/'compare.py')],check=True)
