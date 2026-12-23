"""python run_all.py          everything from data/balances.csv (about 15 minutes on two cores)
python run_all.py quick     without the simulations of Tables 3 and B1 (about 1 minute)
python run_all.py raw       first rebuilds data/balances.csv from the JODI files in raw/"""
import os, subprocess, sys
from pathlib import Path
code=Path(__file__).resolve().parent/'code'; arg=sys.argv[1:]; (code.parent/'results').mkdir(exist_ok=True)
for f in (code.parent/'results').glob('*.*'): f.unlink()          # nothing from an earlier run is compared
steps=(['build_data.py','quality.py'] if 'raw' in arg else [])+['check_algebra.py','note_results.py','inference.py','check_duality.py','jos_extra.py','make_figure.py','compare.py']
for s in steps:
    print(f'\n=== {s}',flush=True); r=subprocess.run([sys.executable,'-W','ignore',s]+(['quick'] if 'quick' in arg and s in ('jos_extra.py','compare.py') else []),cwd=code,env={**os.environ,'OMP_NUM_THREADS':'1','PYTHONPATH':str(code)})
    if r.returncode: sys.exit(f'{s} stopped with an error' if s!='compare.py' else 'some results differ from the paper')
