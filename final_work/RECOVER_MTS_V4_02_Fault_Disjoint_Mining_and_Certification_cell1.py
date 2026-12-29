# Run in a fresh Python 3.11+ CPU runtime. No GPU needed.
import sys, subprocess, importlib.metadata as md, os
assert sys.version_info >= (3,11), "Python 3.11+ required"
# Change these two settings if desired. Mount Google Drive yourself before setting a Drive path.
os.environ.setdefault('RECOVER_PROFILE','paper')
# os.environ['RECOVER_ROOT']='/content/drive/MyDrive/RECOVER_MTS_V4'
# os.environ['RECOVER_N1_ZIP']='/content/drive/MyDrive/RECOVER_MTS_V4/paper/RECOVER_MTS_N1_<run_id>_evidence.zip'
pins={'numpy':'2.3.5','pandas':'2.2.3','scipy':'1.17.0','scikit-learn':'1.8.0','matplotlib':'3.10.8'}
missing=[]
for name,v in pins.items():
    try: current=md.version(name)
    except md.PackageNotFoundError: current=None
    if current!=v:missing.append(f'{name}=={v}')
if missing:
    subprocess.check_call([sys.executable,'-m','pip','install',*missing])
    print('Installed pinned dependencies. If already imported modules are stale, restart runtime and rerun.')
for name,v in pins.items():assert md.version(name)==v,(name,md.version(name),v)
import importlib
for package,v in pins.items():
    module=importlib.import_module({'scikit-learn':'sklearn','tep-studio':'tep_studio'}.get(package,package))
    assert module.__version__==v, f'Stale loaded {package}; restart the runtime and rerun.'
print('Dependency check passed')
