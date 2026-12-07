"""Step 0 (10 s): checks python packages, GPUs, data files, disk and Hugging Face access. Exit code 1 = fix first.
Usage: CUDA_VISIBLE_DEVICES=0,1 python check_env.py"""
import os, sys, shutil, importlib, subprocess
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
ok = True
def bad(m):
    global ok; ok = False; print('  [FAIL]', m)
print('python', sys.version.split()[0], sys.executable)
for pkg in ['numpy', 'pandas', 'scipy', 'sklearn', 'torch', 'transformers', 'peft']:
    try:
        m = importlib.import_module(pkg); print(f'  [ok] {pkg} {getattr(m, "__version__", "")}')
    except Exception as e:
        bad(f'{pkg} missing -> {sys.executable} -m pip install {"scikit-learn" if pkg == "sklearn" else pkg}')
try:
    import torch
    n = torch.cuda.device_count(); print(f'  visible GPUs: {n}')
    if n == 0: bad('no GPU visible (check CUDA_VISIBLE_DEVICES / drivers)')
    for i in range(n):
        p = torch.cuda.get_device_properties(i); free, tot = torch.cuda.mem_get_info(i)
        big = p.total_memory / 2**30 >= 30 and torch.cuda.is_bf16_supported()
        print(f'  GPU{i}: {p.name} {tot/2**30:.0f}GB total, {free/2**30:.0f}GB free -> {"bf16 (fast)" if big else "4-bit QLoRA"}')
        if free / 2**30 < 20: bad(f'GPU{i} has <20GB free - someone else is using it, pick another GPU')
        if not big:
            try: importlib.import_module('bitsandbytes'); print('  [ok] bitsandbytes (needed for small GPUs)')
            except Exception: bad(f'bitsandbytes missing (needed on this GPU) -> {sys.executable} -m pip install bitsandbytes')
except Exception as e:
    bad(f'torch/GPU check failed: {e}')
try:
    from common import find_files, DATA_DIR, OUT_DIR
    h, t = find_files(); print(f'  [ok] harvest: {h}\n  [ok] test:    {t}\n  out dir: {OUT_DIR}')
    import pandas as pd
    hv = pd.read_csv(h); print(f'  harvest rows={len(hv)} columns={list(hv.columns)}')
    if not {'review_text', 'sentiment'} <= set(hv.columns): bad('harvest must have columns review_text, sentiment')
except Exception as e:
    bad(f'data: {e}')
hf_home = os.environ.get('HF_HOME', os.path.expanduser('~/.cache/huggingface'))
os.makedirs(hf_home, exist_ok=True)
free_gb = shutil.disk_usage(hf_home).free / 2**30
print(f'  disk free at {hf_home}: {free_gb:.0f}GB (need ~20GB for Qwen + xlm-r)')
if free_gb < 20: bad('not enough disk for model download - set HF_HOME to a bigger disk')
try:
    import urllib.request; urllib.request.urlopen('https://huggingface.co', timeout=10); print('  [ok] huggingface.co reachable')
except Exception as e:
    bad(f'cannot reach huggingface.co ({e}) - models cannot download')
print('\nENV OK' if ok else '\nENV NOT READY - fix the [FAIL] lines above')
sys.exit(0 if ok else 1)
