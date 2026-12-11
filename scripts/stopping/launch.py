# Run inside the Colab kernel after drive.mount. Sets up a vLLM 0.19.0 venv, stages inputs,
# then starts overnight.py in the background (it keeps running if this cell is stopped).
import hashlib, os, shutil, subprocess, sys, time

G = "/content/drive/MyDrive/10723_GenAI"
CODE = f"{G}/code_backup/overnight"
DRIVE_OUT = f"{G}/outputs/proxy4096"
WORK = "/content/work"
VENV = "/content/venv"
PY = f"{VENV}/bin/python"
REV = "ad9f0ae0864d7fbcd1cd905e3c6c5b069cc8b562"
W3_SHA = "569577cb5c4232cdf9e48083f696bc4f31d204b435df3f7d30f916b4df139bf0"  # from Tony's SHA256SUMS

def sh(cmd):
    print("$", cmd, flush=True)
    subprocess.run(cmd, shell=True, check=True)

print(subprocess.run("nvidia-smi --query-gpu=name,memory.total --format=csv,noheader",
                     shell=True, capture_output=True, text=True).stdout, flush=True)
os.makedirs(WORK, exist_ok=True)

# 1. venv with Tony's vLLM version
if not os.path.exists(PY):
    sh("pip install -q uv")
    sh(f"uv venv {VENV} --python 3.12 -q")
    sh(f"uv pip install --python {PY} -q vllm==0.19.0 huggingface_hub safetensors")
sh(f"{PY} -c \"import vllm, torch; print('vllm', vllm.__version__, 'cuda', torch.cuda.is_available())\"")

# 2. inputs
for fn in ["prompts4096.jsonl"]:
    shutil.copy(f"{DRIVE_OUT}/{fn}", f"{WORK}/{fn}")
w3 = f"{WORK}/w3fake_model.safetensors"
if not os.path.exists(w3):
    t = time.time(); shutil.copy(f"{DRIVE_OUT}/w3fake_model.safetensors", w3)
    print(f"copied W3 weights in {time.time() - t:.0f} s", flush=True)
h = hashlib.sha256()
with open(w3, "rb") as f:
    for b in iter(lambda: f.read(1 << 24), b""):
        h.update(b)
assert h.hexdigest() == W3_SHA, f"W3 checkpoint sha256 mismatch: {h.hexdigest()}"
print("W3 checkpoint sha256 OK (matches Tony's Table 1 checkpoint)", flush=True)
sh(f"{PY} -c \"from huggingface_hub import snapshot_download; "
   f"snapshot_download('deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B', revision='{REV}', local_dir='{WORK}/bf16')\"")
for fn in os.listdir(CODE):
    shutil.copy(f"{CODE}/{fn}", f"{WORK}/{fn}")

# 3. start in background
log = open(f"{WORK}/overnight.log", "a")
p = subprocess.Popen([PY, "-u", f"{WORK}/overnight.py", DRIVE_OUT], stdout=log, stderr=subprocess.STDOUT,
                     cwd=WORK, start_new_session=True)
print(f"STARTED overnight.py (pid {p.pid}). Progress: {DRIVE_OUT}/progress.txt ; full log: {WORK}/overnight.log",
      flush=True)
