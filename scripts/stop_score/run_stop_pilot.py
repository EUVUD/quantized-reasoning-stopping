# Stop-decision pilot (exploratory, D_sel): BF16 and GPTQ-W3 stop probabilities at paragraph ends.
# Run from a Colab cell after drive.mount() and auth.authenticate_user(). Uses Colab's built-in torch.
from googleapiclient.discovery import build
from googleapiclient.http import MediaIoBaseDownload
from pathlib import Path
import shutil, subprocess, sys

svc = build("drive", "v3")


def fetch(file_id, dst):
    dst = Path(dst); dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        return
    with open(dst, "wb") as fh:
        dl = MediaIoBaseDownload(fh, svc.files().get_media(fileId=file_id), chunksize=64 * 2**20)
        done = False
        while not done:
            _, done = dl.next_chunk()
    print("downloaded", dst, flush=True)


def run(*args):   # stream the script's output into the cell
    p = subprocess.Popen([sys.executable, "-u", "/content/stop_hazard.py", *args],
                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    for line in p.stdout:
        print(line, end="", flush=True)
    assert p.wait() == 0, "failed - see the error above"


PROJECT = Path("/content/drive/MyDrive/10723_GenAI")
OUT = PROJECT / "outputs/stop_hazard"
shutil.copy2(PROJECT / "code_backup/stop_hazard.py", "/content/stop_hazard.py")
subprocess.run("nvidia-smi --query-gpu=name,memory.total --format=csv", shell=True)
fetch("1F_vEp5pcA0b7Tr-5Ks5QSk_s9ETogpD_", "/content/proxy/scores.jsonl")          # Tony's 90 traces
q = "'1dHlRRM0TLWRIL4anRd50rft5mxnekMfh' in parents and trashed = false"           # Tony's W3 fake checkpoint
for f in svc.files().list(q=q, fields="files(id,name,mimeType)", pageSize=100).execute()["files"]:
    if f["mimeType"] != "application/vnd.google-apps.folder":
        fetch(f["id"], f"/content/w3/{f['name']}")
subprocess.run("cd /content/w3 && sha256sum -c SHA256SUMS", shell=True)

common = ["--traces-dir", str(PROJECT / "outputs/traces"), "--scores", "/content/proxy/scores.jsonl"]
Path("/content/smoke_bf16.jsonl").unlink(missing_ok=True)
run("--model", "bf16", "--out", "/content/smoke_bf16.jsonl", "--limit", "2", *common)    # smoke test
for name, model in [("bf16", "bf16"), ("w3", "/content/w3")]:
    if not (OUT / f"{name}.jsonl").exists():
        run("--model", model, "--out", str(OUT / f"{name}.jsonl"), *common)
print("DONE: both files in", OUT)
