"""Run base Qwen3-ASR-1.7B vs Verso v3-weighted on a cheap RunPod GPU (RTX A5000/3090/L4).

Uses -i ~/.runpod/ssh/runpodctl-ssh-key with BatchMode=yes, uploads only the
1.4 MB trimmed clips in out/showcase_clips/, and guarantees pod termination +
verified_absent check in a finally block.
"""

from __future__ import annotations

import json
import pathlib as pl
import subprocess
import sys
import time

sys.path.insert(0, str(pl.Path(__file__).resolve().parent))
import pod_ctl  # noqa: E402

SSH_KEY = pl.Path.home() / ".runpod/ssh/runpodctl-ssh-key"
SSH_PUB = pl.Path.home() / ".runpod/ssh/runpodctl-ssh-key.pub"
LEDGER = pl.Path("out/runpod_spend.jsonl")
OUT_JSON = pl.Path("out/showcase_transcripts.json")

CHEAP_CANDIDATES = [
    ("NVIDIA RTX A5000", "COMMUNITY", 0.30),
    ("NVIDIA RTX A4000", "COMMUNITY", 0.25),
    ("NVIDIA RTX A4500", "COMMUNITY", 0.28),
    ("NVIDIA GeForce RTX 3090", "COMMUNITY", 0.30),
    ("NVIDIA RTX A5000", "SECURE", 0.32),
    ("NVIDIA L4", "SECURE", 0.45),
    ("NVIDIA GeForce RTX 4090", "COMMUNITY", 0.45),
]

REMOTE_SCRIPT = r"""
import json, pathlib as pl, subprocess, tempfile, zlib
import numpy as np, soundfile as sf, torch
from huggingface_hub import snapshot_download
from peft import PeftModel
from transformers import AutoProcessor, Qwen3ASRForConditionalGeneration

MODEL_NAME = "Qwen/Qwen3-ASR-1.7B-hf"
ADAPTER_REPO = "tensorkelechi/verso-lyrics-qwen3-asr-1.7b"
CLIPS_DIR = pl.Path("clips")
OUT_PATH = pl.Path("showcase_transcripts.json")

SONGS = [
    ("bad_guy.mp3", "bad guy", "Billie Eilish", "EN", 0.0, 30.0),
    ("ma_meilleure_ennemie.mp3", "Ma Meilleure Ennemie", "Stromae & Pomme", "FR", 30.0, 60.0),
    ("99_luftballons.mp3", "99 Luftballons", "Nena", "DE", 30.0, 60.0),
    ("despecha.mp3", "DESPECHÁ", "ROSALÍA", "ES", 0.0, 30.0),
    ("get_lucky.mp3", "Get Lucky", "Daft Punk ft. Pharrell", "EN", 30.0, 60.0),
    ("time_hans_zimmer.mp3", "Time", "Hans Zimmer", "INST", 60.0, 85.0),
]

def comp_ratio(text: str) -> float:
    raw = text.encode()
    return len(raw) / max(1, len(zlib.compress(raw)))

def decode_16k(path: pl.Path) -> np.ndarray:
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=True) as f:
        subprocess.run(
            ["ffmpeg", "-y", "-i", str(path), "-ac", "1", "-ar", "16000", "-f", "wav", f.name],
            check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        wav, _ = sf.read(f.name, dtype="float32")
    return wav.mean(axis=1).astype(np.float32) if wav.ndim > 1 else wav.astype(np.float32)

def transcribe(model, processor, wav: np.ndarray) -> dict:
    def _run(extra):
        inp = processor.apply_transcription_request(audio=[wav], sampling_rate=16000, language=None)
        inp = inp.to(model.device, model.dtype)
        with torch.no_grad():
            out = model.generate(**inp, do_sample=False, max_new_tokens=256, repetition_penalty=1.05, **extra)
        return processor.decode(out[:, inp["input_ids"].shape[1]:], return_format="parsed")[0]
    hyp = _run({})
    if comp_ratio(hyp.get("transcription", "")) > 2.4:
        hyp = _run({"no_repeat_ngram_size": 6})
    return {"language": hyp.get("language") or "", "text": (hyp.get("transcription") or "").strip()}

decoded = []
for fname, title, artist, lang, s0, s1 in SONGS:
    p = CLIPS_DIR / fname
    wav = decode_16k(p)
    decoded.append((fname, title, artist, lang, s0, s1, wav))
    print(f"decoded {fname}: {len(wav)/16000:.1f}s", flush=True)

processor = AutoProcessor.from_pretrained(MODEL_NAME)
print(f"loading {MODEL_NAME}...", flush=True)
model = Qwen3ASRForConditionalGeneration.from_pretrained(MODEL_NAME, torch_dtype=torch.bfloat16).to("cuda").eval()

results = []
for fname, title, artist, lang, s0, s1, wav in decoded:
    res = transcribe(model, processor, wav)
    print(f"[base]  {fname}: {res['text'][:80]!r}", flush=True)
    results.append({
        "file": fname, "title": title, "artist": artist, "lang": lang,
        "duration_sec": round(len(wav)/16000, 2),
        "windows": [{"start": s0, "end": s1, "base_lang": res["language"], "base_text": res["text"]}],
    })

print(f"loading adapter {ADAPTER_REPO}...", flush=True)
adapter_dir = snapshot_download(ADAPTER_REPO)
PeftModel.from_pretrained(model.model, adapter_dir)
model.eval()

for (fname, *_rest, wav), r in zip(decoded, results):
    res = transcribe(model, processor, wav)
    print(f"[verso] {fname}: {res['text'][:80]!r}", flush=True)
    r["windows"][0]["verso_lang"] = res["language"]
    r["windows"][0]["verso_text"] = res["text"]

OUT_PATH.write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n")
print("DONE", flush=True)
"""


def _ssh_opts(port: int) -> list[str]:
    return [
        "-i", str(SSH_KEY),
        "-o", "BatchMode=yes",
        "-o", "StrictHostKeyChecking=no",
        "-o", "UserKnownHostsFile=/dev/null",
        "-o", "ConnectTimeout=12",
        "-o", "ServerAliveInterval=10",
        "-o", "ServerAliveCountMax=3",
        "-p", str(port),
    ]


def _scp_opts(port: int) -> list[str]:
    return [
        "-i", str(SSH_KEY),
        "-o", "BatchMode=yes",
        "-o", "StrictHostKeyChecking=no",
        "-o", "UserKnownHostsFile=/dev/null",
        "-o", "ConnectTimeout=12",
        "-P", str(port),
    ]


def main() -> None:
    key = pod_ctl.load_api_key()
    ssh_pub = SSH_PUB.read_text().strip()
    bal_before = pod_ctl.graphql(key, "{ myself { clientBalance } }")["myself"]["clientBalance"]
    print(f"runpod balance before: ${bal_before:.4f}", flush=True)

    pod_id = None
    pod_info = None
    t_start = time.time()

    try:
        # Provision cheapest available GPU
        for gpu_id, cloud, cap in CHEAP_CANDIDATES:
            price = pod_ctl.quote_price(key, gpu_id, cloud)
            print(f"trying {gpu_id} ({cloud}) quoted={price} cap={cap}", flush=True)
            if price is None or price > cap:
                continue
            q = f"""mutation {{ podFindAndDeployOnDemand(input: {{
              cloudType:{cloud}, gpuTypeId:"{gpu_id}", gpuCount:1,
              volumeInGb:0, containerDiskInGb:30,
              name:"verso-showcase-cheap",
              imageName:"{pod_ctl.IMAGE}",
              ports:"22/tcp", startSsh:true,
              env:[{{key:"PUBLIC_KEY",value:{json.dumps(ssh_pub)}}}]
            }}) {{ id costPerHr machine {{ gpuDisplayName }} }} }}"""
            try:
                pod = pod_ctl.graphql(key, q)["podFindAndDeployOnDemand"]
            except Exception as e:
                print(f"  deploy failed: {e}", flush=True)
                continue
            if not pod:
                continue
            pod_id = pod["id"]
            rate = float(pod["costPerHr"])
            pod_info = {"id": pod_id, "gpu": gpu_id, "cloud": cloud, "rate": rate, "machine_gpu": (pod.get("machine") or {}).get("gpuDisplayName")}
            if rate > cap:
                print(f"  actual rate {rate} > {cap}, terminating immediately", flush=True)
                pod_ctl.graphql(key, f'mutation {{ podTerminate(input:{{podId:"{pod_id}"}}) }}')
                pod_id = None
                continue
            print(f"PROVISIONED {pod_info}", flush=True)
            break

        if not pod_id:
            raise RuntimeError("no cheap gpu candidate provisioned")

        # Wait for public SSH port (max 150s)
        host = port = None
        deadline = time.time() + 150
        while time.time() < deadline:
            pods = pod_ctl.graphql(key, "{ myself { pods { id runtime { ports { ip isIpPublic privatePort publicPort } } } } }")["myself"]["pods"]
            cur = next((p for p in pods if p["id"] == pod_id), None)
            ports = ((cur or {}).get("runtime") or {}).get("ports") or []
            hit = next((p for p in ports if p.get("privatePort") == 22 and p.get("isIpPublic")), None)
            if hit:
                host, port = hit["ip"], int(hit["publicPort"])
                break
            time.sleep(5)
        if not host:
            raise RuntimeError("timed out waiting for ssh port")
        print(f"ssh ready: root@{host}:{port}", flush=True)

        # Retry ssh handshake briefly (sshd boot lag)
        for attempt in range(8):
            r = subprocess.run(["ssh", *_ssh_opts(port), f"root@{host}", "mkdir -p /workspace/showcase/clips"], capture_output=True, text=True, timeout=25)
            if r.returncode == 0:
                break
            print(f"  ssh retry {attempt+1}: {r.stderr.strip()[:120]}", flush=True)
            time.sleep(5)
        else:
            raise RuntimeError(f"ssh auth/connect failed: {r.stderr.strip()}")

        # Upload 1.4MB trimmed clips + remote script
        clips = sorted(str(p) for p in pl.Path("out/showcase_clips").glob("*.mp3"))
        assert len(clips) == 6, f"expected 6 clips, got {clips}"
        local_remote_py = pl.Path("out/_remote_showcase.py")
        local_remote_py.write_text(REMOTE_SCRIPT)
        subprocess.run(["scp", *_scp_opts(port), *clips, f"root@{host}:/workspace/showcase/clips/"], check=True, timeout=60)
        subprocess.run(["scp", *_scp_opts(port), str(local_remote_py), f"root@{host}:/workspace/showcase/run.py"], check=True, timeout=30)
        print("uploaded 6 clips + script", flush=True)

        # Install minimal deps and run eval
        cmd = (
            "cd /workspace/showcase && "
            "(command -v ffmpeg >/dev/null || (apt-get update -qq && apt-get install -y -qq ffmpeg >/dev/null)) && "
            "python3 -m pip install --break-system-packages -q --upgrade 'transformers>=5.13.0' peft accelerate soundfile huggingface_hub numpy && "
            "python3 run.py"
        )
        subprocess.run(["ssh", *_ssh_opts(port), f"root@{host}", cmd], check=True, timeout=300)

        # Pull output JSON
        subprocess.run(["scp", *_scp_opts(port), f"root@{host}:/workspace/showcase/showcase_transcripts.json", str(OUT_JSON)], check=True, timeout=30)
        print(f"PULLED {OUT_JSON} ({OUT_JSON.stat().st_size} bytes)", flush=True)

    finally:
        if pod_id:
            print(f"terminating pod {pod_id}...", flush=True)
            for _ in range(3):
                try:
                    pod_ctl.graphql(key, f'mutation {{ podTerminate(input:{{podId:"{pod_id}"}}) }}')
                    break
                except Exception as e:
                    print(f"  terminate retry error: {e}", flush=True)
                    time.sleep(2)
            time.sleep(2)
            remaining = [p["id"] for p in pod_ctl.graphql(key, "{ myself { pods { id } } }")["myself"]["pods"]]
            absent = pod_id not in remaining
            bal_after = pod_ctl.graphql(key, "{ myself { clientBalance } }")["myself"]["clientBalance"]
            elapsed = round(time.time() - t_start, 2)
            usd_booked = round(elapsed / 3600.0 * (pod_info["rate"] if pod_info else 0.0), 4)
            rec = {
                **(pod_info or {"id": pod_id}),
                "purpose": "showcase_eval_cheap",
                "elapsed_s": elapsed,
                "usd_booked": usd_booked,
                "balance_before": bal_before,
                "balance_after": bal_after,
                "verified_absent": absent,
            }
            with LEDGER.open("a") as f:
                f.write(json.dumps(rec) + "\n")
            print(f"TEARDOWN: {json.dumps(rec)}", flush=True)


if __name__ == "__main__":
    main()
