"""VoiceClone: local, CPU-only, English voice cloning (Kyutai Pocket TTS).
Every voice needs a consent record. No consent record, no cloning.

Commands:
  python voiceclone.py add   --name raafat --owner "Raafat Khalil" --sample my.wav [--self]
  python voiceclone.py list
  python voiceclone.py speak --voice raafat --text "Hello" [--out out.wav] [--file chapter.txt]
  python voiceclone.py serve            (web UI at http://localhost:8765)
"""
import argparse, datetime, json, re, sys, time, html, io, wave
from pathlib import Path

HOME = Path(__file__).parent
VOICES = HOME / "voices"
OUT = HOME / "output"
_model = None

def safe_name(n):
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,40}", n):
        sys.exit("Name must be letters, digits, _ or - (max 40).")
    return n

def model():
    global _model
    if _model is None:
        from pocket_tts import TTSModel
        try:
            _model = TTSModel.load_model()
        except Exception:
            import os
            os.environ["HF_HUB_OFFLINE"] = "1"
            try:
                import huggingface_hub.constants as hc
                hc.HF_HUB_OFFLINE = True
            except Exception:
                pass
            _model = TTSModel.load_model()
    return _model

def cloning_status():
    """(ok, message). Cloning needs the gated weights; fail loudly if they are missing."""
    try:
        m = model()
    except Exception as e:
        return False, "Model failed to load: " + str(e)[:200]
    if not getattr(m, "has_voice_cloning", True):
        return False, ("Voice cloning weights are NOT available on this PC (no Hugging Face login and not cached). "
                       "Cloning is disabled so it cannot silently use a default voice. Log in to Hugging Face and restart.")
    return True, "Cloning engine ready."

def consent_ok(name):
    f = VOICES / name / "consent.json"
    if not f.exists():
        return False
    try:
        c = json.loads(f.read_text(encoding="utf-8"))
    except Exception:
        return False
    return bool(c.get("owner")) and c.get("consent_confirmed") is True and (VOICES / name / "voice.safetensors").exists()

def add_voice(name, owner, sample, is_self=False, confirm=None):
    name = safe_name(name)
    sample = Path(sample)
    if not sample.exists():
        sys.exit(f"Sample not found: {sample}")
    if not owner.strip():
        sys.exit("Owner name is required.")
    if confirm is None:
        who = "my own voice" if is_self else f"the voice of {owner}"
        print(f"Consent check: this sample is {who}.")
        print("The owner of the voice agreed to have it cloned. Type YES to confirm: ", end="")
        confirm = input().strip()
    if confirm != "YES":
        sys.exit("No consent confirmed. Voice not added.")
    from pocket_tts import export_model_state
    ok, msg = cloning_status()
    if not ok:
        sys.exit(msg)
    d = VOICES / name
    d.mkdir(parents=True, exist_ok=True)
    m = model()
    try:
        state = m.get_state_for_audio_prompt(str(normalize_sample(sample)))
        export_model_state(state, str(d / "voice.safetensors"))
    except Exception as e:
        import shutil; shutil.rmtree(d, ignore_errors=True)
        sys.exit("Could not clone this sample: %s\nIf it mentions downloading weights: create a free Hugging Face account, "
                 "accept the terms at https://huggingface.co/kyutai/pocket-tts, then run: hf auth login" % str(e)[:300])
    (d / "consent.json").write_text(json.dumps({
        "name": name, "owner": owner, "is_self": is_self,
        "consent_confirmed": True,
        "recorded_at": datetime.datetime.now().isoformat(timespec="seconds"),
        "sample_file": sample.name,
        "sample_seconds": round(LAST_SAMPLE_SECONDS[0], 1),
    }, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Voice '{name}' added.")

def list_voices():
    rows = []
    if VOICES.exists():
        for d in sorted(VOICES.iterdir()):
            if d.is_dir():
                ok = consent_ok(d.name)
                owner = ""
                try: owner = json.loads((d / "consent.json").read_text(encoding="utf-8")).get("owner", "")
                except Exception: pass
                rows.append((d.name, owner, ok))
    return rows

def chunks(text, limit=400):
    sents = re.split(r"(?<=[.!?])\s+", text.strip())
    cur = ""
    for s in sents:
        if len(cur) + len(s) + 1 > limit and cur:
            yield cur; cur = s
        else:
            cur = (cur + " " + s).strip()
    if cur: yield cur

def synth(voice, text, temp=None, steps=None):
    voice = safe_name(voice)
    if not consent_ok(voice):
        raise PermissionError(f"Voice '{voice}' has no valid consent record. Refusing.")
    import torch
    m = model()
    if temp is not None:
        m.temp = float(temp)
    if steps is not None:
        m.sampler_decode_steps = int(steps)
    state = m.get_state_for_audio_prompt(str(VOICES / voice / "voice.safetensors"))
    parts = [m.generate_audio(state, c) for c in chunks(text)]
    return torch.cat(parts), m.sample_rate

def to_int16(x):
    import numpy as np
    x = np.asarray(x)
    if x.dtype == np.int16:
        return x
    if x.dtype.kind == "f":
        return (np.clip(x, -1.0, 1.0) * 32767).astype(np.int16)
    if x.dtype == np.int32:
        return (x >> 16).astype(np.int16)
    if x.dtype == np.uint8:
        return ((x.astype(np.int16) - 128) << 8)
    return x.astype(np.int16)

def save_wav(audio, sr, path):
    import scipy.io.wavfile
    scipy.io.wavfile.write(path if hasattr(path, "write") else str(path), sr, to_int16(audio.numpy()))

LAST_SAMPLE_SECONDS = [0.0]

def prep_sample(data, sr=24000):
    """Trim silence at both ends, remove DC offset, normalize loudness. Reject samples that are too short."""
    import numpy as np
    x = data.astype(np.float32) / 32768.0
    x = x - float(np.mean(x))
    peak = float(np.max(np.abs(x))) if x.size else 0.0
    if peak < 0.01:
        sys.exit("The recording is almost silent. Record again closer to the microphone.")
    fr = int(0.02 * sr)
    n = x.size // fr
    env = np.abs(x[: n * fr]).reshape(n, fr).max(axis=1)
    loud = np.nonzero(env > 0.04 * peak)[0]
    if loud.size:
        x = x[max(0, (loud[0] - 3) * fr): min(x.size, (loud[-1] + 4) * fr)]
    secs = x.size / sr
    LAST_SAMPLE_SECONDS[0] = secs
    if secs < 5:
        sys.exit("The sample is only %.1f seconds of speech. Use 15 to 30 seconds, clear, no music." % secs)
    x = x / float(np.max(np.abs(x))) * 0.9
    return (x * 32767).astype(np.int16)

def normalize_sample(sample):
    """Return a 16-bit PCM mono WAV copy of the sample. Handles m4a, mp3, wav (float32 etc.) and more."""
    import tempfile, wave
    tmp = Path(tempfile.gettempdir()) / ("vc_" + sample.stem + "_pcm16.wav")
    try:
        import av
        import numpy as np
        parts = []
        with av.open(str(sample)) as c:
            rs = av.AudioResampler(format="s16", layout="mono", rate=24000)
            for fr in c.decode(audio=0):
                for o in rs.resample(fr):
                    parts.append(o.to_ndarray().reshape(-1))
            for o in rs.resample(None):
                parts.append(o.to_ndarray().reshape(-1))
        data = prep_sample(np.concatenate(parts).astype(np.int16))
        with wave.open(str(tmp), "wb") as w:
            w.setnchannels(1); w.setsampwidth(2); w.setframerate(24000); w.writeframes(data.tobytes())
        return tmp
    except ImportError:
        sys.exit("Missing package for audio conversion. Run: pip install av")
    except Exception as e:
        if sample.suffix.lower() == ".wav":
            import scipy.io.wavfile
            sr, d = scipy.io.wavfile.read(str(sample))
            scipy.io.wavfile.write(str(tmp), sr, to_int16(d))
            return tmp
        sys.exit("Could not read this audio file: %s" % str(e)[:200])

def speak(voice, text, out=None):
    OUT.mkdir(exist_ok=True)
    t = time.time()
    audio, sr = synth(voice, text)
    out = Path(out) if out else OUT / f"{voice}_{datetime.datetime.now():%Y%m%d_%H%M%S}.wav"
    save_wav(audio, sr, out)
    secs = audio.shape[-1] / sr
    print(f"Saved {out} ({secs:.1f}s audio in {time.time()-t:.1f}s)")
    return out

PAGE = r"""<!doctype html><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1">
<title>VoiceClone</title>
<style>
body{font-family:Segoe UI,Arial,sans-serif;max-width:760px;margin:24px auto;padding:0 14px;color:#222}
h1{font-size:26px}h2{font-size:18px;margin-top:0}
.card{border:1px solid #ccd;border-radius:10px;padding:16px;margin:16px 0;background:#fafbff}
label{display:block;margin:10px 0 4px;font-weight:600}
input[type=text],select,textarea{width:100%;padding:8px;font-size:16px;box-sizing:border-box}
textarea{height:150px}
button{padding:10px 18px;font-size:16px;border:0;border-radius:8px;background:#2b59ff;color:#fff;cursor:pointer;margin:8px 8px 0 0}
button.alt{background:#555}button:disabled{background:#999}
.msg{margin-top:10px;font-weight:600}.err{color:#b00020}.ok{color:#0a7d2c}
.consent{background:#fff7e0;border:1px solid #e6c200;padding:10px;border-radius:8px;margin-top:12px}
</style>
<h1>VoiceClone</h1>
<p>Clone a voice from a short recording, then type English text and get audio. Runs only on this computer.</p>
<div id=status class=msg>Checking cloning engine... (the first time can take a minute)</div>

<div class=card><h2>1. Add a voice</h2>
<label>Whose voice is it? (name)</label><input type=text id=owner placeholder="e.g. Raafat Khalil">
<label>Voice sample: 15 to 30 seconds of natural English speech, quiet room, mic close, no music. m4a, wav or mp3:</label>
<input type=file id=file accept="audio/*,.m4a,.mp3,.wav">
<div>or <button class=alt id=rec type=button>Record with microphone</button><span id=recst></span></div>
<audio id=recplay controls style="display:none;margin-top:8px"></audio>
<div class=consent><label style="font-weight:400"><input type=checkbox id=consent> I confirm this is my own voice, or the owner of this voice agreed to have it cloned.</label></div>
<button id=add>Save voice</button><div id=addmsg class=msg></div></div>

<div class=card><h2>2. Make speech</h2>
<label>Voice</label><select id=voice></select>
<label>Match to the sample: <span id=tv>0.3</span> (low = steadier, high = more varied)</label>
<input type=range id=temp min=0.1 max=0.9 step=0.1 value=0.3 oninput="tv.textContent=this.value">
<label>Quality: <span id=sv>2</span> (1 = fast, 4 = best, slower)</label>
<input type=range id=steps min=1 max=4 step=1 value=2 oninput="sv.textContent=this.value">
<label>English text</label><textarea id=text placeholder="Type or paste your English text here..."></textarea>
<button id=gen>Generate</button><button id=del class=alt>Delete this voice</button><div id=genmsg class=msg></div>
<audio id=out controls style="display:none;margin-top:10px;width:100%"></audio>
<div><a id=dl style="display:none" download="voice.wav">Download WAV</a></div></div>

<script>
const $=id=>document.getElementById(id);
let recBlob=null,mr=null,chunks=[];
async function loadVoices(){const r=await fetch('/api/voices');const v=await r.json();
 $('voice').innerHTML=v.map(x=>`<option value="${x.name}">${x.owner}</option>`).join('')||'<option value="">(no voices yet, add one above)</option>';}
$('rec').onclick=async()=>{
 if(mr&&mr.state=='recording'){mr.stop();return}
 try{const st=await navigator.mediaDevices.getUserMedia({audio:true});chunks=[];mr=new MediaRecorder(st);
  mr.ondataavailable=e=>chunks.push(e.data);
  mr.onstop=()=>{st.getTracks().forEach(t=>t.stop());recBlob=new Blob(chunks,{type:mr.mimeType});
   $('recplay').src=URL.createObjectURL(recBlob);$('recplay').style.display='block';$('rec').textContent='Record again';$('recst').textContent=' Recorded. Press Save voice.';};
  mr.start();$('rec').textContent='Stop recording';$('recst').textContent=' Recording... speak clearly for 15 to 30 seconds';
 }catch(e){$('recst').textContent=' Microphone not available: '+e.message}};
$('add').onclick=async()=>{
 const m=$('addmsg');m.className='msg';
 if(!$('owner').value.trim()){m.className='msg err';m.textContent='Type the name of the voice owner.';return}
 const f=$('file').files[0];if(!f&&!recBlob){m.className='msg err';m.textContent='Choose a file or record a sample.';return}
 if(!$('consent').checked){m.className='msg err';m.textContent='You must tick the consent box.';return}
 const fd=new FormData();fd.append('owner',$('owner').value.trim());fd.append('consent','yes');
 if(f)fd.append('file',f);else fd.append('file',recBlob,'recording.webm');
 $('add').disabled=true;m.textContent='Working... the first time can take a few minutes.';
 try{const r=await fetch('/api/add',{method:'POST',body:fd});const j=await r.json();
  if(!r.ok)throw new Error(j.error||'failed');m.className='msg ok';m.textContent='Saved voice: '+j.owner+' ('+j.seconds+' s of speech used). Now generate a test sentence below.';await loadVoices();$('voice').value=j.name;
 }catch(e){m.className='msg err';m.textContent=e.message}$('add').disabled=false};
$('gen').onclick=async()=>{
 const m=$('genmsg');m.className='msg';if(!$('voice').value){m.className='msg err';m.textContent='Add a voice first.';return}
 if(!$('text').value.trim()){m.className='msg err';m.textContent='Type some text.';return}
 $('gen').disabled=true;m.textContent='Generating... please wait.';
 try{const r=await fetch('/api/speak',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({voice:$('voice').value,text:$('text').value,temp:+$('temp').value,steps:+$('steps').value})});
  if(!r.ok){const j=await r.json();throw new Error(j.error||'failed')}
  const b=await r.blob(),u=URL.createObjectURL(b);$('out').src=u;$('out').style.display='block';$('out').play();$('dl').href=u;$('dl').style.display='inline';
  m.className='msg ok';m.textContent='Done.';
 }catch(e){m.className='msg err';m.textContent=e.message}$('gen').disabled=false};
$('del').onclick=async()=>{const v=$('voice').value;if(!v||!confirm('Delete this voice?'))return;
 await fetch('/api/delete',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({voice:v})});loadVoices()};
(async()=>{try{const j=await (await fetch('/api/status')).json();$('status').className='msg '+(j.ok?'ok':'err');$('status').textContent=j.message}catch(e){}})();
loadVoices();
</script>"""

def make_app():
    import threading
    from fastapi import FastAPI, File, Form, UploadFile
    from fastapi.responses import HTMLResponse, JSONResponse, Response
    app = FastAPI()
    lock = threading.Lock()
    UP = HOME / "uploads"

    @app.get("/", response_class=HTMLResponse)
    def index():
        return PAGE

    @app.get("/api/status")
    def status():
        ok, msg = cloning_status()
        return {"ok": ok, "message": msg}

    @app.post("/api/delete")
    def delete(body: dict):
        import shutil
        n = safe_name(str(body.get("voice", "")))
        if (VOICES / n).exists():
            shutil.rmtree(VOICES / n)
        return {"ok": True}

    @app.get("/api/voices")
    def voices():
        out = []
        for n, o, ok in list_voices():
            if ok:
                out.append({"name": n, "owner": o})
        return out

    @app.post("/api/add")
    def add(owner: str = Form(""), consent: str = Form(""), file: UploadFile = File(...)):
        owner = owner.strip()
        if not owner:
            return JSONResponse({"error": "Owner name is required."}, status_code=400)
        if consent != "yes":
            return JSONResponse({"error": "Consent is required. Voice not added."}, status_code=400)
        base = re.sub(r"[^A-Za-z0-9_-]+", "-", owner).strip("-")[:30] or "voice"
        name, i = base, 2
        while (VOICES / name).exists():
            name = f"{base}-{i}"; i += 1
        UP.mkdir(exist_ok=True)
        ext = Path(file.filename or "x.wav").suffix.lower() or ".wav"
        dest = UP / f"{name}{ext}"
        dest.write_bytes(file.file.read())
        try:
            with lock:
                add_voice(name, owner, dest, False, "YES")
        except SystemExit as e:
            return JSONResponse({"error": str(e)}, status_code=400)
        except Exception as e:
            return JSONResponse({"error": str(e)[:300]}, status_code=400)
        return {"name": name, "owner": owner, "seconds": round(LAST_SAMPLE_SECONDS[0], 1)}

    @app.post("/api/speak")
    def speak_api(body: dict):
        try:
            with lock:
                audio, sr = synth(str(body.get("voice", "")), str(body.get("text", "")), body.get("temp"), body.get("steps"))
            buf = io.BytesIO(); save_wav(audio, sr, buf)
            OUT.mkdir(exist_ok=True)
            (OUT / f"{body.get('voice')}_{datetime.datetime.now():%Y%m%d_%H%M%S}.wav").write_bytes(buf.getvalue())
            return Response(buf.getvalue(), media_type="audio/wav")
        except PermissionError as e:
            return JSONResponse({"error": str(e)}, status_code=403)
        except SystemExit as e:
            return JSONResponse({"error": str(e)}, status_code=400)
        except Exception as e:
            return JSONResponse({"error": str(e)[:300]}, status_code=500)
    return app

def serve(port=8765):
    import threading, webbrowser, uvicorn
    threading.Thread(target=lambda: model(), daemon=True).start()
    threading.Timer(2.5, lambda: webbrowser.open(f"http://localhost:{port}")).start()
    print(f"VoiceClone is running at http://localhost:{port}  (close this window to stop it)")
    uvicorn.run(make_app(), host="127.0.0.1", port=port, log_level="warning")

def shortcut():
    """Create VoiceClone.bat on the Desktop that starts the app and opens the browser."""
    import ctypes
    buf = ctypes.create_unicode_buffer(260)
    ctypes.windll.shell32.SHGetFolderPathW(None, 0x10, None, 0, buf)
    desk = Path(buf.value)
    py = Path(sys.executable)
    bat = desk / "VoiceClone.bat"
    bat.write_text(f'@echo off\r\ncd /d "{HOME}"\r\n"{py}" voiceclone.py serve\r\npause\r\n', encoding="ascii")
    print("Created", bat)

def selftest():
    """Full test with no recording needed: makes a sample with a built-in voice, clones it, speaks with the clone."""
    import scipy.io.wavfile
    m = model()
    print("1/3 making a sample with a built-in voice (alba)...")
    st = m.get_state_for_audio_prompt("alba")
    a = m.generate_audio(st, "This is a short sample recording that the cloning test will use. It is only here to check that everything works.")
    save_wav(a, m.sample_rate, "demo_sample.wav")
    print("2/3 cloning it (consent: built-in demo voice, no real person)...")
    add_voice("demo", "Built-in demo voice (alba)", "demo_sample.wav", False, "YES")
    print("3/3 speaking with the cloned voice...")
    speak("demo", "Hello Raafat. This is the first test of your voice cloning tool. It works on your own computer, with no graphics card.")
    print("DONE. Open the output folder in C:\\VoiceClone and play the wav file.")

if __name__ == "__main__":
    p = argparse.ArgumentParser(); sub = p.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("add"); a.add_argument("--name", required=True); a.add_argument("--owner", required=True)
    a.add_argument("--sample", required=True); a.add_argument("--self", dest="is_self", action="store_true")
    a.add_argument("--yes", action="store_true", help="skip prompt (only if the owner already agreed)")
    sub.add_parser("list")
    s = sub.add_parser("speak"); s.add_argument("--voice", required=True); s.add_argument("--text")
    s.add_argument("--file"); s.add_argument("--out")
    sub.add_parser("serve")
    sub.add_parser("selftest"); sub.add_parser("shortcut")
    r = p.parse_args()
    if r.cmd == "add": add_voice(r.name, r.owner, r.sample, r.is_self, "YES" if r.yes else None)
    elif r.cmd == "list":
        for n, o, ok in list_voices(): print(n, "|", o, "|", "consent OK" if ok else "NO CONSENT")
    elif r.cmd == "speak":
        t = Path(r.file).read_text(encoding="utf-8") if r.file else r.text
        if not t: sys.exit("Give --text or --file")
        try: speak(r.voice, t, r.out)
        except PermissionError as e: sys.exit(str(e))
    elif r.cmd == "selftest": selftest()
    elif r.cmd == "shortcut": shortcut()
    else: serve()
