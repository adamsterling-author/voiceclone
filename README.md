# VoiceClone

A small local text-to-speech tool that clones a voice from a short recording, then reads English text aloud in that voice. It runs entirely on your own computer: no account, no cloud service, no graphics card.

The engine is [Kyutai Pocket TTS](https://huggingface.co/kyutai/pocket-tts), an open-source model of about 100 million parameters that runs on a CPU. The whole tool is one Python file, `voiceclone.py`, plus a small web page it serves locally.

## What it does

- **Add a voice** from 15 to 30 seconds of speech: upload a file (wav, mp3, m4a) or record straight from your microphone in the browser.
- **Speak** any English text in a saved voice and get a WAV file you can play or download.
- **Two sliders** when generating: *Match to the sample* (lower is steadier, higher is more varied) and *Quality* (1 is fastest, 4 is best but slower).
- **Voices stay on your PC**, in the `voices` folder next to the script. Nothing is uploaded anywhere.
- **Consent is built in.** Every voice needs a recorded consent confirmation before it can be saved, and speech is refused for any voice without one. The point is simple: clone your own voice, or someone's whose permission you actually have.

## What it does not do

- **English only.** The model is English. Other languages will not come out right.
- **No GPU use.** It runs on the CPU, so it is not as fast or as polished as a commercial cloud voice service.
- **No cloud sync, no accounts, no telemetry.** It is a local script.

## What you need

- Windows 10 or 11 (macOS and Linux work too, the commands are just slightly different).
- Python 3.10 or newer.
- About 2 GB of free disk space for the packages and the model.
- A free Hugging Face account. The voice-cloning part of the model is gated, so you accept its terms once and log in once. This is the only sign-up involved.
- A microphone, or an existing recording of the voice.

## Setup on Windows, step by step

1. **Install Python.** Go to [python.org/downloads](https://www.python.org/downloads/) and run the installer. On the first screen, tick **"Add python.exe to PATH"**, then click **Install Now**.

2. **Download this project.** On this page click the green **Code** button, then **Download ZIP**. Right-click the downloaded ZIP and choose **Extract All**, and extract it to `C:\VoiceClone`.

3. **Open a command window in that folder.** Open the `C:\VoiceClone` folder, click once in the address bar at the top, type `cmd` and press Enter. A black window opens, already pointed at the folder.

4. **Create a private Python environment.** Type this and press Enter:

   ```
   python -m venv venv
   ```

5. **Activate it.** Type:

   ```
   venv\Scripts\activate
   ```

   The line starts with `(venv)` when it worked. You will do this again each time you open a new command window.

6. **Install the packages.** Type:

   ```
   pip install -r requirements.txt
   ```

   This takes a few minutes. It downloads PyTorch and the other libraries, which is most of the 2 GB.

7. **Unlock the model once.** Create a free account at [huggingface.co](https://huggingface.co), open [huggingface.co/kyutai/pocket-tts](https://huggingface.co/kyutai/pocket-tts) and accept the terms. Then, in the same command window, type:

   ```
   hf auth login
   ```

   and paste a token from [huggingface.co/settings/tokens](https://huggingface.co/settings/tokens). You only do this once; the model is then cached on your PC.

8. **Start the tool.**

   ```
   python voiceclone.py serve
   ```

   Your browser opens at `http://localhost:8765`. Leave the black window open while you use the tool; closing it stops the tool. The very first run downloads the model, which can take a few minutes.

9. **Add a voice.** In the page: type the owner's name, choose a recording or press **Record with microphone**, tick the consent box, and press **Save voice**. Speak naturally for 15 to 30 seconds in a quiet room, close to the microphone, with no music.

10. **Make speech.** Pick the voice, type English text, press **Generate**. The audio plays in the page and **Download WAV** saves it.

Optional: `python voiceclone.py shortcut` puts a `VoiceClone.bat` on your Desktop that starts the tool and opens the page, so later you can skip the command window.

## Command line

The web page covers everything, but there are commands too:

```
python voiceclone.py add --name raafat --owner "Raafat Khalil" --sample my.wav --self
python voiceclone.py list
python voiceclone.py speak --voice raafat --file chapter1.txt
python voiceclone.py speak --voice raafat --text "Hello there." --out hello.wav
python voiceclone.py serve
python voiceclone.py selftest
python voiceclone.py shortcut
```

- `add` asks you to type `YES` to confirm the voice owner agreed. `--self` marks it as your own voice.
- `list` shows every saved voice and whether it has a valid consent record.
- `selftest` checks the whole chain without a microphone: it generates a sample with the model's built-in demo voice, clones it, and speaks with the clone.
- `shortcut` creates the Desktop launcher (Windows only).

## Where things are stored

| Path | What |
| --- | --- |
| `voices/<name>/voice.safetensors` | The cloned voice |
| `voices/<name>/consent.json` | Owner name, consent confirmation, date, sample length |
| `output/` | Generated WAV files |
| `uploads/` | Recordings you added through the web page |

## Troubleshooting

- **"Voice cloning weights are NOT available on this PC"** means step 7 is not done, or the login expired. Run `hf auth login` again and restart the tool.
- **"The sample is only X seconds of speech"** means the recording was too short after trimming silence. Record 15 to 30 seconds of continuous speech.
- **"The recording is almost silent"** means the microphone was too far away or muted.
- **"Missing package for audio conversion"** means run `pip install av` in the activated environment.
- **A page that will not load** usually means the black command window was closed. Start it again with `python voiceclone.py serve`.
- **It is slow.** Expected on a CPU. Quality 1 and shorter text are faster.

## License

The code in this repository is MIT licensed, see [LICENSE](LICENSE). The Pocket TTS model and its weights belong to Kyutai and are covered by their own license and terms on Hugging Face, which you accept in step 7. Clone a voice only when you have the owner's permission.
