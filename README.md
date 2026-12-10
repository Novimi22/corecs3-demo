# CORECS3 system demo

A web demo of the four deepfake detectors from our thesis and paper, *Cross-Domain Deepfake Detection on Human Portraits: Extending GAN-trained Dual Stream Spatial-Frequency Networks to Diffusion Model Forgeries* (Cabrera, Dayo, Macandog, Menor and Alarcon, University of Santo Tomas, College of Information and Computing Sciences). You pick a test input or upload a photo or video, and the demo runs it through all four models and shows every step: frames, face crop, landmarks, both streams, DAID, and the REAL or FAKE decision. It also shows the Chapter IV results.

## Links

| What | Where |
|---|---|
| Training and evaluation code (the demo runs this code) | https://github.com/mejhee/dual-stream-deepfake-detection-corecs3 |
| FaceForensics++ (training data and Test Set A) | https://github.com/ondyari/FaceForensics |
| DiffusionFace (Test Set B: the Real and ADM subsets of part 1) | https://github.com/Rapisurazurite/DiffFace and https://doi.org/10.5281/zenodo.10865300 |

The models build on Liao et al.'s Deepfake Forensics Adapter (https://github.com/Liao330/DFA), Cheng et al.'s DAID (https://github.com/iLearn-Lab/NeurIPS25-DAID), OpenAI's CLIP ViT-L/14 (https://github.com/openai/CLIP) and the 81-point Dlib landmark model (https://github.com/codeniko/shape_predictor_81_face_landmarks).

## What is not in this repository, and why

| Not included | Why | How to get it |
|---|---|---|
| The four trained models (`model1_baseline.pth` … `model4_full_learnable.pth`) | Kept by the team | Available from the authors on request (open an issue in this repository) |
| Test inputs and evaluation batches (face crops from FaceForensics++ and DiffusionFace) | The FaceForensics++ terms do not allow sharing the data | Request FaceForensics++ from its authors and download DiffusionFace from the links above |
| Our own photos and videos | Privacy | Not shared |
| CLIP ViT-L/14 weights | Public, but large | Downloaded automatically by the training code on first use |
| `shape_predictor_81_face_landmarks.dat` | Public | Download it from the landmark model link above |

Without the trained models and the test inputs (the `bundle` folder below), the demo cannot score anything.

## Run it on your own computer (Windows, NVIDIA GPU)

1. **Get this repository.** Click **Code → Download ZIP** and unzip it, for example to `C:\corecs3-demo`.
2. **Get the training code.** Download the training and evaluation code (link above) into a folder named `thesis` inside the demo folder, so you have `C:\corecs3-demo\thesis\src`.
3. **Add the bundle.** Put a folder named `bundle` in the demo folder with `weights\` (the four trained models), `samples\` and `batches\` (the test inputs), `clip_weights\` (CLIP ViT-L/14) and `shape_predictor_81_face_landmarks.dat`. See the table above for where each part comes from.
4. **Install Python 3.12 and the packages.** In PowerShell, from the demo folder:
   ```
   py -3.12 -m venv .venv
   .venv\Scripts\pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu126
   .venv\Scripts\pip install -r requirements.txt
   .venv\Scripts\pip install facenet-pytorch --no-deps
   ```
   Install CUDA PyTorch first, so pip does not replace it with a CPU build.
5. **Start the demo.** Double-click `run_demo.bat`. Chrome opens http://localhost:7860 after about 8 seconds. Keep the black window open; closing it stops the demo.

---

# Team guide: running the demo on the HPC

The demo runs our four trained models live on the HPC's GPU. You can pick a test input or upload a new photo or video, then watch it go through the whole system: frames, face crop, landmarks, both streams, DAID, and the final REAL or FAKE decision.

Everything below happens **on the HPC**. Connect to it with **Chrome Remote Desktop**.

---

## Where everything is (on the HPC)

| What | Where |
|---|---|
| The demo | `C:\corecs3-demo` |
| Start button | `C:\corecs3-demo\run_demo_hpc.bat` |
| Models, test inputs and recorded scores | `C:\corecs3-demo\bundle` (don't edit) |
| Our thesis code and Python environment | `C:\corecs3-dual-stream` (the demo only reads from it) |
| Uploaded files | `C:\corecs3-demo\uploads` |
| Our own extra photos and videos (originals) | `C:\corecs3-demo\own_inputs` (never on GitHub) |
| Inputs not in the list, ready to upload | `C:\corecs3-demo\sample test sets` (never on GitHub) |

---

## HPC 1. Before you start: restart the HPC if needed

The HPC's GPU uses a free licence that stops working about 24 hours after a restart. If nobody has restarted it today:

1. Click **Start**, then the power button, then **Restart**.
2. Wait 2–3 minutes, then reconnect with Chrome Remote Desktop.

**On defense day, always restart it in the morning.**

---

## HPC 2. Start the demo

1. Open **File Explorer** and go to `C:\corecs3-demo`.
2. Double-click **`run_demo_hpc.bat`**.
3. A **black window** opens. **Minimize it. Don't close it.** That window *is* the demo; closing it stops everything.
4. Chrome opens the demo at **http://localhost:7860** after about 8 seconds.
5. Wait until the chip at the top right says **"Live · NVIDIA L4-24Q"**. It shows "Loading models 1/4…" for about a minute first.

---

## HPC 3. Use the demo

| Screen | What to do |
|---|---|
| **Detect** | Pick an input on the left, or upload one, then click **Run the four models**. Each card shows that model's fake probability (0 = real, 1 = fake; 0.50 or higher = FAKE). |
| **Inside the system** | After running an input, pick a model (1–4) to see every step for that input. |
| **Batch test** | Click **Run all inputs**. It runs the test inputs in the list (the six, plus any test input uploaded from the folder). Each model's card should say **"6 of 6 match the recorded test results"** (more if you uploaded test inputs). |
| **Results (Chapter IV)** | The Chapter IV results as reported in the manuscript: performance table, AUC-ROC bars, confusion matrices, threshold tests, model comparison and error analysis. |

**"✓ Matches the recorded test result"** means the live score is the same as the score that model gave that input in our Chapter IV evaluation. Uploads have no recorded result, so they say "New input: no recorded test result".

### Uploading a photo or video
- **Photos:** JPG, JPEG, PNG, WEBP or BMP. **Videos:** MP4, MOV, AVI or MKV. Up to **200 MB**.
- Any video length works. The system always analyses 10 evenly spaced frames. Keep demo clips under about 30 seconds so results come back quickly.
- Only the **largest face** in each frame is analysed.
- iPhone HEIC photos are rejected. iPhone videos may need *Settings → Camera → Formats → Most Compatible*.
- Our tested upload files and their true answers are in the **Demo uploads** Drive folder and the **Demo Upload References** sheet (team Drive). Download the ones you need to the HPC's Desktop before presenting.
- Use photos of people who have given their permission, or generated faces. Don't use strangers or public figures.

### Inputs not in the list: the "sample test sets" folder
The list shows six test inputs: **X10, S3, S7, S8, H6, H9**. Every other input is a file in `C:\corecs3-demo\sample test sets`:

| Subfolder | Files |
|---|---|
| Sample Inputs | S1, S2, S4, S5, S6 |
| Difficult Inputs | H1–H5, H7, H8, H10 |
| More inputs | X1–X9 |
| Outside our datasets | A1 … D5 (our own photos and videos) |

Only if the panel asks for more: click **+ Upload** and choose a file from the folder. It appears under **Your uploads** with its usual code and title (for example **H2 · Real video**), and the four models score it live.
- A **test input** file (S, H, X) is recognized by its fingerprint and run exactly as in the evaluation (its test-set frames, inside its evaluation batch), so its scores show **✓ Matches the recorded test result**. Photos are the test image itself; videos are an MP4 of the video's 10 evaluated face crops.
- A file from **Outside our datasets** goes through face detection, cropping and landmarks like any new upload, and keeps its code and title (for example **A1 · Real person, selfie**).

To make the folder (once, or after changing `own_inputs`): close the demo, then in PowerShell:
```
cd C:\corecs3-demo
$env:DEMO_THESIS="C:\corecs3-dual-stream"
C:\corecs3-dual-stream\venv\Scripts\python.exe tools\make_sample_folder.py
```
To prove that uploading every file gives the recorded results (about 10 minutes, demo closed):
```
$env:DEMO_GPU_MODELS="4"
C:\corecs3-dual-stream\venv\Scripts\python.exe -u tools\check_sample_folder.py
```
The last line should read **ALL UPLOADED TEST INPUTS MATCH THE RECORDED TEST RESULTS.**

Use photos of people who have given their permission, or generated faces only. Never commit these files to GitHub.

---

## HPC 4. Stop the demo

Close the **black window** with its **X**. If Windows asks "Terminate batch job?", type `Y` and press Enter.

### Clear old uploads (before presenting)
The "Your uploads" list starts empty every time the demo starts. To also free the disk space, delete the folder `C:\corecs3-demo\uploads` while the demo is **stopped**.

---

## HPC 5. If something goes wrong

| What you see | What to do |
|---|---|
| **"Failed to fetch"** everywhere | The black window was closed. Double-click `run_demo_hpc.bat` again. |
| Chip stays on **"Loading models…"**, or says **"models did not load"** | The GPU licence has probably expired. Restart the HPC (HPC step 1), then start the demo again. |
| The page looks old after an update | Click the page and press **Ctrl + F5**. |
| A red message under the upload box | Read it. Usually the format is wrong, the file is too big, or no face was found. |
| A card says **"Saved run shown: the live run failed"** | The GPU had a problem, so the demo showed the checked saved result instead. Restart the demo; if it keeps happening, restart the HPC. |

**Check the GPU** in PowerShell:
```
cd C:\corecs3-dual-stream
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\venv\Scripts\Activate.ps1
python -c "import torch; x = torch.ones(3).cuda(); print('GPU works:', x * 2)"
```
It should print `GPU works: tensor([2., 2., 2.], device='cuda:0')`. If it says "operation not supported", restart the HPC.

---

## HPC 6. Optional: re-check accuracy

This runs every test input through all four models and compares every score with our recorded results. It takes about 5–10 minutes. Close the demo's black window first, then run in PowerShell:
```
cd C:\corecs3-dual-stream
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\venv\Scripts\Activate.ps1
$env:DEMO_THESIS="C:\corecs3-dual-stream"
$env:DEMO_GPU_MODELS="4"
cd C:\corecs3-demo
python -u tools\prerun.py
```
The last line should read **ALL RESULTS MATCH THE RECORDED TEST RESULTS.**

---

## HPC 7. Updating the demo code

The code lives in this GitHub repo. To update one file on the HPC, run this in PowerShell (example for `app/engine.py`):
```
Invoke-WebRequest "https://raw.githubusercontent.com/Novimi22/corecs3-demo/main/app/engine.py?v=1" -OutFile C:\corecs3-demo\app\engine.py
```
Change the `?v=` number each time, so GitHub sends a fresh copy. Restart the demo afterwards.

---

## Rules
- **Never upload the `bundle` folder, videos, images or model weights to GitHub.** The FaceForensics++ terms don't allow sharing them. They stay on the team Drive (`corecs3-demo-bundle.zip`).
- Don't change anything in `C:\corecs3-dual-stream`. The demo only reads from it.

---

## Defense-day checklist
- [ ] Restart the HPC in the morning.
- [ ] Delete `C:\corecs3-demo\uploads` (the `sample test sets` folder stays).
- [ ] Start `run_demo_hpc.bat` and wait for **"Live · NVIDIA L4-24Q"**.
- [ ] Run X10 once: the four scores should be 0.0932 · 0.0244 · 0.0321 · 0.0299, each with ✓.
- [ ] Check that `C:\corecs3-demo\sample test sets` has its four subfolders.
- [ ] Keep the black window minimized, not closed.
