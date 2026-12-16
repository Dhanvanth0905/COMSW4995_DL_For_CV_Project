# Beyond the Face
### Vision-Anchored Detection of Cross-Modal Emotional Incongruence

**COMS W4995 — Deep Learning for Computer Vision — Fall 2026**

| Member | UNI | Responsibilities|
|---|---|---|
| Aditya Baruah | abb2237 | DeepFace emotion extraction across all MELD splits and checks on frames where no face is found; audio and text pipeline (wav2vec2, Whisper, DistilRoBERTa); MAS features; MLP fusion model, baselines and ablations; Gradio interface. |
| Sahasra Kokkula | sk5652 | Frame sampling and largest-face selection with OpenCV/ffmpeg; mapping DeepFace labels to MELD's emotion classes; incongruence labels and annotation study (Cohen's kappa); mock-interview recordings and out-of-domain evaluation. |
| Dhanvanth Reddy Yerramreddy | dy2530 | Preparing face frames as image input for Qwen2-VL's vision encoder; QLoRA fine-tuning of Qwen2-VL-7B and its zero-shot baseline; analysis of the face channel's contribution; LangChain pipeline and coach (GPT-4o, ElevenLabs); end-to-end demo integration; final report and demo video. |

---

## Overview

People express emotion through three channels at once: the face, the voice and the words. When one channel disagrees with the others, listeners sense that something is off, often without being able to say why. Multimodal emotion-recognition systems usually fuse these channels into a single label and treat any disagreement as noise.

**Beyond the Face makes that disagreement the target.** For each video clip we extract a 7-class emotion distribution from the face (DeepFace on sampled frames), the voice (wav2vec2) and the transcript (Whisper + DistilRoBERTa). Before any fusion, we compute a **Modal Agreement Score (MAS)** for every pair of channels. A classifier then decides whether the clip is **congruent** or **incongruent** and names the most conflicting pair. When it flags a clip, GPT-4o writes a short coaching tip and ElevenLabs reads it aloud.

We compare two classifiers trained on incongruence labels we built on top of MELD:
- **Model 1:** a small MLP over a 24-dimensional feature vector, which runs in real time on a laptop CPU.
- **Model 2:** Qwen2-VL-7B-Instruct fine-tuned with QLoRA.

---

## Results

Held-out MELD test split (2,615 clips; 67.6% incongruent):

| Model | F1 | Precision | Recall | AUROC |
|---|---|---|---|---|
| B1 — VADER text sentiment only | 0.3038 | 0.7164 | 0.1928 | — |
| B2 — Voice only (wav2vec2) | 0.8055 | 1.0000 | 0.6744 | — |
| B4 — Majority class (always "incongruent") | 0.8070 | — | — | — |
| **Model 1 — MLP fusion (24-d)** | **0.8997** | 0.8733 | 0.9276 | 0.9291 |
| **Model 2 — Qwen2-VL-7B + QLoRA** | **0.9935** | 0.9927 | 0.9943 | 0.9895 |

Source files: [results/baseline_results.json](results/baseline_results.json), [results/mlp_results.json](results/mlp_results.json), [results/cidf_results.json](results/cidf_results.json), [results/ablation_results.json](results/ablation_results.json).

**Label validation:** Cohen's κ = **0.82** (182 of 200 clips agree) on a balanced 200-clip sample ([results/kappa_result.json](results/kappa_result.json), [results/kappa_labeled.csv](results/kappa_labeled.csv)). One rater's labels match the automatic rule on all 200 clips, so this κ is best read as agreement between the labelling rule and one independent rater.

**Out-of-domain check (a real mock-interview video, not from MELD):**

| | Face | Voice | Text | Dominant conflict | Score |
|---|---|---|---|---|---|
| MLP (local demo, re-run Dec 2026) | neutral | sad | joy | face ↔ voice | 0.998 (high) |
| QLoRA (Colab demo) | neutral | sad | joy | face ↔ voice | 0.591 (moderate) |

Both models flag the clip as incongruent and name the same pair. The coaching message correctly named the face–voice mismatch.

---

## Research questions

**RQ1 — Which channel alone is the strongest signal?**
The face. Training the same MLP on one channel at a time gives: face F1 = 0.822, voice 0.814, text 0.796. Pairs score 0.814–0.838, and all three channels together score 0.900. Only the face clearly beats the majority-class baseline (0.807) on its own, which supports anchoring the comparison on the visual channel.

**RQ2 — Does a fine-tuned VLM beat simpler approaches?**
Yes on MELD: QLoRA reaches F1 = 0.9935 against 0.8997 for the MLP and 0.807 for the best rule-based baseline. Caveats:
- The QLoRA prompt contains the same top-1 labels, confidences and MAS values that define the label, so a large part of this gain is the model learning the labelling rule.
- The zero-shot Qwen2-VL baseline from the proposal was not run (see [Scope and limitations](#scope-and-limitations)).

**RQ3 — Does computing MAS before fusion help?**
Not measurably. Two separate runs give opposite signs: in the modality ablation, all three channels score F1 0.9003 without MAS and 0.8937 with it; in the dedicated MAS ablation, 0.8958 versus 0.9012 (+0.0055). Both differences are within run-to-run noise. As the proposal anticipated, MAS's main value is interpretability: the lowest-MAS pair tells the coach *which* channels disagree.

**RQ4 — Does the coach name the correct conflicting pair?**
Yes on the out-of-domain interview video: both models and the generated coaching identified the face–voice conflict. This is one clip; a multi-clip study across all conflict types is future work.

Performance by conflict type (MLP, test split): multi-conflict F1 0.982, face–text 0.952, face–voice 0.947, voice–text 0.935. Congruent clips are classified correctly 71.9% of the time.

---

## How it works

```
video ──► ffmpeg ──┬──► frames (1 fps) ──► DeepFace ────────────► face vector  (7)
                   └──► audio (16 kHz) ──┬► wav2vec2 ─────────────► voice vector (7)
                                         └► Whisper ─► DistilRoBERTa ► text vector  (7)
                                                                          │
                     MAS(face,voice), MAS(face,text), MAS(voice,text) ◄───┘  (3)
                                          │
                          24-d feature vector ─► MLP  or  Qwen2-VL-7B + QLoRA
                                          │
                     incongruence score + lowest-MAS pair ─► GPT-4o tip ─► ElevenLabs audio
```

**Modal Agreement Score.** For each pair of channels, MAS is the cosine similarity of their emotion vectors:

```
MAS(A, B) = (p_A · p_B) / (‖p_A‖ ‖p_B‖)
```

A score near 1 means the two channels agree; near 0 means they disagree.

**24-dimensional feature vector.** Emotion order throughout: anger, disgust, fear, joy, neutral, sadness, surprise.

| Index | Feature | Source |
|---|---|---|
| 0–6 | Face emotion probabilities | DeepFace, averaged over frames, mapped to MELD classes |
| 7–13 | Voice emotion probabilities | wav2vec2 (IEMOCAP, 4 classes; disgust, fear and surprise are always 0) |
| 14–20 | Text emotion probabilities | j-hartmann/emotion-english-distilroberta-base |
| 21–23 | MAS face–voice, face–text, voice–text | cosine similarity |

**Incongruence labels.** MELD has no incongruence labels, so we built them. A clip is *incongruent* if any two channels predict different top-1 emotions **and** both have confidence ≥ 0.60. Split sizes:

| Split | Clips | Incongruent | Congruent |
|---|---|---|---|
| Train | 9,988 | 6,799 (68.1%) | 3,189 (31.9%) |
| Dev | 1,112 | 751 (67.5%) | 361 (32.5%) |
| Test | 2,615 | 1,769 (67.6%) | 846 (32.4%) |

**Model 1 — MLP fusion.** `Linear(24→128) → BatchNorm → ReLU → Dropout(0.3) → Linear(128→64) → BatchNorm → ReLU → Dropout(0.3) → Linear(64→1)`. It uses BCEWithLogitsLoss, AdamW (lr 1e-3, weight decay 1e-4) and cosine annealing. Early stopping (patience 10) uses dev-set F1. Inputs are standardised with a StandardScaler fitted on the train split.

**Model 2 — Qwen2-VL-7B + QLoRA.** The base model is loaded in 4-bit (Unsloth), and LoRA adapters (r = 16, α = 32, dropout 0.05) are trained on all attention and MLP projections. That is 40.4M trainable parameters, 0.80% of the total. Training ran for 3 epochs with effective batch size 16, lr 2e-4 (cosine) and 8-bit AdamW, taking 0.76 h on one A100. Each training example is a text instruction listing the three top-1 emotions with confidences, the transcript and the three MAS values. The target answer is `INCONGRUENT`/`CONGRUENT` plus the conflicting pairs.

**Pipeline.** Five LangChain agents — face, voice, text, fusion (CIDF) and coach — chained with LCEL. A `RunnableBranch` runs the coach only when the score is ≥ 0.5 ([app/pipeline.py](app/pipeline.py)). The Gradio demo ([app/app.py](app/app.py)) shows per-channel emotions, MAS scores, the incongruence score, the dominant conflict and the spoken tip.

---

## Repository structure

```
.
├── agents/                        The five agents used by the demo and pipeline
│   ├── preprocess.py              ffmpeg audio + 1 fps frame extraction, energy-based pause detection
│   ├── face_agent.py              DeepFace per-frame emotion + GPT-4o analysis of pause frames
│   ├── voice_agent.py             Whisper transcription + SpeechBrain wav2vec2 (IEMOCAP) vocal emotion
│   ├── text_agent.py              DistilRoBERTa emotion + VADER sentiment
│   ├── cidf_agent.py              MAS + 24-d features + MLP inference (CPU)
│   ├── cidf_agent_qlora.py        MAS + Qwen2-VL-7B QLoRA inference (GPU)
│   └── coach_agent.py             GPT-4o coaching message + ElevenLabs speech
├── app/
│   ├── app.py                     Gradio demo — MLP version (runs locally on CPU)
│   ├── app_qlora.py               Gradio demo — QLoRA version (runs inside the Colab notebook)
│   └── pipeline.py                LangChain LCEL pipeline (command line)
├── pipeline/
│   ├── extract_clips.py           MELD: frames, 16 kHz audio and Whisper transcripts per clip
│   └── label_construction.py      MELD: per-channel emotions, MAS and incongruence labels
├── models/
│   ├── mlp_fusion.py              MLP definition, training and inference
│   ├── mlp_fusion.pt              Trained MLP weights
│   └── scaler.pkl                 StandardScaler fitted on the MELD train split
├── eval/ablations.py              Modality and MAS ablations
├── data/sample_labels.csv         200-clip sample of the 13,715-clip label set
├── results/                       All reported metrics, kappa study and annotations
├── tests/                         40 unit and integration tests
├── Training_Pipeline.ipynb        Colab: labelling, kappa, MLP, baselines, QLoRA training, ablations
├── QLoRA_Inference_Demo.ipynb     Colab: end-to-end QLoRA demo with Gradio
├── requirements.txt               Local environment (pinned, verified)
└── requirements_colab.txt         Colab A100 environment
```

`audio/`, `frames/` and `outputs/` are working folders the demo writes into; their contents are not tracked.

---

## Quick start — local demo (MLP, CPU)

**What you need:**
- Python 3.11. Python 3.12 and 3.13 break SpeechBrain.
- conda.
- ffmpeg.
- An OpenAI API key and an ElevenLabs API key.
- A short `.mp4` of one person speaking English with their face visible (30 s – 2 min works well). You can also record one in the app with the webcam button.

The first run downloads about 2–4 GB of models (Whisper, wav2vec2, DistilRoBERTa, DeepFace).

**1. Install ffmpeg**

```powershell
winget install Gyan.FFmpeg      # Windows — then open a new terminal
```
```bash
brew install ffmpeg             # macOS
```

**2. Create the environment**

```bash
conda create -n beyondtheface python=3.11 -y
conda activate beyondtheface
pip install -r requirements.txt
```

On Windows, if `conda activate` does nothing in PowerShell, run `conda init powershell` once and reopen the terminal. Check that the prompt shows `(beyondtheface)` before continuing.

**3. Add your API keys** in a file named `.env` in the project root:

```
OPENAI_API_KEY=your_openai_key
ELEVENLABS_API_KEY=your_elevenlabs_key
```

**4. Launch the demo** from the project root:

```powershell
# Windows PowerShell
$env:PYTHONPATH = "agents"; $env:PYTHONUTF8 = "1"
python app/app.py
```
```bash
# macOS / Linux
PYTHONPATH=agents python app/app.py
```

Open http://127.0.0.1:7860, upload a video and click **Analyze**. The analysis takes about 1–3 minutes on a CPU, and each analysis costs a few cents in API calls. Intermediate results are written to `audio/*_results.json`, and the coaching text and audio to `outputs/`. Clear `frames/` between videos, because frames from a previous, longer video are otherwise included.

**Command-line pipeline** (expects the video at `./interview.mp4`):

```bash
python app/pipeline.py      # with PYTHONPATH=agents set as above
```

---

## Tests

From the project root:

```bash
python -m pytest tests -v
```

All 40 tests pass. They cover the MAS computation, emotion-vector construction, the labelling rule at and around the 0.60 threshold, the MLP's shapes and output range, the 24-d feature vector, and result-file structure.

---

## QLoRA demo on Google Colab

The QLoRA model needs a CUDA GPU with about 40 GB of memory (Colab A100).

**Data to place in Google Drive at `MyDrive/BeyondTheFace/`:**

| File | What it is |
|---|---|
| `preprocess.py`, `face_agent.py`, `voice_agent.py`, `text_agent.py`, `cidf_agent.py`, `cidf_agent_qlora.py`, `coach_agent.py` | Copied from `agents/` |
| `app_qlora.py` | Copied from `app/` |
| `qlora_adapter_final.zip` | The QLoRA adapter (161 MB), [download here](https://drive.google.com/drive/folders/1JLhHuWVh3LPHUokiTn5uq6mkzb4lnpTO?usp=sharing). Zip it so that `adapter_config.json` and `adapter_model.safetensors` are at the top level of the zip. |
| `mlp_checkpoint.zip` | `models/mlp_fusion.pt` and `models/scaler.pkl`, at the top level of the zip |
| `interview.mp4` | The video to analyse |

**Steps:**
1. Open [QLoRA_Inference_Demo.ipynb](QLoRA_Inference_Demo.ipynb) in Colab and set Runtime → Change runtime type → **A100 GPU**.
2. Add `OPENAI_API_KEY` and `ELEVENLABS_API_KEY` under Colab **Secrets** (🔑) and enable notebook access.
3. Run all cells in order. Loading the base model takes 3–5 minutes. The final cell prints a public Gradio link.

To load the adapter in your own code:

```python
from peft import PeftModel
from transformers import Qwen2VLForConditionalGeneration, AutoTokenizer, BitsAndBytesConfig
import torch

bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.bfloat16,
                         bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True)
base = Qwen2VLForConditionalGeneration.from_pretrained(
    "Qwen/Qwen2-VL-7B-Instruct", quantization_config=bnb, device_map="auto")
tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen2-VL-7B-Instruct")
model = PeftModel.from_pretrained(base, "qlora_adapter_final/").eval()
```

---

## Reproducing training from scratch

You only need this to rebuild the labels and models. The trained MLP and all metrics are already in this repository.

| Step | Hardware | Time |
|---|---|---|
| Clip extraction (13,715 clips) | A100 | ~8 h |
| Label construction | A100 | ~8 h |
| MLP training | CPU or GPU | < 5 min |
| QLoRA fine-tuning (3 epochs) | A100 | ~45 min |
| QLoRA evaluation on the test split | A100 | ~2 h |

1. **Download MELD** (about 11 GB) from [affective-meld.github.io](https://affective-meld.github.io/): get `MELD.Raw.tar.gz` and extract it so that `train_splits/`, `dev_splits_complete/` and `output_repeated_splits_test/` sit in one folder (`/path/to/meld_raw`).
2. **Extract frames, audio and transcripts.** This step is resume-safe and requires CUDA.
   ```bash
   python pipeline/extract_clips.py --meld_raw /path/to/meld_raw --meld_proc /path/to/meld_processed --split all
   ```
3. **Build incongruence labels.** Requires CUDA and writes `all_labels.csv`.
   ```bash
   python pipeline/label_construction.py --meld_proc /path/to/meld_processed --labels_dir /path/to/labels
   ```
4. **Train the MLP and run the ablations.** Use a new output folder, because the defaults (`models/` and `results/`) overwrite the shipped checkpoint and results.
   ```bash
   python models/mlp_fusion.py --train --labels_csv /path/to/labels/all_labels.csv --output_dir runs/models
   python eval/ablations.py --labels_csv /path/to/labels/all_labels.csv --results_dir runs/results
   ```
   As a quick sanity check without MELD, both scripts also run on `data/sample_labels.csv`, which has 200 clips, so the metrics will be much lower.
5. **QLoRA fine-tuning, baselines and the kappa study** are in [Training_Pipeline.ipynb](Training_Pipeline.ipynb). That notebook expects its data under `MyDrive/BeyondTheFace/` on Google Drive.

---

## Scope and limitations

**Differences from the proposal:**
- **Qwen2-VL input.** The proposal planned to feed sampled face frames through Qwen2-VL's image encoder. The trained adapter instead receives a **text-only** prompt (top-1 emotions, confidences, transcript and MAS values). Passing frames to the vision encoder is the main next step for making the VLM genuinely vision-anchored.
- **Zero-shot baseline.** The zero-shot Qwen2-VL-7B baseline was not run.
- **Class weighting.** The MLP is trained with an unweighted BCE loss, not the class-weighted loss described in the proposal.
- **Out-of-domain test.** It uses one mock-interview video rather than a set of recordings.

**Known issues and caveats:**
- **Labels depend on the inputs.** The incongruence label is a deterministic function of the per-channel top-1 emotions and confidences, and both models see those features. High scores therefore partly reflect how well each model recovers the labelling rule, not human-perceived incongruence.
- **QLoRA demo prompt.** The prompt in `agents/cidf_agent_qlora.py` (full emotion vectors, JSON answer) differs from the training format (top-1 labels, `INCONGRUENT`/`CONGRUENT` answer). This likely explains its more conservative 0.59 score on the interview video.
- **Two different voice models.** Training labels used `superb/wav2vec2-base-superb-er`, while the demo uses `speechbrain/emotion-recognition-wav2vec2-IEMOCAP`. Both are IEMOCAP 4-class models, but their outputs are not identical.
- **Voice vector label order.** `agents/voice_agent.py` names the SpeechBrain outputs as `neutral, happy, sad, angry`, but the model's order is `neu, ang, hap, sad`. The displayed dominant voice label is correct, but the voice probability vector passed to MAS and the MLP has its angry, happy and sad entries shuffled. The interview result above was produced with this behaviour.
- **Congruent clips.** With a 68/32 class split, the MLP is right on 71.9% of congruent test clips versus 92.8% of incongruent ones.
- **Scripted data.** MELD is scripted TV dialogue (*Friends*) and often has more than one face in a frame, so results on real conversations may differ.

---

## Troubleshooting

| Problem | Fix |
|---|---|
| `ModuleNotFoundError: preprocess` | Run from the project root with `PYTHONPATH=agents`. |
| `TypeError ... ctypes.CDLL` in `whisper.py` | The wrong Python is running (a different `whisper` package). Activate the conda environment, or call its `python.exe` directly. |
| `No module named 'k2'` / lazy-import error from SpeechBrain | Use `speechbrain==1.1.2` (1.1.0 has a Windows path bug). |
| DeepFace `tf_keras ... image_data_format` | Use `tensorflow==2.19.0` and `tf-keras==2.19.0` together. |
| `UnicodeEncodeError` on Windows | Set `PYTHONUTF8=1`. |
| `ffmpeg` not found | Install ffmpeg and open a new terminal. |
| scikit-learn warning when loading the scaler | Use `scikit-learn==1.6.1`. |
| SpeechBrain GPU tensor error in Colab | The notebook patches `voice_agent.py` to use `.detach().cpu().numpy()`. |
| Gradio port busy when relaunching in Colab | Run `gr.close_all()` and wait a few seconds before relaunching. |

---

## Citation

```
Baruah, A., Kokkula, S., and Yerramreddy, D. R. (2026).
Beyond the Face: Vision-Anchored Detection of Cross-Modal Emotional Incongruence.
COMS W4995 Deep Learning for Computer Vision, Fall 2026.
```

```bibtex
@misc{baruah2026beyondtheface,
  author = {Baruah, Aditya and Kokkula, Sahasra and Yerramreddy, Dhanvanth Reddy},
  title  = {Beyond the Face: Vision-Anchored Detection of Cross-Modal Emotional Incongruence},
  note   = {COMS W4995 Deep Learning for Computer Vision},
  year   = {2026}
}
```

---

## References

- Poria, S., et al. (2019). MELD: A Multimodal Multi-Party Dataset for Emotion Recognition in Conversations. *ACL 2019*.
- Serengil, S. I., & Ozpinar, A. (2021). HyperExtended LightFace: A Facial Attribute Analysis Framework (DeepFace). *ICEET 2021*.
- Wang, P., et al. (2024). Qwen2-VL: Enhancing Vision-Language Model's Perception of the World at Any Resolution. *arXiv:2409.12191*.
- Dettmers, T., et al. (2023). QLoRA: Efficient Finetuning of Quantized LLMs. *NeurIPS 2023*.
- Hu, E. J., et al. (2022). LoRA: Low-Rank Adaptation of Large Language Models. *ICLR 2022*.
- Baevski, A., et al. (2020). wav2vec 2.0: A Framework for Self-Supervised Learning of Speech Representations. *NeurIPS 2020*.
- Radford, A., et al. (2023). Robust Speech Recognition via Large-Scale Weak Supervision (Whisper). *ICML 2023*.
- Hartmann, J. (2022). Emotion English DistilRoBERTa-base. Hugging Face.
- Cohen, J. (1960). A Coefficient of Agreement for Nominal Scales. *Educational and Psychological Measurement*, 20(1).
