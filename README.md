# PolicyGuardAI: multimodal hate detection

Detects hateful content in **text, images / memes, audio and video**, gives a
hate score for each modality, and one combined score. Everything runs locally
on a CPU.

## Quick start (web page)

1. Double-click **`run_api.bat`** in the project folder.
   (Or, in a PowerShell terminal opened in the project folder, run
   `venv311\Scripts\python -m uvicorn api.app:app --port 8000`.)
2. Your browser opens **http://127.0.0.1:8000**. Type text and/or drop an
   image, audio file or video, then press **Analyze**.
3. The first request loads the models, so it takes up to a minute. Later ones
   take a few seconds (videos take longer).

Interactive API docs: **http://127.0.0.1:8000/docs**.

### Calling the API from code

`POST /analyze` takes a form with any of `text`, `image`, `audio`, `video`:

```powershell
curl.exe -X POST http://127.0.0.1:8000/analyze -F "text=some sentence"
curl.exe -X POST http://127.0.0.1:8000/analyze -F "image=@data/samples/hateful_meme_sample.png"
curl.exe -X POST http://127.0.0.1:8000/analyze -F "video=@data/samples/test_video.mp4"
```

The answer has `modalities` (a hate probability and label per modality) and
`combined` (the overall verdict).

## How it works

| Input | What happens |
|---|---|
| Text | 0.7 x HateXplain TF-IDF model + 0.3 x max(Toxic-BERT identity-hate, threat) (`text_hate/`) |
| Image | CLIP image encoder, then a logistic-regression classifier; words in the image are read with OCR (RapidOCR) |
| Meme (image + text) | Fusion network over both CLIP vectors and their element-wise product, an ensemble of 5 |
| Audio | Fine-tuned wav2vec2-base (AudioHate-DB) plus pitch, energy, spectral centroid and tempo |
| Video | Split into the audio track (audio model + Whisper speech-to-text) and sampled frames (image model + OCR); frames are paired with their on-screen text for the meme model |

**Combined score.** Each model gets a reliability weight
`w = test AUROC - 0.5`, so stronger models count more:

```
combined = 0.5 * (weighted mean of the modality scores) + 0.5 * (highest modality score)
```

The max term stops one clearly hateful channel (for example hateful speech
over harmless frames) from being averaged away. Content is flagged when
`combined >= 0.5`. The blend and threshold can be changed in
`policy/policy_config.json` under `"fusion"`.

## Explainable audio moderation

Every audio upload (with "Explain the result" ticked) returns, following the
report's design (`audio/audio_explain.py`):

| Feature from the report | How it is done here |
|---|---|
| Safe / Review / Harmful decision | Thresholds in `policy/policy_config.json` (`decision_tiers`: Review from 0.35, Harmful from 0.50) |
| Policy clause | HATE_001 for hateful speech, THREAT_001 when an English transcript contains a threat |
| SHAP node attributions | Kernel SHAP over ~1 s segments of the clip; a removed segment is replaced by neutral speech (`audio/make_reference.py`), because the model scores silence as hate |
| Temporal reasoning | Segment nodes in time order; for clips over 16 s, a window-by-window timeline with a rising / steady / falling trend |
| Acoustic features (pitch, energy, spectral centroid, tempo) | A gradient-boosting "manner" model on these features (AudioHate-DB test: 80.1% accuracy, AUROC 0.890), explained with SHAP and compared with typical hate / non-hate clips (`audio/acoustic_model.py`) |
| Whisper transcript | Transcribed in English and scored by the text model; shown as a "Speech (transcript)" score |
| Content Composition Graph | Segment nodes with temporal edges, plus acoustic and transcript nodes with co-occurrence edges |
| Human-readable explanation | One-paragraph summary of all the above |
| Speech check | Whisper's no-speech probability; silence, noise or music is sent to Review instead of being called hate |

Speed on this laptop: about 15 s per clip with explanations, about 7 s without.

## Results

Final numbers (threshold 0.5). Memes are scored on the labeled Hateful Memes
dev set, because the test set has no labels. Full details are in
`data/memes/overall_results.json`.

| Modality | Test data | Accuracy | AUROC | F1 |
|---|---|---|---|---|
| Text (API model: HateXplain + Toxic-BERT) | HateXplain test, 1,924 posts | 84.0% | 0.892 | 0.734 |
| Image (CLIP ViT-L/14) | Hateful Memes dev, 500 | 64.6% | 0.701 | 0.637 |
| Meme fusion, text + image (CLIP ViT-L/14) | Hateful Memes dev, 500 | 69.2% | 0.742 | 0.665 |
| Combined score, text + image + meme | Hateful Memes dev, 500 | 69.0% | 0.748 | 0.656 |
| Audio (wav2vec2) | AudioHate-DB test, 453 | 89.4% | 0.957 | 0.895 |

Hateful Memes is a deliberately hard benchmark: captions alone score about
59% and images alone about 65%, and only reading both together gets close
to 70%. (The dataset's authors report trained humans at about 85%.)

## Training it again

```powershell
venv311\Scripts\python memes\extract_features.py      # CLIP vectors (hours on a CPU)
venv311\Scripts\python memes\train_memes.py           # text, image and meme classifiers (minutes)
venv311\Scripts\python experiments\hatexplain\save_text_model.py   # text model (HateXplain, needs data/hatexplain)
venv311\Scripts\python experiments\hatexplain\evaluate_blend.py    # text model test score
venv311\Scripts\python memes\evaluate_overall.py      # summary table, all modalities
venv311\Scripts\python audio\train_audio.py           # audio model (already trained)
```

Datasets (not in git, they live under `data/`):
* Hateful Memes (Facebook AI): `data/raw/data/` with train.jsonl, dev.jsonl, img/
* HateXplain: `data/hatexplain/` (dataset.json, post_id_divisions.json from github.com/hate-alert/HateXplain)
* AudioHate-DB: path set in `audio/audio_common.py`

## Project layout

```
api/        app.py (FastAPI server), scoring.py (loads models, combined score)
audio/      audio model: training, evaluation, inference
text_hate/  English text model used by the API
experiments/hatexplain/  HateXplain training and tests
memes/      image and meme models: features, training, evaluation, inference
video/      video_inference.py (audio track + frames + OCR + speech-to-text)
static/     the upload web page
data/       datasets, trained models, results (not in git)
```

## Limits

* The text and meme models are English only. AudioHate-DB is English speech
  with Bangladeshi accents, so Whisper's transcripts are close but not
  word-perfect.
* Hateful Memes is built to be hard: harmless-looking images and captions
  combine into hateful memes, so single-modality text or image models are
  weak on it by design.
