# NeuroScan — Brain Tumor MRI Classification

A local Flask research dashboard for the **03_Brain_Tumor_Classification Trained.ipynb** notebook. No retraining or Kaggle authentication is required after downloading the trained artifacts.

## 1. Download and configure

In your existing completed Colab notebook, the last cell created:

```
/content/brain_tumor_outputs.zip
```

Run this in a new Colab cell if the ZIP is still in the runtime:

```python
from google.colab import files
files.download("/content/brain_tumor_outputs.zip")
```

If you already downloaded that file, skip the Colab step.

Extract **BrainTumor_Flask.zip**, then copy the original Colab **brain_tumor_outputs.zip** into the extracted project folder next to app.py. Do not unzip the Colab ZIP unless you prefer to.

```text
BrainTumor_Flask/
  app.py
  inference.py
  requirements.txt
  README.md
  static/
  templates/
  tests/
  brain_tumor_outputs.zip   <-- YOUR Colab ZIP, not supplied here
```

The app also accepts a renamed download starting with brain_tumor_outputs (for example a duplicate download) or an extracted folder:
```text
brain_tumor_outputs/
  binary/
    model.keras
    model.h5
    model.tflite
    class_names.json
    metadata.json
    metrics.json
  multiclass/
    model.keras
    model.h5
    model.tflite
    class_names.json
    metadata.json
    metrics.json
```
There are additional evaluation plots and CSV files in the archive. The app reads the plot files without needing to extract the archive. If multiple ZIPs are present, keep only the intended export to avoid ambiguity.

## 2. Run on Windows (PowerShell)

Open the **BrainTumor_Flask** folder in VS Code, then open the integrated terminal. Python 3.11 or 3.12 (64-bit) is recommended. Use a computer that permits TensorFlow's native libraries to load.

```powershell
python --version
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe app.py
```

Open http://127.0.0.1:5000/ in your browser. No virtual-environment activation is required. First-time library installation requires internet, and TensorFlow is a large download. Inference on CPU may take longer on the first prediction.

If Windows Application Control blocks TensorFlow/LiteRT native DLLs, do not bypass security policy; ask the administrator or run on another permitted laptop. If TensorFlow imports but cannot load Keras, the app attempts H5 and then TFLite using the same TensorFlow preprocessing. A TFLite runtime alone does not replace TensorFlow in this app.

### Linux or macOS

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python app.py
```

## 3. Test the application

1. Select a de-identified JPG, JPEG, PNG or BMP brain MRI slice (max 12 MB). For example, use an MRI from the Kaggle Testing folder.
2. Click **Analyse image**.
3. View binary result (Tumor or No tumor), multiclass result (four classes), and each class's model score.
4. View Grad-CAM if a Keras model and usable gradients are available. Warm colors show model attention, not verified anatomical lesion boundaries.
5. Open evaluation figures such as confusion matrices, learning curves, ROC/PR, and comparisons if the original archive contains them.

Use unseen research images when possible. A score on one uploaded image is not accuracy. An MRI from the notebook test set is useful for demonstration but is not an additional independent test.

### Class order and preprocessing

Binary sigmoid: class 0 no_tumor, class 1 tumor. The network returns P(tumor); the app shows both P(tumor) and 1-P(tumor).

Multiclass softmax:
- 0 — no_tumor
- 1 — glioma
- 2 — meningioma
- 3 — pituitary

The model consumes RGB float32 224 × 224 images in the 0–255 range, with aspect-preserving zero padding and TensorFlow antialiasing. MobileNet normalization is inside the original model; no duplicate normalization is applied. The app validates class order and input metadata before loading.

## 4. Measured notebook metrics

These figures come from the completed notebook (not target or simulated accuracy):

| Task | Model | Test accuracy | Balanced accuracy | Macro F1 |
|---|---|---:|---:|---:|
| Binary | Baseline | 94.55% | 95.69% | 93.18% |
| Binary | Proposed | 94.55% | 95.94% | 93.21% |
| Multiclass | Baseline | 79.54% | 79.31% | 78.60% |
| Multiclass | Proposed | 86.38% | 86.19% | 85.84% |

The proposed model improved multiclass accuracy by 6.84 percentage points. Both tasks fell short of 95% test accuracy. The exported models are the proposed fine-tuned models.

| Class | Train | Validation | Test |
|---|---:|---:|---:|
| Glioma | 1142 | 254 | 383 |
| Meningioma | 1054 | 234 | 396 |
| No tumor | 1031 | 226 | 400 |
| Pituitary tumor | 1118 | 240 | 400 |
| **Total** | **4345** | **954** | **1579** |

Source dataset: https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset

The notebook removed exact decoded-pixel duplicates and kept the published test split; patient IDs and near-duplicate provenance are unavailable. Patient-disjoint evaluation cannot be claimed. The notebook verified reloaded Keras, H5, and float32 TFLite inference on smoke-test images. This website uses the same preprocessing and class mapping.

## 5. Troubleshooting

- **Model archive required**: ensure the Colab ZIP is in the same folder as app.py (not beside the outer download ZIP), and contains both task folders with their metadata and class_names.json.
- **Model could not load**: review the displayed error. Make sure requirements were installed using the same interpreter as app.py. Use the original unmodified model ZIP.
- **TensorFlow can't load**: try another permitted laptop if Windows Application Control blocks the DLLs. The website cannot produce real predictions without a working inference runtime.
- **Grad-CAM unavailable**: classification may still work; Grad-CAM requires a compatible Keras model and usable gradients.
- **Wrong directory**: open PowerShell in the folder containing app.py and requirements.txt.
- **Port 5000 busy**: close the other Flask instance or change the port in app.py.

## 6. GitHub

The provided .gitignore excludes local virtual environments and the trained artifact ZIP/folders because downloaded model archives can be large. Add the code to your GitHub repository, and distribute the original model ZIP separately if permitted by the dataset and model licenses. Users must place it beside app.py.

## 7. Scope and verification

Academic research prototype only. No clinical diagnosis, medical recommendations, tumor segmentation, or calibrated clinical risk estimates. The classifier cannot establish that an image is a valid MRI and cannot rule out a tumor. The website processes uploads locally in memory and does not save them, but do not use private identifiable medical images. Do not publicly deploy this local demo as a medical service.

Only the executed notebook was supplied when building this website, not the actual model ZIP. App routing, archive handling, score mapping, input validation, and template rendering can be tested without the weights. Real model inference and Grad-CAM require your downloaded ZIP and successful TensorFlow installation. Run the tests with `python -m unittest discover -s tests`; mocked predictions are used only in tests.
