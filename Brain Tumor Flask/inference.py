"""Inference for this exact notebook export; never fabricate a prediction."""
from pathlib import Path, PurePosixPath
import io, json, tempfile, threading, zipfile
import numpy as np
from PIL import Image

BASE = Path(__file__).resolve().parent
CLASSES = {"binary": ["no_tumor", "tumor"], "multiclass": ["no_tumor", "glioma", "meningioma", "pituitary"]}
LABELS = {"no_tumor": "No tumor", "tumor": "Tumor", "glioma": "Glioma", "meningioma": "Meningioma", "pituitary": "Pituitary tumor"}
PLOTS = {"learning_curves.png": "Training and validation curves", "confusion_matrices.png": "Confusion matrices", "baseline_vs_proposed.png": "Model comparison", "roc_precision_recall.png": "ROC and precision–recall curves", "feature_pca.png": "Learned features (PCA)", "two_test_images_comparison.png": "Held-out examples"}
MAX_ARTIFACT = 200 * 1024 * 1024

class ArtifactError(Exception):
    pass

class Store:
    def __init__(self, base=BASE):
        self.base = Path(base)

    def read(self, task, filename):
        if task not in CLASSES:
            raise ArtifactError("Unknown classification task.")
        # Normal notebook ZIP or extracted folder; only exact expected names.
        for root in (self.base / "brain_tumor_outputs", self.base / "models", self.base):
            p = root / task / filename
            if p.is_file():
                if p.stat().st_size > MAX_ARTIFACT:
                    raise ArtifactError("Artifact exceeds size limit.")
                return p.read_bytes()
        preferred = self.base / "brain_tumor_outputs.zip"
        zips = [preferred] if preferred.is_file() else sorted(self.base.glob("brain_tumor_outputs*.zip"))
        for p in zips:
            try:
                with zipfile.ZipFile(p) as z:
                    matches = [i for i in z.infolist() if not i.is_dir() and PurePosixPath(i.filename).parts[-2:] == (task, filename)]
                    if len(matches) > 1:
                        raise ArtifactError(f"Duplicate {task}/{filename} in model ZIP.")
                    if matches:
                        if matches[0].file_size > MAX_ARTIFACT:
                            raise ArtifactError("Artifact exceeds size limit.")
                        return z.read(matches[0])  # no archive extraction
            except (zipfile.BadZipFile, OSError) as e:
                raise ArtifactError(f"Cannot read model ZIP: {e}") from e
        raise FileNotFoundError(f"{task}/{filename} not found. Place brain_tumor_outputs.zip next to app.py.")

    def metadata(self, task):
        data = json.loads(self.read(task, "metadata.json"))
        if data.get("project") != "brain_tumor" or data.get("task") != task:
            raise ArtifactError("Wrong project or classification task in model metadata.")
        if data.get("classes") != CLASSES[task] or json.loads(self.read(task, "class_names.json")) != CLASSES[task]:
            raise ArtifactError("Model class order does not match the trained notebook.")
        if data.get("input_shape") != [1, 224, 224, 3] or data.get("input_dtype") != "float32" or data.get("input_range") != [0,255]:
            raise ArtifactError("Model input metadata does not match training.")
        return data

    def status(self, task):
        try:
            self.metadata(task)
            # Metadata check is not an inference smoke test.
            for name in ("model.keras", "model.h5", "model.tflite"):
                try:
                    self.read(task, name)
                    return True, "Artifacts found"
                except FileNotFoundError:
                    continue
            return False, "Model file missing"
        except Exception as e:
            return False, str(e)

def scores(raw, task):
    values = np.asarray(raw, dtype=np.float64).reshape(-1)
    expected = 1 if task == "binary" else len(CLASSES[task])
    if len(values) != expected or not np.isfinite(values).all() or (values < -1e-5).any() or (values > 1+1e-5).any():
        raise ArtifactError("Unexpected model output. Check whether the correct trained ZIP was used.")
    values = np.clip(values, 0, 1)
    if task == "binary":
        values = np.array([1-values[0], values[0]])
    elif not np.isclose(values.sum(), 1, atol=1e-3):
        raise ArtifactError("Multiclass output is not a valid probability vector.")
    return [{"key": key, "label": LABELS[key], "score": float(v)*100} for key,v in zip(CLASSES[task], values)]

def tensor_image(tf, data):
    # Matches notebook read_image: decode RGB, float32 0..255, letterbox 224x224
    x = tf.io.decode_image(data, channels=3, expand_animations=False)
    x.set_shape([None,None,3])
    return tf.image.resize_with_pad(tf.cast(x,tf.float32),224,224,antialias=True)[None]

def preview(data):
    with Image.open(io.BytesIO(data)) as im:
        if im.format not in ("JPEG","PNG","BMP"):
            raise ValueError("Upload a JPG, JPEG, PNG or BMP MRI slice.")
        if im.width * im.height > 16_000_000:
            raise ValueError("Image dimensions are too large.")
        im = im.convert("RGB")
        im.thumbnail((1000,1000))
        b = io.BytesIO()
        im.save(b,format="PNG")
        return b.getvalue()

class Engine:
    def __init__(self, store=None):
        self.store = store or Store()
        self.models = {}
        self.lock = threading.RLock()
        self.tf = None

    def tensorflow(self):
        if self.tf is None:
            try:
                import tensorflow as tf
                self.tf = tf
            except Exception as e:
                raise ArtifactError("TensorFlow could not load. Install requirements.txt in a supported Python environment. If Windows Application Control blocks native DLLs, use another permitted computer or get administrator help.") from e
        return self.tf

    def model(self, task):
        if task in self.models:
            return self.models[task]
        self.store.metadata(task)
        tf = self.tensorflow()
        problems = []
        for name in ("model.keras", "model.h5", "model.tflite"):
            try:
                data = self.store.read(task, name)
                if name == "model.tflite":
                    try:
                        from ai_edge_litert.interpreter import Interpreter
                    except ImportError:
                        Interpreter = tf.lite.Interpreter
                    model = Interpreter(model_content=data, num_threads=2)
                    model.allocate_tensors()
                    ins, outs = model.get_input_details(), model.get_output_details()
                    if len(ins)!=1 or len(outs)!=1 or list(ins[0]["shape"]) != [1,224,224,3] or ins[0]["dtype"] != np.float32 or outs[0]["dtype"] != np.float32:
                        raise ArtifactError("Unexpected TFLite tensor metadata.")
                else:
                    with tempfile.TemporaryDirectory() as d:
                        path=Path(d)/name
                        path.write_bytes(data)
                        model=tf.keras.models.load_model(path,compile=False)
                    if tuple(model.input_shape[1:]) != (224,224,3):
                        raise ArtifactError("Unexpected Keras input shape.")
                self.models[task]=(name,model)
                return name,model
            except Exception as e:
                problems.append(f"{name}: {type(e).__name__}: {str(e)[:250]}")
        raise ArtifactError("Could not load model. " + " | ".join(problems))

    def predict(self, data, heatmap=True):
        with self.lock:
            tf=self.tensorflow()
            x=tensor_image(tf,data)
            report={}
            errors={}
            attention=None
            attention_note=None
            for task in ("binary","multiclass"):
                try:
                    name,model=self.model(task)
                    if name=="model.tflite":
                        inp=model.get_input_details()[0]
                        model.set_tensor(inp["index"],x.numpy())
                        model.invoke()
                        raw=model.get_tensor(model.get_output_details()[0]["index"])
                    else:
                        raw=model(x,training=False).numpy()
                    probs=scores(raw,task)
                    top=max(probs,key=lambda a:a["score"])
                    report[task]={"top":top,"scores":probs,"backend":name}
                    if task=="multiclass" and heatmap:
                        if name=="model.tflite":
                            attention_note="Grad-CAM requires the Keras model; unavailable with this TFLite fallback."
                        else:
                            try:
                                attention=self.gradcam(model,x,CLASSES[task].index(top["key"]))
                                if attention is None:
                                    attention_note="No informative positive Grad-CAM signal for this image."
                            except Exception:
                                attention_note="Grad-CAM could not be generated for this model/image."
                except Exception as e:
                    errors[task]=str(e)
            return report, errors, attention, attention_note

    def gradcam(self,model,x,index):
        # Same target feature layer used in the notebook.
        tf=self.tf
        probe=tf.keras.Model(model.input,[model.get_layer("feature_maps").output,model.output])
        with tf.GradientTape() as tape:
            feature,p=probe(x,training=False)
            score=p[:,index]
        grads=tape.gradient(score,feature)
        if grads is None:
            return None
        weights=tf.reduce_mean(grads,axis=(1,2),keepdims=True)
        heat=tf.nn.relu(tf.reduce_sum(feature*weights,axis=-1,keepdims=True))
        peak=float(tf.reduce_max(heat).numpy())
        if not np.isfinite(peak) or peak<=1e-8:
            return None
        heat=tf.image.resize(heat/peak,(224,224))[0,:,:,0].numpy()
        if not np.isfinite(heat).all():
            return None
        base=np.clip(x.numpy()[0],0,255)
        alpha=(heat*0.5)[...,None]
        # Warm attention highlight; not a segmentation or lesion boundary.
        color=np.stack([np.full_like(heat,255),255*(1-heat),np.zeros_like(heat)],axis=-1)
        overlay=np.clip((1-alpha)*base+alpha*color,0,255).astype("uint8")
        out=io.BytesIO()
        Image.fromarray(overlay).save(out,format="PNG")
        return out.getvalue()
