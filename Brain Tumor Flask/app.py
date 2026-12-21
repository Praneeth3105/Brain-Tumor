from flask import Flask, render_template, request, send_file, abort
from inference import Store, Engine, PLOTS, CLASSES, LABELS, preview
import base64, io, json
from functools import lru_cache

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"]=12*1024*1024
store=Store()
engine=Engine(store)
# Measured values recovered from the uploaded trained notebook, not estimates.
NOTEBOOK_METRICS={
    "binary":{"baseline":{"accuracy":.945535,"balanced_accuracy":.956921,"macro_f1":.931781},"proposed":{"accuracy":.945535,"balanced_accuracy":.959399,"macro_f1":.932070}},
    "multiclass":{"baseline":{"accuracy":.795440,"balanced_accuracy":.793058,"macro_f1":.785950},"proposed":{"accuracy":.863838,"balanced_accuracy":.861942,"macro_f1":.858383}}
}

def context():
    statuses={}
    metrics={}
    sources={}
    available={}
    for task in CLASSES:
        statuses[task]=store.status(task)
        try:
            m=json.loads(store.read(task,"metrics.json"))
            for variant in ("baseline","proposed"):
                for key in ("accuracy","balanced_accuracy","macro_f1"):
                    if not 0<=float(m[variant][key])<=1: raise ValueError("Invalid metric")
            metrics[task]=m
            sources[task]="Model archive evaluation"
        except Exception:
            metrics[task]=NOTEBOOK_METRICS[task]
            sources[task]="Uploaded notebook evaluation"
        available[task]=[]
        for name in PLOTS:
            try:
                store.read(task,name)
                available[task].append(name)
            except Exception:
                pass
    return dict(statuses=statuses,metrics=metrics,sources=sources,available=available,plots=PLOTS,labels=LABELS)

def encode(data):
    return "data:image/png;base64,"+base64.b64encode(data).decode("ascii") if data else None

@app.route("/",methods=["GET","POST"])
def home():
    result={}
    errors={}
    image_src=None
    attention_src=None
    attention_note=None
    error=None
    if request.method=="POST":
        file=request.files.get("image")
        if file is None or not file.filename:
            error="Select an MRI image first."
        else:
            try:
                data=file.read()
                image_src=encode(preview(data))
                result,errors,attention,attention_note=engine.predict(data,heatmap=True)
                attention_src=encode(attention)
            except Exception as e:
                error=f"Analysis could not be completed: {e}"
    return render_template("index.html",**context(),result=result,errors=errors,image_src=image_src,attention_src=attention_src,attention_note=attention_note,error=error)

@app.get("/plots/<task>/<name>")
def plot(task,name):
    if task not in CLASSES or name not in PLOTS:
        abort(404)
    try:
        data=store.read(task,name)
        if not data.startswith(b"\x89PNG\r\n\x1a\n"):
            abort(404)
    except Exception:
        abort(404)
    return send_file(io.BytesIO(data),mimetype="image/png")

@app.errorhandler(413)
def too_large(e):
    return render_template("index.html",**context(),error="Upload is too large. Choose an image under 12 MB.",result={},errors={},image_src=None,attention_src=None,attention_note=None),413

if __name__=="__main__":
    # Local-only by default; do not expose an unvalidated medical classifier publicly.
    app.run(host="127.0.0.1",port=5000,debug=False)
