import os
import gc
import glob
import typer
import torch
from flask import Flask, request
from typing import Optional
from monaka.predictor import EnsemblePredictor, LemmaPredictor, RESC_DIR, Encoder, Decoder, get_dic_dir, get_model_dir, DIC_DIR_ENV, MODEL_DIR_ENV

app = Flask(__name__)
app.config['DEVICE'] = 'cpu'
app.config['MODEL_DIR'] = get_model_dir()
app.config['DIC_DIR'] = get_dic_dir()

cmd = typer.Typer()
MODELS = dict()

@app.route("/")
def index():
    return "hello"

@app.route("/model/<modelname>/dic/<dicname>/parse", methods=['POST'])
def parse2json(modelname, dicname):
    if modelname in MODELS:
        model = MODELS[modelname]
    else:
        model_dir = os.path.join(app.config['MODEL_DIR'], modelname)
        if not os.path.isdir(model_dir): # 従来の置き場
            model_dir = os.path.join(RESC_DIR, modelname)
        if os.path.exists(os.path.join(model_dir, "config.json")):
            model_dir = [model_dir]
        else:
            model_dir = glob.glob(os.path.join(model_dir, "*"))
        model = EnsemblePredictor(model_dirs=model_dir, device=app.config['DEVICE'])
        MODELS[modelname] = model

    sentence = request.json.get("sentence", [''])
    if isinstance(sentence, str):
        sentence = [sentence]

    dicname = dicname.replace("--", "/")
    out = model.predict(sentence, suw_tokenizer='mecab', suw_tokenizer_option={"dic": dicname, "dic_path": app.config['DIC_DIR']}, device=app.config['DEVICE'], batch_size=1, use_predicted_pos=False, encoder_name=request.json.get("output_format", 'jsonl'),
        node_format=request.json.get("node_format", '%m\t%f[9]\t%f[6]\t%f[7]\t%F-[0,1,2,3]\t%f[4]\t%f[5]\t%f[13]\t%f[27]\t%f[28]\n'), 
        unk_format=request.json.get("unk_format", '%m\t%m\t%m\t%m\tUNK\t%f[4]\t%f[5]\t\n'), 
        eos_format=request.json.get("eos_format", 'EOS\n'), 
        bos_format=request.json.get("bos_format", '')
    )
    gc.collect()
    torch.cuda.empty_cache()
    return out
    
@cmd.command()
def run(device: str=-1,
        model_dir: Optional[str] = typer.Option(None, envvar=MODEL_DIR_ENV, help="解析モデル置き場。未指定時は ~/.cache/monaka"),
        dic_dir: Optional[str] = typer.Option(None, envvar=DIC_DIR_ENV, help="UniDic 辞書置き場。未指定時は ~/.cache/monaka"),
        port: int=5000):
    app.config['DEVICE'] = device

    app.config['MODEL_DIR'] = get_model_dir(model_dir)
    app.config['DIC_DIR'] = get_dic_dir(dic_dir)

    app.run(port=port)

if __name__ == '__main__':
    app()