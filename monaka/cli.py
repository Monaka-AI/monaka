import os

import gc
import csv
import sys
import copy
import urllib.parse
import urllib.error
import typer
import json
import torch
import enum
import urllib
import requests

from pathlib import Path
from typing import List, Optional, Union
from rich.progress import Progress
from prettytable import PrettyTable
from monaka.predictor import Predictor, LemmaPredictor, DepPredictor, EnsemblePredictor, RESC_DIR, Encoder, Decoder
from monaka.predictor import DIC_DIR_ENV, MODEL_DIR_ENV, get_dic_dir, get_model_dir, _is_mecab_dic
from monaka.metric import SpanBasedMetricReporter

app = typer.Typer(pretty_exceptions_show_locals=False)

DIC_DIR_OPTION = typer.Option(None, "--dic-dir", envvar=DIC_DIR_ENV,
                              help="UniDic 辞書置き場。未指定時は環境変数 MONAKA_DIC_DIR、それもなければ ~/.cache/monaka")
MODEL_DIR_OPTION = typer.Option(None, "--model-dir", envvar=MODEL_DIR_ENV,
                                help="解析モデル置き場。未指定時は環境変数 MONAKA_MODEL_DIR、それもなければ ~/.cache/monaka")

class DownloadType(str, enum.Enum):
    UniDic = "unidic"

UNIDIC_URL = "https://clrd.ninjal.ac.jp/unidic_archive/"
UNIDIC_URLS = {
    "gendai": UNIDIC_URL + "2302/unidic-cwj-202302.zip",
    "spoken": UNIDIC_URL + "2302/unidic-csj-202302.zip",
    "novel": UNIDIC_URL + "2308/unidic-novel-v202308.zip",
    "qkana": UNIDIC_URL + "2308/unidic-qkana-v202308.zip",
    "kindai": UNIDIC_URL + "2308/unidic-kindai-bungo-v202308.zip",
    "kinsei": UNIDIC_URL + "2308/unidic-kinsei-edo-v202308.zip",
    "kyogen": UNIDIC_URL + "2308/unidic-chusei-kougo-v202308.zip",
    "wakan": UNIDIC_URL + "2308/unidic-chusei-bungo-v202308.zip",
    "wabun": UNIDIC_URL + "2308/unidic-chuko-v202308.zip",
    "manyo": UNIDIC_URL + "2308/unidic-jodai-v202308.zip",
    "unidic-spoken": UNIDIC_URL + "2302/unidic-csj-202302.zip",
    "65_novel": UNIDIC_URL + "2203/UniDic-202203_65_novel.zip",
    "60b_qkana": UNIDIC_URL + "2203/UniDic-202203_60b_qkana.zip",
    "60a_kindai-bungo": UNIDIC_URL + "2203/UniDic-202203_60a_kindai-bungo.zip",
    "50a_kinsei-bungo": UNIDIC_URL + "2203/UniDic-202203_50a_kinsei-bungo.zip",
    "50c_kinsei-edo": UNIDIC_URL + "2203/UniDic-202203_50c_kinsei-edo.zip",
    "50b_kinsei-kamigata": UNIDIC_URL + "2203/UniDic-202203_50b_kinsei-kamigata.zip",
    "40_chusei-kougo": UNIDIC_URL + "2203/UniDic-202203_40_chusei-kougo.zip",
    "30_chusei-bungo": UNIDIC_URL + "2203/UniDic-202203_30_chusei-bungo.zip",
    "20_chuko": UNIDIC_URL + "2203/UniDic-202203_20_chuko.zip",
    "10_jodai": UNIDIC_URL + "2203/UniDic-202203_10_jodai.zip",
    "70_waka": UNIDIC_URL + "2308/unidic-waka-v202308.zip",
    "80_kansai_hougen": UNIDIC_URL + "2308/unidic-kansai-v202308.zip"
}
MODEL_URL = "https://chamame.ninjal.ac.jp/chamame-monaka/"
MODEL_URLS = {
    "all_in_one": MODEL_URL + "all_in_one.zip"
}

# GitHub 上の学習済みモデル置き場 (Git LFS で tar.gz を管理)
GITHUB_MODEL_REPO = "Monaka-AI/datastore"
GITHUB_MODEL_BRANCH = "main"
GITHUB_MODEL_API = f"https://api.github.com/repos/{GITHUB_MODEL_REPO}/contents/?ref={GITHUB_MODEL_BRANCH}"
GITHUB_MODEL_MEDIA = f"https://media.githubusercontent.com/media/{GITHUB_MODEL_REPO}/{GITHUB_MODEL_BRANCH}/"
GITHUB_MODEL_SUFFIX = ".tar.gz"
# 複数アーカイブからなるアンサンブル用モデル群
GITHUB_MODEL_GROUPS = {
    "bccwj_core_bigbird": ["bccwj_core_bigbird_cv0", "bccwj_core_bigbird_cv1", "bccwj_core_bigbird_cv2"],
}
BCPEXPORT_LIST = [
    "corpusName(S)",
"file(S)",
"start(S)",
"end(S)",
"boundary(S)",
"orthToken(S)",
"pronToken(S)",
"reading(S)",
"lemma(S)",
"originalText(S)",
"pos(S)",
"sysCType(S)",
"cForm(S)",
"apply(S)",
"additionalInfo(S)",
"lid(S)",
"meaning(S)",
"UpdUser(S)",
"UpdDate(S)",
"order(S)",
"note(S)",
"open(S)",
"close(S)",
"wType(S)",
"fix(S)",
"variable(S)",
"formBase(S)",
"lemmaID(S)",
"usage(S)",
"sentenceId(S)",
"s_memo(S)",
"origChar(S)",
"pSampleID(S)",
"pStart(S)",
"orthBase(S)",
"file(L)",
"l_orthToken(L)",
"l_pos(L)",
"l_cType(L)",
"l_cForm(L)",
"l_reading(L)",
"l_lemma(L)",
"luw(L)",
"memo(L)",
"UpdUser(L)",
"UpdDate(L)",
"l_start(L)",
"l_end(L)",
"bunsetsu1(L)",
"bunsetsu2(L)",
"corpusName(L)",
"diffSuw(L)",
"l_lemmaNew(L)",
"l_readingNew(L)",
"l_orthBase(L)",
"l_formBase(L)",
"l_pronToken(L)",
"l_wType(L)",
"l_originalText(L)",
"complex(L)",
"l_meaning(L)",
"l_kanaToken(L)",
"l_formOrthBase(L)",
"l_origChar(L)",
"note(L)",
"pSampleID(L)",
"pStart(L)",
"rn"
]

SUW_LIST = [
    "file(S)",
    "start(S)",
    "end(S)",
    "boundary(S)",
    "orthToken(S)",
    "reading(S)",
    "lemma(S)",
    "meaning(S)",
    "pos(S)",
    "sysCType(S)",
    "cForm(S)",
    "usage(S)",
    "pronToken(S)",
    "pronBase(S)",
    "kana(S)",
    "kanaBase(S)",
    "form(S)",
    "formBase(S)",
    "formOrthBase(S)",
    "formOrth(S)",
    "orthBase(S)",
    "wType(S)",
    "charEncloserOpen(S)",
    "charEncloserClose(S)",
    "originalText(S)"
]


SUW2_LIST = [
    "file(S)",
    "start(S)",
    "end(S)",
    "boundary(S)",
    "orthToken(S)",
    "reading(S)",
    "lemma(S)",
    "meaning(S)",
    "pos(S)",
    "sysCType(S)",
    "cForm(S)",
    "usage(S)",
    "pronToken(S)",
    "pronBase(S)",
    "kana(S)",
    "kanaBase(S)",
    "form(S)",
    "formBase(S)",
    "formOrthBase(S)",
    "formOrth(S)",
    "orthBase(S)",
    "wType(S)",
    "charEncloserOpen(S)",
    "charEncloserClose(S)",
    "originalText(S)",
    "rn"
]

prv = 0


def _urlretrieve_with_progress(url: str, dest_dir: str, desc: str = "Downloading...") -> str:
    """進捗バーを表示しながら url を dest_dir 内の一時ファイルにダウンロードし、そのパスを返す

    システムの一時フォルダではなく保存先と同じ場所に置くことで、容量の不足や
    ボリューム間の移動を避ける。失敗した場合は途中までのファイルを削除する。
    """
    import urllib.request
    global prv
    prv = 0
    os.makedirs(dest_dir, exist_ok=True)
    fname = os.path.join(dest_dir, ".download-" + os.path.basename(urllib.parse.urlparse(url).path))
    from rich.console import Console
    # 解析結果 (標準出力) に混ざらないよう、進捗は標準エラー出力に表示する
    with Progress(console=Console(stderr=True)) as progress:
        task = progress.add_task(f"[red]{desc}", total=1000)
        def _progress(block_count: int, block_size: int, total_size: int):
            global prv
            if total_size <= 0:
                return
            size = block_size * block_count
            val = min(int(size/total_size*1000), 1000)
            progress.update(task, advance=val - prv)
            prv = val
        try:
            fstr, _ = urllib.request.urlretrieve(url, fname, reporthook=_progress)
        except BaseException:
            if os.path.exists(fname):
                os.remove(fname)
            raise
    return fstr


def list_github_models() -> List[str]:
    """GitHub のモデルリポジトリで公開されているモデル名(アーカイブ名)の一覧を返す"""
    r = requests.get(GITHUB_MODEL_API, timeout=30)
    r.raise_for_status()
    return sorted(d["name"][:-len(GITHUB_MODEL_SUFFIX)] for d in r.json()
                  if d.get("type") == "file" and d["name"].endswith(GITHUB_MODEL_SUFFIX))


def _safe_extract_tar(tar_path: str, dest: str):
    import tarfile
    with tarfile.open(tar_path) as t:
        if hasattr(tarfile, "data_filter"):
            t.extractall(dest, filter="data")
        else:
            root = os.path.realpath(dest)
            for m in t.getmembers():
                target = os.path.realpath(os.path.join(dest, m.name))
                if not (target == root or target.startswith(root + os.sep)) or m.issym() or m.islnk():
                    raise RuntimeError(f"unsafe path in archive: {m.name}")
            t.extractall(dest)


def download_github_model(name: str, force: bool = False, model_dir: Optional[str] = None) -> List[str]:
    """GitHub からモデルをダウンロードしてモデル置き場/<name> に展開する

    name がモデル群 (例: bccwj_core_bigbird) の場合は、構成する全モデルを取得する。
    モデル置き場は :py:func:`~monaka.predictor.get_model_dir` で決まる。

    Returns:
        List[str]: 展開したモデルフォルダのリスト
    """
    import glob
    import shutil

    if name in GITHUB_MODEL_GROUPS:
        res = list()
        for member in GITHUB_MODEL_GROUPS[name]:
            res.extend(download_github_model(member, force=force, model_dir=model_dir))
        return res

    base_dir = get_model_dir(model_dir)
    os.makedirs(base_dir, exist_ok=True)
    target_dir = os.path.join(base_dir, name)
    if os.path.isdir(target_dir) and not force:
        print(f"model {name} is already installed at {target_dir}", file=sys.stderr)
        return [target_dir]

    url = GITHUB_MODEL_MEDIA + name + GITHUB_MODEL_SUFFIX
    print(f"Downloading {name} model from https://github.com/{GITHUB_MODEL_REPO} ...", file=sys.stderr)
    try:
        fstr = _urlretrieve_with_progress(url, base_dir)
    except urllib.error.HTTPError as e:
        raise typer.BadParameter(f"model {name} is not found on https://github.com/{GITHUB_MODEL_REPO} ({e})")

    temp_path = os.path.join(base_dir, ".temporary")
    if os.path.exists(temp_path):
        shutil.rmtree(temp_path)
    print(f"Extracting {name} model...", file=sys.stderr)
    try:
        _safe_extract_tar(fstr, temp_path)
    finally:
        os.remove(fstr)

    if os.path.exists(target_dir):
        shutil.rmtree(target_dir)
    extracted = [p for p in glob.glob(os.path.join(temp_path, "*")) if not os.path.basename(p).startswith(".")]
    if len(extracted) == 1 and os.path.isdir(extracted[0]):
        shutil.move(extracted[0], target_dir)
        shutil.rmtree(temp_path)
    else:
        shutil.move(temp_path, target_dir)
    return [target_dir]


def find_model_dirs(path: str) -> List[str]:
    """path 以下にある学習済みモデルフォルダ(config.json を含むフォルダ)を返す

    path 自体がモデルフォルダならそれを、交差検定 (cv_0, cv_1, ...) やシード違い (sd_0, sd_1, ...) のように
    サブフォルダにモデルがある場合はそれらすべてを返す。
    """
    if os.path.isfile(os.path.join(path, "config.json")):
        return [path]
    import glob
    dirs = sorted(os.path.dirname(c) for c in glob.glob(os.path.join(path, "*", "config.json")))
    if len(dirs) == 0:
        raise typer.BadParameter(f"no model (config.json) is found in {path}")
    return dirs


def resolve_model_dirs(model: str, auto_download: bool = True, model_dir: Optional[str] = None) -> List[str]:
    """モデル指定をモデルフォルダのリストに変換する

    model はカンマ区切りで複数指定でき、各要素は以下のいずれか:
        * ローカルのモデルフォルダへのパス
        * インストール済み、もしくは GitHub で公開されているモデル名
          (未インストールの場合は auto_download=True なら自動でダウンロード)

    モデル名は、モデル置き場 (model_dir > 環境変数 MONAKA_MODEL_DIR > ~/.cache/monaka)、
    以前のバージョンの置き場 monaka/resource の順に探す。
    """
    base_dir = get_model_dir(model_dir)
    res = list()
    for m in [x.strip() for x in model.split(",") if x.strip()]:
        if os.path.isdir(m):
            res.extend(find_model_dirs(m))
            continue
        members = GITHUB_MODEL_GROUPS.get(m, [m])
        for member in members:
            local = os.path.join(base_dir, member)
            if not os.path.isdir(local) and os.path.isdir(os.path.join(RESC_DIR, member)):
                local = os.path.join(RESC_DIR, member)
            if not os.path.isdir(local):
                if member in MODEL_URLS:
                    raise typer.BadParameter(f"model {member} is not installed. run `monaka_cli download {member}` first.")
                if not auto_download:
                    raise typer.BadParameter(f"model {member} is not found. run `monaka_cli download {member}` first.")
                download_github_model(member, model_dir=base_dir)
            res.extend(find_model_dirs(local))
    if len(res) == 0:
        raise typer.BadParameter("no model is specified")
    return res


class OutputFormat(str, enum.Enum):
    json = "json"
    pretty = "pretty"

@app.command()
def download(target: str, dtype: DownloadType = typer.Option(DownloadType.UniDic, case_sensitive=False),
             force: bool = typer.Option(False, help="既にインストール済みでも再ダウンロードする"),
             dic_dir: Optional[str] = DIC_DIR_OPTION,
             model_dir: Optional[str] = MODEL_DIR_OPTION):
    """UniDic 辞書、または学習済みモデルをダウンロードする

    target には UniDic の辞書名 (gendai, wabun など) か、モデル名を指定する。
    辞書は辞書置き場 (--dic-dir) に、モデルはモデル置き場 (--model-dir) に保存する。
    モデルは https://github.com/Monaka-AI/datastore から取得する (一覧は `monaka_cli models`)。
    target に cabocha2ud を指定すると、UD 形式 (conllu) への変換に使う cabocha2ud を GitHub から pip で
    インストールし、変換規則 (conf/) を取得する (初めて conllu を出力するときにも自動で行う)。
    """

    import zipfile
    import glob
    import shutil

    if target == "cabocha2ud":
        from monaka.ud_util import ensure_cabocha2ud
        print(f"installed: {ensure_cabocha2ud(force=force)}")
    elif target in UNIDIC_URLS:
        print(f"Downloading {target} UniDic dictionary...")
        base_dir = get_dic_dir(dic_dir)
        os.makedirs(base_dir, exist_ok=True)
        fstr = _urlretrieve_with_progress(UNIDIC_URLS[target], base_dir)
        temp_path = os.path.join(base_dir,".temporary")

        print(f"Extracting {target} UniDic dictionary...")
        with zipfile.ZipFile(fstr) as z:
            z.extractall(temp_path)

        target_dir = os.path.join(base_dir, target)
        if os.path.exists(target_dir):
            shutil.rmtree(target_dir)
        extracted = glob.glob(os.path.join(temp_path, "*"))
        if len(extracted) == 1: # extracted as directory
            os.rename(extracted[0], target_dir)
            os.rmdir(temp_path)
        else:
            os.rename(temp_path, target_dir)
        os.remove(fstr)

        dicrc = os.path.join(target_dir, "dicrc")
        if not os.path.isfile(dicrc):
            shutil.copy(os.path.join(target_dir, ".dicrc"), dicrc)
        print(f"installed: {target_dir}")
    elif target in MODEL_URLS:
        print(f"Downloading {target} model...")
        base_dir = get_model_dir(model_dir)
        os.makedirs(base_dir, exist_ok=True)
        fstr = _urlretrieve_with_progress(MODEL_URLS[target], base_dir)
        temp_path = os.path.join(base_dir,".temporary")

        print(f"Extracting {target} the model...")
        with zipfile.ZipFile(fstr) as z:
            z.extractall(temp_path)

        target_dir = os.path.join(base_dir, target)
        if os.path.exists(target_dir):
            shutil.rmtree(target_dir)
        extracted = glob.glob(os.path.join(temp_path, "*"))
        if len(extracted) == 1: # extracted as directory
            os.rename(extracted[0], target_dir)
            os.rmdir(temp_path)
        else:
            os.rename(temp_path, target_dir)
        os.remove(fstr)
        print(f"installed: {target_dir}")
    else:
        # GitHub で公開されているモデル
        for d in download_github_model(target, force=force, model_dir=model_dir):
            print(f"installed: {d}")


@app.command()
def models(model_dir: Optional[str] = MODEL_DIR_OPTION):
    """ダウンロード可能なモデルとインストール済みモデルを表示する"""
    base_dir = get_model_dir(model_dir)
    installed = set()
    for d in {base_dir, RESC_DIR}:
        if not os.path.isdir(d):
            continue
        installed |= {n for n in os.listdir(d)
                      if not n.startswith(".") and n not in UNIDIC_URLS
                      and os.path.isdir(os.path.join(d, n)) and not _is_mecab_dic(os.path.join(d, n))}
    print(f"model directory: {base_dir}")
    try:
        remote = list_github_models()
    except Exception as e:
        print(f"failed to fetch model list from https://github.com/{GITHUB_MODEL_REPO}: {e}", file=sys.stderr)
        remote = list()

    table = PrettyTable(field_names=["model", "installed", "members"])
    table.align = "l"
    for g, members in GITHUB_MODEL_GROUPS.items():
        table.add_row([g, "yes" if all(m in installed for m in members) else "no", ",".join(members)])
    for name in sorted(set(remote) | set(installed) | set(MODEL_URLS)):
        table.add_row([name, "yes" if name in installed else "no", ""])
    print(table)


@app.command("export-onnx")
def export_onnx(model: str, output_dir: Path,
                dep: bool = typer.Option(False, "--dep", help="係り受け解析モデルとして書き出す"),
                int8: bool = typer.Option(False, "--int8", help="int8 に量子化する"),
                dic: str = typer.Option("gendai", help="書き出し時の検証に使う UniDic 辞書"),
                dic_dir: Optional[str] = DIC_DIR_OPTION,
                model_dir: Optional[str] = MODEL_DIR_OPTION):
    """モデル (アンサンブルの場合は全モデル) を1つの ONNX ファイルに書き出す (要 onnx, onnxruntime)

    OUTPUT_DIR はモデル名・モデルフォルダとしてそのまま使える。
    例: monaka_cli export-onnx bccwj_core_bigbird ~/.cache/monaka/bccwj_core_bigbird_onnx_int8 --int8
    """
    from monaka.onnx_util import export_luw, export_dep
    dirs = resolve_model_dirs(model, model_dir=model_dir)
    out = os.path.expanduser(str(output_dir))
    if dep:
        path = export_dep(dirs, out, int8=int8, dic=dic, dic_dir=dic_dir)
    else:
        path = export_luw(dirs, out, int8=int8, dic=dic, dic_dir=dic_dir)
    print(f"exported: {path}")


#: monaka コマンドで既定に使う長単位・文節解析モデル (現代語、ONNX int8)
DEFAULT_MODEL = "bccwj_core_bigbird_onnx_int8"
#: monaka コマンドの --dep で使う係り受け解析モデル (現代語、ONNX int8)
DEFAULT_DEP_MODEL = "dep_bccwj_bert_attn_onnx_int8"
#: 既定の UniDic 辞書 (現代書き言葉)
DEFAULT_DIC = "gendai"
DEFAULT_NODE_FORMAT = '%m\t%f[9]\t%f[6]\t%f[7]\t%F-[0,1,2,3]\t%f[4]\t%f[5]\t%f[13]\t%l\t%b\n'
DEFAULT_UNK_FORMAT = '%m\t%m\t%m\t%m\tUNK\t%f[4]\t%f[5]\t\n'

DEP_MODEL_HELP = ("係り受け解析モデル (例: dep_bccwj_bert_attn)。指定すると文節係り受け解析も行う。"
                  "出力形式は jsonl, tree, cabocha, conllu, ud, excabocha")
UD_UNIT_HELP = "conllu の語の単位。suw (短単位) か luw (長単位)"
CABOCHA2UD_DIR_HELP = ("conllu への変換に使う cabocha2ud 置き場 (変換規則 conf/ を置くフォルダ。clone したフォルダも指定可) "
                       "(省略時は $MONAKA_CABOCHA2UD_DIR、なければ ~/.cache/monaka/cabocha2ud)")
CABOCHA2UD_CONF_HELP = "cabocha2ud の変換設定 (conf/<名前>_<単位>_args.yaml の名前か、設定ファイルへのパス)"


@app.command()
def parse(model: str, inputs: List[str], device: str="cpu", batch: int=8, output_format: str="jsonl",
          tokenizer: str="mecab", dic: str=DEFAULT_DIC,
          node_format: str=DEFAULT_NODE_FORMAT,
          unk_format: str=DEFAULT_UNK_FORMAT,
          eos_format: str='EOS\n',
          bos_format: str='',
          dic_dir: Optional[str] = DIC_DIR_OPTION,
          model_dir_root: Optional[str] = MODEL_DIR_OPTION,
          dep_model: Optional[str] = typer.Option(None, "--dep-model", help=DEP_MODEL_HELP),
          ud_unit: str = typer.Option("suw", "--ud-unit", help=UD_UNIT_HELP),
          cabocha2ud_dir: Optional[str] = typer.Option(None, "--cabocha2ud-dir", help=CABOCHA2UD_DIR_HELP),
          cabocha2ud_conf: str = typer.Option("bccwj", "--cabocha2ud-conf", help=CABOCHA2UD_CONF_HELP),
          ):
    """文(または文が1行ずつ書かれたファイル)を解析する

    MODEL にはモデルフォルダへのパス、もしくはモデル名 (例: bccwj_core_bigbird) を指定する。
    カンマ区切りで複数指定するとアンサンブルして推論する。モデル名が未インストールの場合は
    https://github.com/Monaka-AI/datastore からモデル置き場 (--model-dir) に自動でダウンロードする。
    --dic には辞書名 (辞書置き場 --dic-dir 内のフォルダ名) か、辞書フォルダへのパスを指定する。
    --dep-model を指定すると、長単位・文節境界解析の後に文節係り受け解析を行う
    (モデルの指定方法は MODEL と同じ。extras の dep が必要)。
    係り受け解析の結果を --output-format conllu で出力する場合は、cabocha2ud
    (https://github.com/udjapanese/cabocha2ud) で UD 形式に変換する。--ud-unit で短単位 (suw) と
    長単位 (luw) のどちらを語の単位にするかを選ぶ。ud は cabocha2ud を使わない簡易な変換 (短単位のみ)。
    モデルを省略できる `monaka` コマンドもある。
    """
    _run_parse(model, _read_inputs(inputs), device=device, batch=batch, output_format=output_format,
               tokenizer=tokenizer, dic=dic, node_format=node_format, unk_format=unk_format,
               eos_format=eos_format, bos_format=bos_format, dic_dir=dic_dir, model_dir_root=model_dir_root,
               dep_model=dep_model, ud_unit=ud_unit, cabocha2ud_dir=cabocha2ud_dir, cabocha2ud_conf=cabocha2ud_conf)


def _read_inputs(inputs: Optional[List[str]]) -> List[str]:
    """解析する文のリストを返す

    inputs がすべて既存のファイルならその各行を、それ以外なら inputs 自体を文とする。
    inputs が空なら標準入力の各行を読む。
    """
    if not inputs:
        return [line.rstrip("\r\n").strip() for line in sys.stdin]
    if all(os.path.isfile(x) for x in inputs):
        res = list()
        for x in inputs:
            with open(x, encoding="utf-8") as f:
                res.extend(line.strip() for line in f)
        return res
    return list(inputs)


def _ensure_dic(dic: str, dic_dir: Optional[str]) -> None:
    """辞書がなく、ダウンロードできる辞書名なら、ダウンロードする (進捗は標準エラー出力へ)"""
    from monaka.predictor import resolve_dic
    import contextlib
    if dic == "ipadic":
        return
    try:
        resolve_dic(dic, dic_dir)
    except FileNotFoundError:
        if dic not in UNIDIC_URLS:
            raise typer.BadParameter(f"UniDic dictionary '{dic}' is not found. "
                                     f"specify a dictionary name ({', '.join(UNIDIC_URLS)}) or a dictionary directory.",
                                     param_hint="'--dic'")
        print(f"UniDic dictionary '{dic}' is not installed. downloading it (only the first time) ...", file=sys.stderr)
        with contextlib.redirect_stdout(sys.stderr):
            download(dic, dtype=DownloadType.UniDic, force=False, dic_dir=dic_dir, model_dir=None)


def _run_parse(model: str, inputs_: List[str], device: str = "cpu", batch: int = 8, output_format: str = "jsonl",
               tokenizer: str = "mecab", dic: str = DEFAULT_DIC, node_format: str = DEFAULT_NODE_FORMAT,
               unk_format: str = DEFAULT_UNK_FORMAT, eos_format: str = 'EOS\n', bos_format: str = '',
               dic_dir: Optional[str] = None, model_dir_root: Optional[str] = None,
               dep_model: Optional[str] = None, ud_unit: str = "suw", cabocha2ud_dir: Optional[str] = None,
               cabocha2ud_conf: str = "bccwj") -> None:
    """文のリストを解析して出力する (monaka_cli parse と monaka で共通)"""
    if dep_model is not None:
        _parse_with_dep(model, dep_model, inputs_, device=device, batch=batch, output_format=output_format,
                        tokenizer=tokenizer, dic=dic, dic_dir=dic_dir, model_dir_root=model_dir_root,
                        ud_unit=ud_unit, cabocha2ud_dir=cabocha2ud_dir, cabocha2ud_conf=cabocha2ud_conf)
        return
    predictor = EnsemblePredictor(resolve_model_dirs(model, model_dir=model_dir_root), device=device)
    meta = list()
    m = list()
    inps = list()
    for inp in inputs_:
        if inp.startswith('#'):
            m.append(inp)
            continue
        inps.append(inp)
        meta.append(m)
        m = list()
    for m, r in zip(meta, predictor.predict(inps, suw_tokenizer=tokenizer, suw_tokenizer_option={"dic": dic, "dic_path": dic_dir}, batch_size=batch, encoder_name=output_format, node_format=node_format, unk_format=unk_format, eos_format=eos_format, bos_format=bos_format)):
        if len(m) > 0:
            print('\n'.join(m))
        print(r.rstrip())


# ---------------------------------------------------------------------------
# monaka コマンド (解析のみ。GiNZA の ginza コマンドのように、モデルを指定しなくても解析できる)
# ---------------------------------------------------------------------------

main_app = typer.Typer(pretty_exceptions_show_locals=False, add_completion=False)


def _version_callback(value: bool):
    if value:
        from monaka import __version__
        print(f"monaka {__version__}")
        raise typer.Exit()


@main_app.command()
def monaka_main(
        inputs: Optional[List[str]] = typer.Argument(
            None, metavar="[INPUTS]...",
            help="解析する文、または 1 行 1 文のテキストファイル (複数可)。省略すると標準入力から読む"),
        model: str = typer.Option(DEFAULT_MODEL, "-m", "--model",
                                  help="長単位・文節解析モデル (モデル名かモデルフォルダ。カンマ区切りでアンサンブル)"),
        dep: bool = typer.Option(False, "--dep",
                                 help=f"文節係り受け解析も行う (モデルは {DEFAULT_DEP_MODEL}。--dep-model で変更可)"),
        dep_model: Optional[str] = typer.Option(None, "--dep-model", help=DEP_MODEL_HELP),
        output_format: Optional[str] = typer.Option(
            None, "-f", "--output-format",
            help="出力形式。省略時は mecab (長単位境界・文節境界の列付き)、係り受け解析時は tree (CaboCha の係り受け表示)。"
                 "ほかに jsonl, bunsetsu-split, luw-split, csv, cabocha など。係り受け解析時は jsonl, tree, cabocha, conllu, ud, excabocha"),
        dic: str = typer.Option(DEFAULT_DIC, "-d", "--dic",
                                help="UniDic 辞書名 (gendai, wabun など) か辞書フォルダへのパス。未インストールなら自動でダウンロードする"),
        device: str = typer.Option("cpu", "--device", help='"cpu" または GPU 番号'),
        batch: int = typer.Option(8, "--batch", help="推論時のバッチサイズ"),
        tokenizer: str = typer.Option("mecab", "--tokenizer", help="短単位解析器"),
        node_format: str = typer.Option(DEFAULT_NODE_FORMAT, "--node-format", help="mecab 形式の語の出力フォーマット"),
        unk_format: str = typer.Option(DEFAULT_UNK_FORMAT, "--unk-format", help="mecab 形式の未知語の出力フォーマット"),
        eos_format: str = typer.Option('EOS\n', "--eos-format", help="mecab 形式の文末の出力フォーマット"),
        bos_format: str = typer.Option('', "--bos-format", help="mecab 形式の文頭の出力フォーマット"),
        dic_dir: Optional[str] = DIC_DIR_OPTION,
        model_dir_root: Optional[str] = MODEL_DIR_OPTION,
        ud_unit: str = typer.Option("suw", "--ud-unit", help=UD_UNIT_HELP),
        cabocha2ud_dir: Optional[str] = typer.Option(None, "--cabocha2ud-dir", help=CABOCHA2UD_DIR_HELP),
        cabocha2ud_conf: str = typer.Option("bccwj", "--cabocha2ud-conf", help=CABOCHA2UD_CONF_HELP),
        version: bool = typer.Option(False, "--version", callback=_version_callback, is_eager=True,
                                     help="バージョンを表示する"),
):
    """文を短単位・長単位・文節に解析する (--dep で文節係り受け解析も行う)

    モデルを省略すると現代語の ONNX (int8) モデル (bccwj_core_bigbird_onnx_int8) を、辞書を省略すると現代書き言葉の UniDic (gendai) を使う。どちらも未インストールなら初回に自動でダウンロードする。

    出力形式を省略すると、語の解析は MeCab 形式 (各行の最後の 2 列が長単位境界と文節境界。B が先頭)、
    係り受け解析 (--dep) は CaboCha の係り受け表示 (tree) で出力する。

    例: monaka 今日はいい天気ですね / monaka input.txt -f bunsetsu-split / echo 今日はいい天気ですね | monaka --dep -f conllu

    辞書・モデルのダウンロード、モデルの一覧、JSON-L ファイルの解析などは monaka_cli コマンドで行う。
    """
    if dep_model is None and dep:
        dep_model = DEFAULT_DEP_MODEL
    if output_format is None:
        output_format = "tree" if dep_model is not None else "mecab"
    if tokenizer == "mecab":
        _ensure_dic(dic, dic_dir)
    _run_parse(model, _read_inputs(inputs), device=device, batch=batch, output_format=output_format,
               tokenizer=tokenizer, dic=dic, node_format=node_format, unk_format=unk_format,
               eos_format=eos_format, bos_format=bos_format, dic_dir=dic_dir, model_dir_root=model_dir_root,
               dep_model=dep_model, ud_unit=ud_unit, cabocha2ud_dir=cabocha2ud_dir, cabocha2ud_conf=cabocha2ud_conf)


def main():
    """monaka コマンドの入口

    以前の monaka コマンドのサブコマンド (monaka download など) が指定された場合は、monaka_cli に渡す。
    """
    import typer.main
    argv = sys.argv[1:]
    if argv and argv[0] in typer.main.get_command(app).commands:
        print(f"note: `monaka {argv[0]}` is moved to `monaka_cli {argv[0]}`.", file=sys.stderr)
        app(prog_name="monaka_cli")
        return
    main_app(prog_name="monaka")


DEP_OUTPUT_FORMATS = ("jsonl", "tree", "cabocha", "conllu", "ud", "excabocha")
CONLLU_BUFFER = 1000 # cabocha2ud をまとめて実行する文の数


def _parse_with_dep(model: str, dep_model: str, inputs: List[str], device: str, batch: int, output_format: str,
                    tokenizer: str, dic: str, dic_dir: Optional[str], model_dir_root: Optional[str],
                    ud_unit: str = "suw", cabocha2ud_dir: Optional[str] = None, cabocha2ud_conf: str = "bccwj"):
    """長単位・文節境界解析と文節係り受け解析を続けて行い、結果を出力する (monaka_cli parse --dep-model、monaka --dep)"""
    if output_format not in DEP_OUTPUT_FORMATS:
        raise typer.BadParameter(f"--output-format must be one of {', '.join(DEP_OUTPUT_FORMATS)} with --dep-model")
    if tokenizer != "mecab":
        raise typer.BadParameter("--dep-model supports only the mecab tokenizer")
    from monaka import dsl
    from monaka.predictor import Cabocha2UDDepEncoder
    ud_encoder = None
    if output_format == "conllu":
        # モデルを読み込む前に、cabocha2ud と設定があるかを確かめる
        try:
            ud_encoder = Cabocha2UDDepEncoder(unit=ud_unit, cabocha2ud_dir=cabocha2ud_dir, cabocha2ud_conf=cabocha2ud_conf)
        except (ValueError, FileNotFoundError, RuntimeError) as e:
            raise typer.BadParameter(str(e))
    nlp = dsl.Pipeline(dic=dic, dic_dir=dic_dir, device=device, model_dir=model_dir_root)
    nlp.add_pipe("luw", model=model, batch_size=batch)
    nlp.add_pipe("dependency", model=dep_model, batch_size=batch)

    # "#" で始まる行はメタ情報としてそのまま出力する
    meta, m, texts = list(), list(), list()
    for inp in inputs:
        if inp.startswith("#"):
            m.append(inp)
            continue
        texts.append(inp)
        meta.append(m)
        m = list()
    if ud_encoder is not None:
        _print_conllu(ud_encoder, zip(meta, nlp.pipe(texts)))
        return
    for i, (m, doc) in enumerate(zip(meta, nlp.pipe(texts))):
        if len(m) > 0:
            print("\n".join(m))
        if output_format == "jsonl":
            res = json.loads(doc.format("jsonl"))
            if doc._dep_raw is not None:
                res["bunsetsu"] = doc._dep_raw["bunsetsu"]
                res["dependency"] = doc._dep_raw["dependency"]
                res["rel"] = doc._dep_raw["rel"]
            print(json.dumps(res, ensure_ascii=False))
        elif doc._dep_raw is None:
            # 空文など係り受け解析の対象にならなかった文
            print("EOS" if output_format in ("cabocha", "tree") else "")
        else:
            # sent_id は内部のバッチごとの番号なので、入力全体での文番号に置き換える
            doc._dep_raw["sent_id"] = i
            out = doc.format(output_format)
            print(out.rstrip())
            if output_format == "ud":
                print()


def _print_conllu(encoder, items) -> None:
    """(メタ情報, Doc) の列を cabocha2ud でまとめて UD 形式に変換して出力する"""
    buf = list()

    def flush():
        data = [doc._dep_data() for _, (_, doc) in buf if doc._dep_raw is not None]
        outs = iter(encoder.encode_batch(data))
        for i, (m, doc) in buf:
            if len(m) > 0:
                print("\n".join(m))
            out = next(outs) if doc._dep_raw is not None else None
            if out is None:
                if doc._dep_raw is not None:
                    print(f"warning: cabocha2ud did not convert sentence {i}: {doc.text}", file=sys.stderr)
                # 空文など変換できなかった文は空行だけを出力する
                print()
                continue
            print(out.rstrip())
            print()
        buf.clear()

    for i, (m, doc) in enumerate(items):
        if doc._dep_raw is not None:
            # sent_id は内部のバッチごとの番号なので、入力全体での文番号に置き換える
            doc._dep_raw["sent_id"] = i
        buf.append((i, (m, doc)))
        if len(buf) >= CONLLU_BUFFER:
            flush()
    flush()


@app.command()
def request(inputs: List[str], model: str="all_in_one", server:str="http://127.0.0.1:5000", output_format: str="jsonl",
          dic: str="gendai", 
          node_format: str='%m\t%f[9]\t%f[6]\t%f[7]\t%F-[0,1,2,3]\t%f[4]\t%f[5]\t%f[13]\t%f[26]\t%f[27]\t%f[28]\n',
          unk_format: str='%m\t%m\t%m\t%m\tUNK\t%f[4]\t%f[5]\t\n',
          eos_format: str='EOS\n',
          bos_format: str='',
    ):
    url = urllib.parse.urljoin(server, f"/model/{model}/dic/{dic}/parse")
    #print(url, file=sys.stderr)
    req = {
        "sentence": inputs,
        "output_format": output_format,
        "node_format": node_format,
        "unk_format": unk_format,
        "eos_format": eos_format,
        "bos_format": bos_format
    }
    #print(req, file=sys.stderr)
    r = requests.post(url, json=req)
    print(r.text)


@app.command()
def predict(model: str, input_file: Path, device: str="cpu", batch: int=8, output_format: str="jsonl",
          tokenizer: str="mecab", dic: str="gendai", 
          node_format: str='%m\t%f[9]\t%f[6]\t%f[7]\t%F-[0,1,2,3]\t%f[4]\t%f[5]\t%f[13]\t%f[27]\t%f[28]\n',
          unk_format: str='%m\t%m\t%m\t%m\tUNK\t%f[4]\t%f[5]\t\n',
          eos_format: str='EOS\n',
          bos_format: str='',
          dic_dir: Optional[str] = DIC_DIR_OPTION,
          model_dir_root: Optional[str] = MODEL_DIR_OPTION,
          ):
    """{"sentence": ...} 形式の JSONL ファイルを解析する

    MODEL にはモデルフォルダへのパス、もしくはモデル名 (例: bccwj_core_bigbird) を指定する。
    カンマ区切りで複数指定するとアンサンブルして推論する。モデル名が未インストールの場合は
    https://github.com/Monaka-AI/datastore からモデル置き場 (--model-dir) に自動でダウンロードする。
    --dic には辞書名 (辞書置き場 --dic-dir 内のフォルダ名) か、辞書フォルダへのパスを指定する。
    """
    with open(input_file, encoding="utf-8") as f:
        inputs = [json.loads(line)["sentence"] for line in f]
    predictor = EnsemblePredictor(resolve_model_dirs(model, model_dir=model_dir_root), device=device)
    for r in predictor.predict(inputs, suw_tokenizer=tokenizer, suw_tokenizer_option={"dic": dic, "dic_path": dic_dir}, batch_size=batch, encoder_name=output_format, node_format=node_format, unk_format=unk_format, eos_format=eos_format, bos_format=bos_format):
        print(r)

@app.command()
def predict_raw(model_dir: Path, input_file: Path, device: str="cpu", batch: int=8, output_format: str="jsonl"):
    predictor = Predictor(model_dir=model_dir)
    for r in predictor.predict_raw(input_file, device=device, batch_size=batch, encoder_name=output_format):
        print(r)


@app.command()
def predict_lemma(model_dir: Path, input: str, mode: str='json', suffix:str='', n_tokens: int=2, device: str='cpu'):
    predictor = LemmaPredictor(model_dir=model_dir, device=device)
    if os.path.exists(input) and mode != 'jsonl':
        res = dict()
        with open(input, encoding="utf-8") as f:
            js = json.load(f)
        for k, v in js.items():
            u = dict()
            u.update(v)
            if 'lemma' in u:
                del u['lemma']
            lemma = predictor.predict([{k:u}])
            v['lemma'] = lemma
            res[k] = v
        print(json.dumps(res, indent=True, ensure_ascii=False)) 
    elif os.path.exists(input) and mode=='jsonl':
        with open(input, encoding="utf-8") as f:
            for line in f:
                js = json.loads(line)
                lkeys = [k for k in js.keys() if k.startswith('LUW')]
                for key in lkeys:
                    luws = js[key]
                    for luw in luws:
                        del luw['lemma']
                        N = len(luw.get('suw', []))
                        if N < n_tokens:
                            continue
                        print(luw, file=sys.stderr)
                        lemma = predictor.predict([{'a': luw}], use_pos=True)
                        luw[f'lemma_{suffix}'] = lemma
                print(json.dumps(js, ensure_ascii=False))

    else:
        print(predictor.predict([json.loads(input)]))


def _eval_lemma(test_js, pred_js, target=None):
    a = 0
    c = 0
    suw_c = 0
    surface_c = 0
    diffs = list()
    for k, d in test_js.items():
        if target is not None and not d['pos'].startswith(target):
            continue

        a += 1
        if k not in pred_js:
            continue

        
        dd = pred_js[k]
        if d['lemma'].strip() == dd['lemma'].strip():
            c += 1
        else:
            diffs.append((d['lemma'].strip(), dd['lemma'].strip()))
        if dd['surface'].strip() == d['lemma'].strip():
            surface_c += 1
        suw_lemma = ''.join([v['lemma'] for v in dd['suw']])
        if d['lemma'].strip() == suw_lemma.strip():
            suw_c += 1

    res = {'acc': c/a, "count": c, "total": a, "suw_count": suw_c, "surface_count": surface_c,
           'surface_acc': surface_c/a, 'suw_acc': suw_c/a, "diff": diffs}
    return res

@app.command()
def evaluate_lemma(testfile: str, predfile: str, output_format: OutputFormat=OutputFormat.json):
    with open(testfile, encoding="utf-8") as f:
        test_js = json.load(f)

    with open(predfile, encoding="utf-8") as f:
        pred_js = json.load(f)

    res = _eval_lemma(test_js, pred_js)
    res['NOUN'] = _eval_lemma(test_js, pred_js, '名詞-普通名詞')
    res['PROPN'] = _eval_lemma(test_js, pred_js, '名詞-固有名詞')
    res['VERB'] = _eval_lemma(test_js, pred_js, '動詞-一般')
    res['AUX'] = _eval_lemma(test_js, pred_js, '助動詞')
    res['ADJ'] = _eval_lemma(test_js, pred_js, '形容詞-一般')

    if output_format == OutputFormat.pretty:
        keys = list(res.keys())
        rep = PrettyTable(ield_names=keys)
        rep.add_row([res[k] for k in keys])
        print(rep)

    else:
        print(json.dumps(res, indent=True, ensure_ascii=False))



@app.command()
def predict_dep(model_dir: str = typer.Argument(..., metavar="MODEL", help="係り受け解析モデル (フォルダへのパスかモデル名。カンマ区切りで複数指定するか、複数のモデルをサブフォルダ (cv_*, sd_* など) に持つフォルダを指定するとアンサンブルする)"),
                input: Path = typer.Argument(...), decoder_name:str='jsonl', encoder_name:str='jsonl', batch_size:int=8, device:str='cpu',
                model_dir_root: Optional[str] = MODEL_DIR_OPTION):
    """文節係り受け解析を行う (入力は1行1文の JSON)"""
    predictor = DepPredictor(model_dir=resolve_model_dirs(model_dir, model_dir=model_dir_root))
    with open(input, encoding="utf-8") as f:
        input_ = [line for line in f]
    for i, res in enumerate(predictor.predict(input_, decoder_name, encoder_name, batch_size, device)):
        if 'cabocha' in encoder_name:
            print(f'#! DOC {i}')
        print(res)


@app.command()
def evaluate(model_dir, inputfile: str, device: str="cpu", batch: int=8, targets: List[str]=("luw", "chunk"), pos_level:int = -1, format: str="pretty", outputfile: str=None):
    predictor = Predictor(model_dir=model_dir)
    res = predictor.evaluate(inputfile, batch_size=batch, device=device, targets=targets, pos_level=pos_level, format_=format, outputfile=outputfile)
    print(res)


@app.command()
def score(gold_file: Path, pred_file: Path, targets: List[str]=("suw_span", "luw_span", "luw_triple", "chunk_span"), format: str="pretty"):

    def to_tuple(data, L=2):
        return [tuple(d[:L]) for d in data]

    reporters = {t:SpanBasedMetricReporter(t) for t in targets}
    with open(gold_file, encoding="utf-8") as gf, open(pred_file, encoding="utf-8") as pf:
        for gline, pline in zip(gf, pf):
            gjs = json.loads(gline)
            pjs = json.loads(pline)
            for t in targets:
                rep = reporters[t]
                if "span" in t:
                    rep.update(to_tuple(gjs[t]), to_tuple(pjs[t]))
                else:
                    target = t.replace("triple", "span")
                    rep.update(to_tuple(gjs[target], 3), to_tuple(pjs[target], 3))


    for rep in reporters.values():
        if format == "pretty":
            rep.pretty()
        else:
            print(json.dumps(rep.to_json(), indent=True))



@app.command()
def convert(dencoder: str, encoder: str, file_path: Path):
    enc = Encoder.by_name(encoder)()
    dec = Decoder.by_name(dencoder)()
    with open(file_path, encoding="utf-8") as f:
        for line in f:
            js = json.loads(line)
            data = dec.decode(**js)
            out = enc.encode(**data)
            print(out)


def jsonl_reader(inputfile: Path, batch: int):
    buf = list()
    with open(inputfile, encoding="utf-8") as f:
        for line in f:
            js = json.loads(line)
            buf.append(js)
            if len(buf) == batch:
                yield buf
                buf.clear()
        yield buf


def field_loader(fname: Path, fields: List[str]):
    with open(fname, encoding="utf-8") as f:
        reader = csv.reader(f, delimiter="\t")
        for row in reader:
            yield dict(zip(fields, row))


def to_sentence(loader: List[dict]):
    buf = list()
    for d in loader:
        #print(d)
        try:
            if d['boundary(S)'] == 'B' and len(buf) > 0:
                yield buf
                buf.clear()
            buf.append(d)
        except Exception as e:
            print(d)
            raise e
    yield buf


def monaka_loader(loader: List[List[dict]]):
    for d in loader:

        res = {
            "sentence": "".join([t["originalText(S)"] for t in d]),
            "tokens": [t["originalText(S)"] for t in d],
            "pos": [t["pos(S)"] for t in d],
            "meta": copy.deepcopy(d)
        }
        yield res

def bccwj_reader(inputfile: Path, batch: int, fields: List[str]):
    buf = list()
    for d in monaka_loader(to_sentence(field_loader(inputfile, fields))):
        buf.append(d)
        if len(buf) == batch:
            yield buf
            buf.clear()
    yield buf


@app.command()
def predict_bccwj(inputfile: Path, outfile: str, model_dirs: List[str], device: str="cpu", batch: int=1, buffer: int=10000, input_format: str="suw", output_format: str="bccwj",
                  use_predicted_pos: bool=False, model_dir_root: Optional[str] = MODEL_DIR_OPTION):
    model_dirs = [d for m in model_dirs for d in resolve_model_dirs(m, model_dir=model_dir_root)]
    if input_format == "jsonl":
        reader = jsonl_reader(inputfile, buffer)
    elif input_format == "suw":
        reader = bccwj_reader(inputfile, buffer, SUW_LIST)
    else:
        reader = bccwj_reader(inputfile, buffer, BCPEXPORT_LIST)

    
    with open(outfile, 'w', encoding="utf-8") as f:
        for b in reader:

            _batch = batch
            while _batch > 0:
                try:
                    prd = EnsemblePredictor(model_dirs, device=device)
                    outs = list(prd.predict_raw(b, output_format, _batch, use_predicted_pos=use_predicted_pos))
                    # success !
                    break
                except RuntimeError: # CUDA out of memory
                    print(f"Error batch size {_batch} is too large.", file=sys.stderr)
                    del prd
                    gc.collect()
                    torch.cuda.empty_cache()
                    
                    if _batch < 2:
                        raise
                    else:
                        _batch = int(_batch/2)

                except Exception as e:
                    raise e

            for out in outs:
                    print(out, file=f)
                
            del prd
            gc.collect()
            torch.cuda.empty_cache()

@app.command()
def test_loader(inputfile: Path, batch: int=1, input_format: str="suw", output_format: str="bccwj"):
    if input_format == "jsonl":
        reader = jsonl_reader(inputfile, batch)
    elif input_format == "suw":
        reader = bccwj_reader(inputfile, batch, SUW_LIST)
    elif input_format == "suw2":
        reader = bccwj_reader(inputfile, batch, SUW2_LIST)
    else:
        reader = bccwj_reader(inputfile, batch, BCPEXPORT_LIST)
    
    for b in reader:
        print(json.dumps(b, ensure_ascii=False))
        break

if __name__ == "__main__":
    app()
