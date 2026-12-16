"""短単位ファイル (CSV / TSV / xlsx) に長単位解析をかけるための処理 (UI から独立した部分)

``monaka_cli predict-bccwj`` と同じ処理を、ファイルの読み書き以外は monaka のコードをそのまま使って行う。

* 文への分割: :py:func:`monaka.cli.to_sentence` / :py:func:`monaka.cli.monaka_loader`
* 列の並び (見出し行がない場合): :py:data:`monaka.cli.SUW_LIST` / :py:data:`monaka.cli.BCPEXPORT_LIST`
* モデル名の解決: :py:func:`monaka.cli.resolve_model_dirs`
* 推論と出力の整形: :py:class:`monaka.predictor.EnsemblePredictor` と ``bccwj`` / ``bcpexport`` の Encoder

長単位の後処理 (語彙素などの組み上げ) は、luw_postanalysis の ``python3 -m luw.postanalysis`` をそのまま実行する
(:py:func:`postanalyze`)。
"""
import csv
import gc
import io
import json
import os
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence

import pandas as pd
import torch

from monaka.cli import (BCPEXPORT_LIST, GITHUB_MODEL_GROUPS, SUW_LIST, monaka_loader,
                        resolve_model_dirs, to_sentence)
from monaka.predictor import Encoder, EnsemblePredictor, get_model_dir

# predict-bccwj の --input-format と、見出し行がないときの列の並び
INPUT_FORMATS: Dict[str, List[str]] = {
    "suw": SUW_LIST,
    "bcpexport": BCPEXPORT_LIST,
}
# predict-bccwj の --output-format (Encoder の登録名)
OUTPUT_FORMATS = ["bccwj", "bcpexport"]

# 推論と出力の整形に使う列。これがない入力は解析できない
REQUIRED_COLUMNS = ["boundary(S)", "orthToken(S)", "reading(S)", "originalText(S)",
                    "pos(S)", "sysCType(S)", "cForm(S)"]

KNOWN_COLUMNS = set(SUW_LIST) | set(BCPEXPORT_LIST)

FILE_KINDS = {"csv": "CSV", "tsv": "TSV", "xlsx": "Excel (xlsx)"}
EXTENSIONS = {"csv": ".csv", "tsv": ".tsv", "xlsx": ".xlsx"}

# 設定ファイル。環境変数 PROTOOL_CONFIG で別の場所を指定できる
CONFIG_ENV = "PROTOOL_CONFIG"
DEFAULT_CONFIG = os.path.join(os.path.dirname(os.path.abspath(__file__)), "config.toml")


def load_config(path: Optional[str] = None) -> Dict:
    """デプロイ先ごとの設定 (TOML) を読む。ファイルがなければ空の設定を返す

    優先順位: 引数 path > 環境変数 PROTOOL_CONFIG > protool/config.toml
    """
    try:
        import tomllib
    except ModuleNotFoundError:  # Python 3.10 (transformers4 系のブランチ) では tomli を使う
        import tomli as tomllib
    path = path or os.environ.get(CONFIG_ENV) or DEFAULT_CONFIG
    if not os.path.isfile(path):
        if path != DEFAULT_CONFIG:
            raise FileNotFoundError(f"設定ファイル {path} がありません")
        return {}
    with open(path, "rb") as f:
        return tomllib.load(f)


def config_model_dir(config: Dict) -> Optional[str]:
    """設定のモデル置き場。未指定 (空) なら None (MONAKA_MODEL_DIR か ~/.cache/monaka を使う)"""
    model_dir = (config.get("model_dir") or "").strip()
    return os.path.expanduser(model_dir) if model_dir else None


@dataclass
class InputTable:
    """読み込んだ入力ファイル"""
    kind: str  # csv / tsv / xlsx
    rows: List[List[str]]  # 空行を除いた全行 (見出し行を含む)
    encoding: Optional[str] = None  # CSV / TSV の文字コード
    sheet_names: List[str] = field(default_factory=list)  # xlsx のシート名

    @property
    def n_cols(self) -> int:
        return max((len(r) for r in self.rows), default=0)


def detect_kind(filename: str) -> str:
    ext = os.path.splitext(filename)[1].lower()
    if ext in (".xlsx", ".xlsm"):
        return "xlsx"
    if ext == ".csv":
        return "csv"
    return "tsv"  # .tsv / .txt (predict-bccwj の入力) は TSV として扱う


def _decode(data: bytes) -> (str, str):
    for enc in ("utf-8-sig", "cp932"):
        try:
            text = data.decode(enc)
        except UnicodeDecodeError:
            continue
        if enc == "utf-8-sig" and not data.startswith(b"\xef\xbb\xbf"):
            enc = "utf-8"
        return text, enc
    raise ValueError("文字コードを判定できません (UTF-8 か Shift_JIS (cp932) で保存してください)")


def _non_empty(rows) -> List[List[str]]:
    # predict-bccwj は空行があると止まるため、空行は読み飛ばす
    return [list(r) for r in rows if any(c.strip() for c in r)]


def read_table(data: bytes, filename: str, sheet: Optional[str] = None) -> InputTable:
    """アップロードされたファイルを文字列の表として読む"""
    kind = detect_kind(filename)
    if kind == "xlsx":
        book = pd.ExcelFile(io.BytesIO(data), engine="openpyxl")
        sheet = sheet if sheet in book.sheet_names else book.sheet_names[0]
        df = book.parse(sheet, header=None, dtype=str, keep_default_na=False)
        rows = _non_empty(df.fillna("").astype(str).values.tolist())
        return InputTable(kind, rows, sheet_names=list(book.sheet_names))

    text, enc = _decode(data)
    # predict-bccwj (monaka.cli.field_loader) と同じく csv モジュールで読む
    reader = csv.reader(io.StringIO(text, newline=""), delimiter="," if kind == "csv" else "\t")
    return InputTable(kind, _non_empty(reader), encoding=enc)


def has_header(table: InputTable) -> bool:
    """先頭行が列名 (boundary(S) など) からなるか"""
    if not table.rows:
        return False
    return sum(c.strip() in KNOWN_COLUMNS for c in table.rows[0]) >= 3


def guess_input_format(table: InputTable, header: bool) -> str:
    if header:
        names = {c.strip() for c in table.rows[0]}
        return "bcpexport" if {"corpusName(S)", "luw(L)", "l_pos(L)"} & names else "suw"
    return "bcpexport" if table.n_cols >= len(BCPEXPORT_LIST) - 1 else "suw"


def column_names(table: InputTable, header: bool, input_format: str) -> List[str]:
    """各列の名前。見出し行がなければ predict-bccwj と同じ並びとみなす"""
    if header:
        names = [c.strip() for c in table.rows[0]]
    else:
        names = list(INPUT_FORMATS[input_format])[:table.n_cols]
    if len(names) < table.n_cols:  # 名前のない余分な列
        names += [f"col{i + 1}" for i in range(len(names), table.n_cols)]
    return names


def missing_columns(names: Sequence[str]) -> List[str]:
    return [c for c in REQUIRED_COLUMNS if c not in names]


def to_records(table: InputTable, header: bool, input_format: str) -> List[Dict[str, str]]:
    """monaka.cli.field_loader と同じ形 (列名 -> 値 の辞書) の列にする"""
    names = column_names(table, header, input_format)
    body = table.rows[1:] if header else table.rows
    records = list()
    for row in body:
        rec = {n: "" for n in INPUT_FORMATS[input_format]}
        rec.update({n: v for n, v in zip(names, row)})
        records.append(rec)
    return records


def to_sentences(records: List[Dict[str, str]]) -> List[Dict]:
    """predict-bccwj と同じ処理で文に分ける (boundary(S) が B の行から新しい文)"""
    return [s for s in monaka_loader(to_sentence(records)) if s["tokens"]]


# ---------------------------------------------------------------- models

# 長単位解析 (EnsemblePredictor) のモデルの model_name。ChunkDep (係り受け解析) は除く
LUW_MODEL_NAMES = {"WordTagging", "SeqTagging"}


def _is_luw_model(path: str) -> bool:
    """path が学習済みの長単位解析モデルのフォルダ (config.json, labels.json, *.pt) か"""
    if not os.path.isfile(os.path.join(path, "labels.json")):
        return False
    if not any(f.endswith(".pt") for f in os.listdir(path)):
        return False
    try:
        with open(os.path.join(path, "config.json"), encoding="utf-8") as f:
            config = json.load(f)
    except (OSError, ValueError):
        return False
    return "dataeset_options" in config and config.get("model_name") in LUW_MODEL_NAMES


def luw_model_dirs(path: str) -> List[str]:
    """path にある長単位解析モデルのフォルダのリスト。モデルでなければ空

    monaka.cli.find_model_dirs と同じく、path 自体がモデルのフォルダならそれだけを、
    直下に複数のモデル (cv_0, cv_1, ... のような交差検定やシード違い) を持つフォルダなら
    それらすべてを返す (EnsemblePredictor でアンサンブルされる)。直下のモデル (config.json のある
    サブフォルダ) は、すべて長単位解析モデルでなければならない。
    """
    if not os.path.isdir(path):
        return []
    if os.path.isfile(os.path.join(path, "config.json")):
        return [path] if _is_luw_model(path) else []
    subs = sorted(os.path.join(path, d) for d in os.listdir(path)
                  if os.path.isfile(os.path.join(path, d, "config.json")))
    if subs and all(_is_luw_model(s) for s in subs):
        return subs
    return []


def list_models(model_dir_root: Optional[str] = None) -> List[str]:
    """インストール済みの長単位解析モデル (モデル群を先頭に) の名前を返す

    モデル置き場の直下にある、学習済みモデルのフォルダと、直下に複数のモデルを持つフォルダの両方を挙げる。
    """
    base = get_model_dir(model_dir_root)
    if not os.path.isdir(base):
        return []
    models = sorted(d for d in os.listdir(base) if luw_model_dirs(os.path.join(base, d)))
    groups = [g for g, members in GITHUB_MODEL_GROUPS.items() if all(m in models for m in members)]
    return groups + models


def resolve_models(model: str, model_dir_root: Optional[str] = None, auto_download: bool = False) -> List[str]:
    return resolve_model_dirs(model, auto_download=auto_download, model_dir=model_dir_root)


def model_label(model_dir: str, model_dir_root: Optional[str] = None) -> str:
    """モデルフォルダの表示名 (モデル置き場からの相対パス。置き場の外ならフォルダのパス)"""
    base = get_model_dir(model_dir_root)
    path = os.path.abspath(model_dir)
    if os.path.commonpath([base, path]) == base:
        return os.path.relpath(path, base)
    return path


def available_devices() -> List[str]:
    devices = ["cpu"]
    if torch.backends.mps.is_available():
        devices.append("mps")
    devices += [str(i) for i in range(torch.cuda.device_count())]
    return devices


def load_predictor(model_dirs: Sequence[str], device: str = "cpu") -> EnsemblePredictor:
    return EnsemblePredictor(list(model_dirs), device=device)


# ---------------------------------------------------------------- predict

def output_columns(output_format: str) -> List[str]:
    return list(Encoder.by_name(output_format).FIELDS)


def predict(predictor: EnsemblePredictor, sentences: List[Dict], output_format: str = "bccwj",
            batch: int = 1, use_predicted_pos: bool = False, chunk: int = 200,
            progress: Optional[Callable[[int, int], None]] = None) -> List[List[str]]:
    """文の列を長単位解析し、出力形式の列の並びの行のリストを返す

    predict-bccwj と同じく EnsemblePredictor.predict_raw を使い、メモリ不足のときはバッチを半分にしてやり直す。
    """
    rows: List[List[str]] = list()
    total = len(sentences)
    for i in range(0, total, chunk):
        part = sentences[i:i + chunk]
        _batch = batch
        while True:
            try:
                outs = list(predictor.predict_raw(part, output_format, _batch, use_predicted_pos=use_predicted_pos))
                break
            except RuntimeError:  # CUDA out of memory など
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                if _batch < 2:
                    raise
                _batch = int(_batch / 2)
        for out in outs:
            rows.extend(line.split("\t") for line in out.split("\n"))
        if progress:
            progress(min(i + chunk, total), total)
    return rows


# ---------------------------------------------------------------- output

def write_table(rows: List[List[str]], columns: List[str], kind: str, include_header: bool = True,
                encoding: Optional[str] = None) -> bytes:
    """解析結果を kind (csv / tsv / xlsx) のファイルの中身にする"""
    if kind == "xlsx":
        df = pd.DataFrame(rows, columns=columns)
        buf = io.BytesIO()
        with pd.ExcelWriter(buf, engine="openpyxl") as w:
            df.to_excel(w, index=False, header=include_header, sheet_name="luw")
        return buf.getvalue()

    sio = io.StringIO(newline="")
    if kind == "csv":
        writer = csv.writer(sio, lineterminator="\n")
        if include_header:
            writer.writerow(columns)
        writer.writerows(rows)
    else:
        # predict-bccwj の出力と同じく、タブでつなぐだけ (引用符で囲まない)
        if include_header:
            sio.write("\t".join(columns) + "\n")
        for r in rows:
            sio.write("\t".join(r) + "\n")
    text = sio.getvalue()
    try:
        return text.encode(encoding or "utf-8")
    except (UnicodeEncodeError, LookupError):
        return text.encode("utf-8")


def output_filename(input_name: str, kind: str, suffix: str = "_luw") -> str:
    stem = os.path.splitext(os.path.basename(input_name))[0] or "output"
    return f"{stem}{suffix}{EXTENSIONS[kind]}"


# ---------------------------------------------------------------- post-analysis (luw_postanalysis)
# luw_postanalysis (長単位の語彙素などの組み上げ) の置き場所の既定。本番環境の置き場所
POSTANALYSIS_HOME = "/data/work/luw_postanalysis"
# luw_postanalysis の辞書DB の既定 (luw.postanalysis と同じ。環境変数 LUW_LEX_DB で変えられる)
POSTANALYSIS_LEX_DB = "/data/work/luw_postanalysis/lex/lexicon.sqlite"


class PostanalysisError(Exception):
    pass


@dataclass
class PostanalysisConfig:
    """luw_postanalysis の置き場所 (設定ファイルの [postanalysis])"""
    home: str  # luw パッケージ (luw/postanalysis.py) と resources/ のあるフォルダ
    lex_db: Optional[str] = None  # 辞書DB。None なら luw.postanalysis の既定 (LUW_LEX_DB か POSTANALYSIS_LEX_DB)

    @property
    def lex_db_path(self) -> str:
        return self.lex_db or os.environ.get("LUW_LEX_DB") or POSTANALYSIS_LEX_DB

    def problems(self) -> List[str]:
        """後処理を実行できない理由 (なければ空)"""
        res = list()
        if not os.path.isfile(os.path.join(self.home, "luw", "postanalysis.py")):
            res.append(f"luw_postanalysis がありません: {self.home} (luw/postanalysis.py)")
        if not os.path.isfile(self.lex_db_path):
            res.append(f"辞書DB がありません: {self.lex_db_path}")
        return res


def postanalysis_config(config: Dict) -> PostanalysisConfig:
    sec = config.get("postanalysis") or {}
    home = (sec.get("home") or "").strip()
    lex_db = (sec.get("lex_db") or "").strip()
    return PostanalysisConfig(home=os.path.expanduser(home) if home else POSTANALYSIS_HOME,
                              lex_db=os.path.expanduser(lex_db) if lex_db else None)


@dataclass
class PostanalysisResult:
    """長単位表 (luw_tbl と同じ列) と確認用の一覧"""
    columns: List[str]
    rows: List[List[str]]
    report_columns: List[str]
    report_rows: List[List[str]]
    log: str  # luw.postanalysis が出した集計など


def _read_tsv(path: str) -> (List[str], List[List[str]]):
    with open(path, encoding="utf-8-sig", newline="") as f:
        lines = [line.rstrip("\r\n") for line in f]
    lines = [line for line in lines if line]
    if not lines:
        return [], []
    return lines[0].split("\t"), [line.split("\t") for line in lines[1:]]


def postanalyze(rows: List[List[str]], pc: PostanalysisConfig, corpus_name: str = "",
                use_complex: bool = True, func_split: bool = True) -> PostanalysisResult:
    """長単位解析の結果 (bccwj 形式の行) から、長単位表を組み上げる

    luw_postanalysis の README にある
    ``python3 -m luw.postanalysis -i monaka.out -o luw.tsv --corpus-name ...`` を、そのまま別プロセスで実行する。
    monaka.out には predict-bccwj (--output-format bccwj) の出力と同じものを書く。
    """
    problems = pc.problems()
    if problems:
        raise PostanalysisError("\n".join(problems))
    with tempfile.TemporaryDirectory(prefix="protool_") as d:
        monaka_out = os.path.join(d, "monaka.out")
        luw_tsv = os.path.join(d, "luw.tsv")
        report = luw_tsv + ".report.tsv"
        with open(monaka_out, "w", encoding="utf-8", newline="") as f:
            for r in rows:
                f.write("\t".join(r) + "\n")
        cmd = [sys.executable, "-m", "luw.postanalysis", "-i", monaka_out, "-o", luw_tsv,
               "--corpus-name", corpus_name, "--lex-db", pc.lex_db_path, "--report", report]
        if not use_complex:
            cmd.append("--no-complex")
        if not func_split:
            cmd.append("--no-func-split")
        env = dict(os.environ)
        env["PYTHONPATH"] = os.pathsep.join([pc.home] + ([env["PYTHONPATH"]] if env.get("PYTHONPATH") else []))
        proc = subprocess.run(cmd, cwd=pc.home, env=env, capture_output=True, text=True, encoding="utf-8")
        log = proc.stderr.replace(d + os.sep, "")
        if proc.returncode != 0 or not os.path.isfile(luw_tsv):
            raise PostanalysisError(log.strip() or f"luw.postanalysis が終了コード {proc.returncode} で終わりました")
        columns, out_rows = _read_tsv(luw_tsv)
        report_columns, report_rows = _read_tsv(report) if os.path.isfile(report) else ([], [])
    return PostanalysisResult(columns, out_rows, report_columns, report_rows, log.strip())
