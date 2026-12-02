# -*- coding: utf-8 -*-
"""UD_Japanese-GSD のテストセットで、Monaka の解析結果 (UD 形式) を評価する

使い方:
    python evaluation/ud_gsd/prepare.py           # データと評価スクリプトの取得 (最初に 1 回)
    python evaluation/ud_gsd/evaluate_gsd.py [--luw-model bccwj_core_bigbird_cv0] [--dep-model dep_bccwj_bert_attn]

設定 (--settings で選ぶ):
    raw       : 生テキスト (# text) から、短単位・長単位・文節・係り受けをすべて推定する
    gold_suw  : 正解の短単位分割を与え、長単位・文節・係り受けを推定する
    gold_luw  : 正解の短単位・長単位・文節境界を与え、係り受けだけを推定する

いずれも cabocha2ud で UD に変換し、短単位 (suw) は UD_Japanese-GSD、長単位 (luw) は UD_Japanese-GSDLUW の
テストセットと、CoNLL 2018 shared task の評価スクリプトで比べる (F1)。
正解の短単位分割を与える場合、短単位の UniDic の素性は、MeCab の部分解析モード (-p) で
正解の短単位境界を固定して付ける (品詞も正解の XPOS ではなく MeCab の結果を使う)。

出力 (--output-dir):
    pred_<設定>_<単位>.conllu   解析結果
    results.json, results.md    評価結果
"""

import argparse
import csv
import importlib.util
import io
import json
import os
import shlex
import sys
import time

import fugashi

import monaka.dsl as monaka
from monaka.predictor import resolve_dic, RESC_DIR, MecabSUWTokenizer
from monaka.ud_util import CABOCHA2UD_DEFAULT_CONF

HERE = os.path.dirname(os.path.abspath(__file__))
SETTINGS = ("raw", "gold_suw", "gold_luw")
UNITS = ("suw", "luw")
METRICS = ("Words", "UPOS", "Lemmas", "UAS", "LAS", "CLAS", "MLAS", "BLEX")
SETTING_NAMES = {
    "raw": "生テキスト",
    "gold_suw": "正解の短単位",
    "gold_luw": "正解の短単位・長単位・文節",
}


def read_conllu(path):
    """CoNLL-U の各文の sent_id, text, 短単位, MISC を読む"""
    sents, cur = [], None
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\n")
            if line.startswith("# sent_id = "):
                cur = {"sent_id": line[len("# sent_id = "):].strip(), "tokens": [], "misc": []}
            elif line.startswith("# text = "):
                cur["text"] = line[len("# text = "):]
            elif line and not line.startswith("#"):
                cols = line.split("\t")
                if "-" in cols[0] or "." in cols[0]:
                    continue
                cur["tokens"].append(cols[1])
                cur["misc"].append(dict(kv.split("=", 1) for kv in cols[9].split("|") if "=" in kv))
            elif not line and cur is not None:
                sents.append(cur)
                cur = None
    if cur is not None:
        sents.append(cur)
    return sents


class GoldSUWTagger:
    """正解の短単位境界を固定して MeCab (部分解析モード) で UniDic の素性を付ける"""

    def __init__(self, dic: str) -> None:
        dicdir = resolve_dic(dic)
        mecabrc = os.path.join(RESC_DIR, "mecabrc")
        self.tagger = fugashi.GenericTagger(f"-p -r {shlex.quote(mecabrc)} -d {shlex.quote(dicdir)}")

    def __call__(self, tokens):
        out = self.tagger.parse("".join(f"{t}\t*\n" for t in tokens) + "EOS\n")
        feats = [next(csv.reader(io.StringIO(line.split("\t", 1)[1])))
                 for line in out.split("\n") if line and line != "EOS"]
        if len(feats) != len(tokens):
            raise RuntimeError(f"MeCab returned {len(feats)} words for {len(tokens)} gold words: {tokens}")
        return feats


def gold_luw_label(misc, last_feat):
    """GSD の LUWPOS (活用型つき) を Monaka の長単位ラベル (活用型なし) にする"""
    lpos = misc.get("LUWPOS", "*")
    ctype = last_feat[4] if len(last_feat) > 4 and last_feat[4] != "*" else ""
    if ctype and lpos.endswith("-" + ctype):
        lpos = lpos[: -len(ctype) - 1]
    return lpos


def make_docs(sents, setting, tagger):
    """設定に合わせて解析の入力 (文字列か Doc) を作る"""
    if setting == "raw":
        return [s["text"] for s in sents]
    docs = list()
    for s in sents:
        feats = tagger(s["tokens"])
        pos = [MecabSUWTokenizer.get_pos(f) for f in feats]
        doc = monaka.Doc(s["tokens"], pos, feats, s["text"])
        if setting == "gold_luw":
            n = len(s["tokens"])
            starts = [i for i, m in enumerate(s["misc"]) if m.get("LUWBILabel") == "B"]
            if not starts or starts[0] != 0:
                starts = [0] + starts
            luw = list()
            for k, st in enumerate(starts):
                en = starts[k + 1] if k + 1 < len(starts) else n
                luw.append(gold_luw_label(s["misc"][st], feats[en - 1]))
                luw.extend(["*"] * (en - st - 1))
            chunk = [s["misc"][i].get("BunsetuBILabel", "I") for i in range(n)]
            chunk[0] = "B"
            doc.set_annotations(luw=luw, chunk=chunk)
        docs.append(doc)
    return docs


def load_eval_module(path):
    spec = importlib.util.spec_from_file_location("conll18_ud_eval", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def score(ud_eval, gold_path, pred_path):
    res = ud_eval.evaluate(ud_eval.load_conllu_file(gold_path), ud_eval.load_conllu_file(pred_path))
    return {m: round(100 * res[m].f1, 2) for m in METRICS}


def to_markdown(results, settings):
    cols = [(s, u) for s in settings for u in UNITS]
    head = "| 指標 | " + " | ".join(f"{SETTING_NAMES[s]} ({u})" for s, u in cols) + " |"
    sep = "|---|" + "---|" * len(cols)
    rows = [f"| {m} | " + " | ".join(f"{results[s][u][m]:.2f}" for s, u in cols) + " |" for m in METRICS]
    return "\n".join([head, sep, *rows]) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", default=os.path.join(HERE, "data"), help="prepare.py の取得先")
    parser.add_argument("--output-dir", default=os.path.join(HERE, "output"))
    parser.add_argument("--luw-model", default="bccwj_core_bigbird_cv0",
                        help="長単位・文節解析モデル (bccwj_core_bigbird で 3 モデルのアンサンブル)")
    parser.add_argument("--dep-model", default="dep_bccwj_bert_attn", help="係り受け解析モデル")
    parser.add_argument("--dic", default="gendai", help="UniDic 辞書")
    parser.add_argument("--cabocha2ud-conf", default=CABOCHA2UD_DEFAULT_CONF, help="cabocha2ud の変換規則")
    parser.add_argument("--settings", default=",".join(SETTINGS), help=f"評価する設定 ({', '.join(SETTINGS)})")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args()

    settings = [s for s in args.settings.split(",") if s]
    for s in settings:
        if s not in SETTINGS:
            parser.error(f"unknown setting: {s}")
    gold = {
        "suw": os.path.join(args.data_dir, "UD_Japanese-GSD", "ja_gsd-ud-test.conllu"),
        "luw": os.path.join(args.data_dir, "UD_Japanese-GSDLUW", "ja_gsdluw-ud-test.conllu"),
    }
    eval_script = os.path.join(args.data_dir, "conll18_ud_eval.py")
    for p in (*gold.values(), eval_script):
        if not os.path.isfile(p):
            parser.error(f"{p} is not found. Run evaluation/ud_gsd/prepare.py first.")
    ud_eval = load_eval_module(eval_script)
    os.makedirs(args.output_dir, exist_ok=True)

    sents = read_conllu(gold["suw"])
    sent_ids = [s["sent_id"] for s in sents]
    print(f"{len(sents)} sentences", file=sys.stderr)

    nlp = monaka.Pipeline(dic=args.dic, device=args.device, batch_size=args.batch_size)
    nlp.add_pipe("luw", model=args.luw_model, batch_size=args.batch_size)
    nlp.add_pipe("dependency", model=args.dep_model, batch_size=args.batch_size)
    tagger = GoldSUWTagger(args.dic) if any(s != "raw" for s in settings) else None

    results = dict()
    for setting in settings:
        t0 = time.time()
        inputs = make_docs(sents, setting, tagger)
        docs = list(nlp.pipe(inputs, disable=["luw"] if setting == "gold_luw" else ()))
        print(f"{setting}: parsed in {time.time() - t0:.1f}s", file=sys.stderr)
        results[setting] = dict()
        for unit in UNITS:
            outs = monaka.to_conllu(docs, unit=unit, cabocha2ud_conf=args.cabocha2ud_conf, sent_ids=sent_ids)
            missing = [sid for sid, o in zip(sent_ids, outs) if o is None]
            if missing:
                raise RuntimeError(f"cabocha2ud did not convert {len(missing)} sentences: {missing[:5]}")
            pred = os.path.join(args.output_dir, f"pred_{setting}_{unit}.conllu")
            with open(pred, "w", encoding="utf-8") as f:
                for o in outs:
                    f.write(o.rstrip("\n") + "\n\n")
            results[setting][unit] = score(ud_eval, gold[unit], pred)
            print(f"{setting}/{unit}: " + ", ".join(f"{m} {v:.2f}" for m, v in results[setting][unit].items()),
                  file=sys.stderr)

    meta = {"luw_model": args.luw_model, "dep_model": args.dep_model, "dic": args.dic,
            "cabocha2ud_conf": args.cabocha2ud_conf, "sentences": len(sents)}
    with open(os.path.join(args.output_dir, "results.json"), "w", encoding="utf-8") as f:
        json.dump({"config": meta, "results": results}, f, ensure_ascii=False, indent=1)
    md = to_markdown(results, settings)
    with open(os.path.join(args.output_dir, "results.md"), "w", encoding="utf-8") as f:
        f.write(md)
    print(md)


if __name__ == "__main__":
    main()
