# -*- coding: utf-8 -*-
"""UD_Japanese-BCCWJ のテストセットで、Monaka の解析結果 (UD 形式) を評価する

UD_Japanese-GSD の評価 (evaluation/ud_gsd/evaluate_gsd.py) と同じ方法で、
短単位 (suw) は UD_Japanese-BCCWJ、長単位 (luw) は UD_Japanese-BCCWJLUW のテストセットと比べる。

UD_Japanese-BCCWJ / BCCWJLUW は、表層形を含むデータの配布に BCCWJ の利用申請が必要なため、
GSD のように自動では取得しない。入手したデータ (ja_bccwj-ud-test.conllu と ja_bccwjluw-ud-test.conllu を
含むフォルダ) を --data-dir に置くか指定する。評価スクリプト conll18_ud_eval.py は GSD の評価と共通で、
なければ evaluation/ud_gsd/data/ に取得する。

使い方:
    python evaluation/ud_bccwj/evaluate_bccwj.py --data-dir /path/to/data [--luw-model bccwj_core_bigbird_cv0]

設定 (--settings で選ぶ):
    raw       : 生テキスト (# text) から、短単位・長単位・文節・係り受けをすべて推定する
    gold_suw  : 正解の短単位分割を与え、長単位・文節・係り受けを推定する
    gold_luw  : 正解の短単位・長単位・文節境界を与え、係り受けだけを推定する

出力 (--output-dir):
    pred_<設定>_<単位>.conllu   解析結果
    results.json, results.md    評価結果
    docs_<設定>.pkl             解析した文書 (--reuse-docs で、解析し直さずに変換と評価だけをやり直せる)
"""

import argparse
import glob
import json
import os
import pickle
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
GSD_DIR = os.path.join(HERE, "..", "ud_gsd")
sys.path.insert(0, GSD_DIR)

import monaka.dsl as monaka  # noqa: E402
from monaka.ud_util import CABOCHA2UD_DEFAULT_CONF  # noqa: E402

import prepare as gsd_prepare  # noqa: E402
from evaluate_gsd import (SETTINGS, UNITS, GoldSUWTagger, load_eval_module, make_docs,  # noqa: E402
                          read_conllu, score, to_markdown)

GOLD_FILES = {"suw": "ja_bccwj-ud-{split}.conllu", "luw": "ja_bccwjluw-ud-{split}.conllu"}


def find_gold(data_dir: str, unit: str, split: str) -> str:
    """data_dir 以下から正解の CoNLL-U を探す (UD_Japanese-BCCWJ-2.10-20220822/ のような版つきのフォルダも可)"""
    name = GOLD_FILES[unit].format(split=split)
    found = sorted(glob.glob(os.path.join(data_dir, "**", name), recursive=True))
    if not found:
        raise FileNotFoundError(f"{name} is not found in {data_dir}")
    return found[0]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", default=os.path.join(HERE, "data"),
                        help="UD_Japanese-BCCWJ と UD_Japanese-BCCWJLUW を置いたフォルダ")
    parser.add_argument("--eval-data-dir", default=os.path.join(GSD_DIR, "data"),
                        help="評価スクリプト conll18_ud_eval.py の置き場 (GSD の評価と共通)")
    parser.add_argument("--output-dir", default=os.path.join(HERE, "output"))
    parser.add_argument("--split", default="test", choices=("test", "dev"), help="評価に使う分割")
    parser.add_argument("--luw-model", default="bccwj_core_bigbird_cv0",
                        help="長単位・文節解析モデル (bccwj_core_bigbird で 3 モデルのアンサンブル)")
    parser.add_argument("--dep-model", default="dep_bccwj_bert_attn", help="係り受け解析モデル")
    parser.add_argument("--dic", default="gendai", help="UniDic 辞書")
    parser.add_argument("--cabocha2ud-conf", default=CABOCHA2UD_DEFAULT_CONF, help="cabocha2ud の変換規則")
    parser.add_argument("--settings", default=",".join(SETTINGS), help=f"評価する設定 ({', '.join(SETTINGS)})")
    parser.add_argument("--limit", type=int, default=0, help="先頭から評価する文数 (0 はすべて。動作確認用)")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--reuse-docs", action="store_true",
                        help="output-dir に保存した解析結果 (docs_<設定>.pkl) があれば、解析し直さずに使う")
    args = parser.parse_args()

    settings = [s for s in args.settings.split(",") if s]
    for s in settings:
        if s not in SETTINGS:
            parser.error(f"unknown setting: {s}")
    try:
        gold = {u: find_gold(args.data_dir, u, args.split) for u in UNITS}
    except FileNotFoundError as e:
        parser.error(str(e))
    os.makedirs(args.eval_data_dir, exist_ok=True)
    gsd_prepare.fetch_eval_script(args.eval_data_dir)
    ud_eval = load_eval_module(os.path.join(args.eval_data_dir, "conll18_ud_eval.py"))
    os.makedirs(args.output_dir, exist_ok=True)

    sents = read_conllu(gold["suw"])
    if args.limit > 0:
        # 正解も同じ文に絞る (sent_id で対応づける)
        sents = sents[:args.limit]
        keep = {s["sent_id"] for s in sents}
        for u in UNITS:
            path = os.path.join(args.output_dir, f"gold_{u}.conllu")
            with open(gold[u], encoding="utf-8") as f, open(path, "w", encoding="utf-8") as out:
                for block in f.read().split("\n\n"):
                    sid = next((l[len("# sent_id = "):].strip() for l in block.split("\n")
                                if l.startswith("# sent_id = ")), None)
                    if sid in keep:
                        out.write(block.strip("\n") + "\n\n")
            gold[u] = path
    sent_ids = [s["sent_id"] for s in sents]
    print(f"{len(sents)} sentences ({gold['suw']})", file=sys.stderr)

    nlp = monaka.Pipeline(dic=args.dic, device=args.device, batch_size=args.batch_size)
    nlp.add_pipe("luw", model=args.luw_model, batch_size=args.batch_size)
    nlp.add_pipe("dependency", model=args.dep_model, batch_size=args.batch_size)
    tagger = GoldSUWTagger(args.dic) if any(s != "raw" for s in settings) else None

    results = dict()
    for setting in settings:
        cache = os.path.join(args.output_dir, f"docs_{setting}.pkl")
        if args.reuse_docs and os.path.exists(cache):
            with open(cache, "rb") as f:
                docs = pickle.load(f)
            print(f"{setting}: loaded {cache}", file=sys.stderr)
        else:
            t0 = time.time()
            inputs = make_docs(sents, setting, tagger)
            docs = list(nlp.pipe(inputs, disable=["luw"] if setting == "gold_luw" else ()))
            print(f"{setting}: parsed in {time.time() - t0:.1f}s", file=sys.stderr)
            try:
                with open(cache, "wb") as f:
                    pickle.dump(docs, f)
            except Exception as e:  # 保存できなくても評価は続ける
                print(f"could not save {cache}: {e}", file=sys.stderr)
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
                  file=sys.stderr, flush=True)

    meta = {"luw_model": args.luw_model, "dep_model": args.dep_model, "dic": args.dic,
            "cabocha2ud_conf": args.cabocha2ud_conf, "split": args.split, "sentences": len(sents)}
    with open(os.path.join(args.output_dir, "results.json"), "w", encoding="utf-8") as f:
        json.dump({"config": meta, "results": results}, f, ensure_ascii=False, indent=1)
    md = to_markdown(results, settings)
    with open(os.path.join(args.output_dir, "results.md"), "w", encoding="utf-8") as f:
        f.write(md)
    print(md)


if __name__ == "__main__":
    main()
