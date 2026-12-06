"""サンプル入力 (sample.csv / sample.tsv / sample.xlsx) を作る

* sample.tsv  : predict-bccwj にそのまま渡せる、見出し行のない TSV (列は monaka.cli.SUW_LIST の順)
* sample.csv  : 見出し行つきの CSV
* sample.xlsx : 見出し行つきの Excel

    python protool/samples/make_samples.py
"""
import csv
import os

import pandas as pd

from monaka.cli import SUW_LIST

HERE = os.path.dirname(os.path.abspath(__file__))

# (書字形, 読み, 語彙素, 品詞, 活用型, 活用形, 語種)
SENTENCES = [
    [
        ("国立", "コクリツ", "国立", "名詞-普通名詞-一般", "", "", "漢"),
        ("国語", "コクゴ", "国語", "名詞-普通名詞-一般", "", "", "漢"),
        ("研究", "ケンキュウ", "研究", "名詞-普通名詞-サ変可能", "", "", "漢"),
        ("所", "ショ", "所", "接尾辞-名詞的-一般", "", "", "漢"),
        ("で", "デ", "で", "助詞-格助詞", "", "", "和"),
        ("言語", "ゲンゴ", "言語", "名詞-普通名詞-一般", "", "", "漢"),
        ("資源", "シゲン", "資源", "名詞-普通名詞-一般", "", "", "漢"),
        ("を", "ヲ", "を", "助詞-格助詞", "", "", "和"),
        ("作っ", "ツクッ", "作る", "動詞-一般", "五段-ラ行", "連用形-促音便", "和"),
        ("て", "テ", "て", "助詞-接続助詞", "", "", "和"),
        ("いる", "イル", "居る", "動詞-非自立可能", "上一段-ア行", "終止形-一般", "和"),
        ("。", "", "。", "補助記号-句点", "", "", "記号"),
    ],
    [
        ("東京", "トウキョウ", "トウキョウ", "名詞-固有名詞-地名-一般", "", "", "固"),
        ("都", "ト", "都", "接尾辞-名詞的-一般", "", "", "漢"),
        ("に", "ニ", "に", "助詞-格助詞", "", "", "和"),
        ("住ん", "スン", "住む", "動詞-一般", "五段-マ行", "連用形-撥音便", "和"),
        ("で", "デ", "て", "助詞-接続助詞", "", "", "和"),
        ("い", "イ", "居る", "動詞-非自立可能", "上一段-ア行", "連用形-一般", "和"),
        ("ます", "マス", "ます", "助動詞", "助動詞-マス", "終止形-一般", "和"),
        ("。", "", "。", "補助記号-句点", "", "", "記号"),
    ],
    [
        ("新しい", "アタラシイ", "新しい", "形容詞-一般", "形容詞", "連体形-一般", "和"),
        ("辞書", "ジショ", "辞書", "名詞-普通名詞-一般", "", "", "漢"),
        ("を", "ヲ", "を", "助詞-格助詞", "", "", "和"),
        ("使用", "シヨウ", "使用", "名詞-普通名詞-サ変可能", "", "", "漢"),
        ("し", "シ", "為る", "動詞-非自立可能", "サ行変格", "連用形-一般", "和"),
        ("た", "タ", "た", "助動詞", "助動詞-タ", "終止形-一般", "和"),
        ("。", "", "。", "補助記号-句点", "", "", "記号"),
    ],
]


def rows():
    start = 0
    for sent in SENTENCES:
        for i, (orth, reading, lemma, pos, ctype, cform, wtype) in enumerate(sent):
            end = start + len(orth) * 10
            d = {k: "" for k in SUW_LIST}
            d.update({
                "file(S)": "SAMPLE_01", "start(S)": str(start), "end(S)": str(end),
                "boundary(S)": "B" if i == 0 else "I",
                "orthToken(S)": orth, "reading(S)": reading, "lemma(S)": lemma, "pos(S)": pos,
                "sysCType(S)": ctype, "cForm(S)": cform, "pronToken(S)": reading, "kana(S)": reading,
                "orthBase(S)": orth, "wType(S)": wtype, "originalText(S)": orth,
            })
            yield [d[k] for k in SUW_LIST]
            start = end


def main():
    data = list(rows())
    with open(os.path.join(HERE, "sample.tsv"), "w", encoding="utf-8", newline="") as f:
        csv.writer(f, delimiter="\t", lineterminator="\n").writerows(data)
    with open(os.path.join(HERE, "sample.csv"), "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(SUW_LIST)
        w.writerows(data)
    pd.DataFrame(data, columns=SUW_LIST).to_excel(os.path.join(HERE, "sample.xlsx"), index=False)


if __name__ == "__main__":
    main()
