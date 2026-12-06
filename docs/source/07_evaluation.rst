モデルの評価
############

.. _evaluation-ud-gsd:

UD_Japanese-GSD による係り受け解析の評価
========================================

`UD_Japanese-GSD <https://github.com/UniversalDependencies/UD_Japanese-GSD>`_ (短単位) と、
同じ文を長単位で区切った `UD_Japanese-GSDLUW <https://github.com/UniversalDependencies/UD_Japanese-GSDLUW>`_ の
テストセット (543 文) で、Monaka の UD 形式の出力 (:ref:`dependency-parsing`) を評価しました。
BCCWJ で学習したモデルを、分野の異なる GSD (Wikipedia などの文) に適用した結果です。

評価の条件
----------

.. list-table::
   :header-rows: 0

   * - 長単位・文節解析モデル
     - ``bccwj_core_bigbird_cv0`` (``bccwj_core_bigbird`` の 3 モデルのうち 1 つ)
   * - 係り受け解析モデル
     - ``dep_bccwj_bert_attn`` (3 モデルのアンサンブル)
   * - 短単位解析
     - MeCab + UniDic (``gendai``)
   * - UD への変換
     - cabocha2ud (コミット 77ad20b) の BCCWJ 用の規則 (``conf/bccwj_<単位>_args.yaml``)
   * - 評価
     - `CoNLL 2018 shared task <https://universaldependencies.org/conll18/evaluation.html>`_ の評価スクリプト
       ``conll18_ud_eval.py`` の F1

短単位 (suw) の出力は UD_Japanese-GSD と、長単位 (luw) の出力は UD_Japanese-GSDLUW と比べます。
入力として何を正解で与えるかを変えて、3 つの設定で評価しました。

.. list-table::
   :header-rows: 1

   * - 設定
     - 与えるもの
     - 推定するもの
   * - 生テキスト
     - 文 (``# text``)
     - 短単位・長単位・文節・係り受けのすべて
   * - 正解の短単位
     - 正解の短単位分割
     - 長単位・文節・係り受け
   * - 正解の短単位・長単位・文節
     - 正解の短単位分割と、長単位・文節の境界 (GSD の MISC 列の ``LUWBILabel`` 、 ``LUWPOS`` 、 ``BunsetuBILabel``)
     - 係り受けのみ

正解の短単位分割を与える場合は、MeCab の部分解析モード (``-p``) で正解の短単位境界を固定して、
UniDic の素性を文脈の中で付けます。品詞も正解の XPOS ではなく MeCab の結果を使います。

結果
----

.. list-table::
   :header-rows: 1

   * - 指標
     - 生テキスト (suw)
     - 生テキスト (luw)
     - 正解の短単位 (suw)
     - 正解の短単位 (luw)
     - 正解の短単位・長単位・文節 (suw)
     - 正解の短単位・長単位・文節 (luw)
   * - Words
     - 98.72
     - 98.66
     - 100.00
     - 98.82
     - 100.00
     - 100.00
   * - UPOS
     - 96.87
     - 96.51
     - 97.89
     - 96.60
     - 98.07
     - 99.99
   * - Lemmas
     - 98.13
     - 93.14
     - 99.17
     - 93.29
     - 99.17
     - 94.34
   * - UAS
     - 92.55
     - 92.53
     - 94.62
     - 92.79
     - 95.99
     - 96.42
   * - LAS
     - 91.50
     - 91.36
     - 93.48
     - 91.58
     - 94.94
     - 96.23
   * - CLAS
     - 87.74
     - 86.14
     - 90.38
     - 86.45
     - 91.96
     - 91.63
   * - MLAS
     - 86.59
     - 84.41
     - 88.89
     - 84.67
     - 90.64
     - 91.39
   * - BLEX
     - 87.22
     - 76.56
     - 89.46
     - 76.80
     - 91.04
     - 81.36

* 公開している係り受け解析モデルは係り先のみを推定しますが、UD の品詞と係り受け関係のラベルは cabocha2ud が規則で付けるため、
  LAS は UAS より 1 ポイントほど低いだけです。
* 短単位の LAS は、生テキストからの 91.50 が、正解の短単位を与えると 93.48、さらに長単位・文節の境界を与えると 94.94 になります。
  短単位分割の誤りで約 2 ポイント、長単位・文節境界の誤りで約 1.5 ポイント下がっています。
* 長単位の語彙素 (Lemmas 、 BLEX) が低いのは、長単位の語彙素を短単位から作っているためです
  (:py:class:`~monaka.predictor.ExCabochaDepEncoder`)。長単位語彙素推定 (``luw_lemma``) を使うと変わる可能性があります。
* 正解の UD_Japanese-GSD も cabocha2ud で文節係り受けから変換されています。そのため、この評価は主に、
  分割・文節・文節の係り先の精度を表しています。
* cabocha2ud の BCCWJ 用 (``bccwj``) と GSD 用 (``gsd``) の規則では、この評価の出力は一致しました
  (違いは空白の扱いと複数の根の処理で、この入力では効きません)。

参考: cabocha2ud を使わない簡易な変換 (``ud``、生テキスト、短単位) では、UAS 70.10 、 LAS 3.63 です
(品詞は UniDic のまま、係り受け関係は ``dep`` のため、UPOS と LAS はほぼ 0 になります)。

評価の再現
----------

評価スクリプトは、リポジトリの ``evaluation/ud_gsd/`` にあります。
``prepare.py`` が、評価に使った版の UD_Japanese-GSD と UD_Japanese-GSDLUW (CC BY-SA 4.0) と、
評価スクリプト ``conll18_ud_eval.py`` (MPL 2.0) を ``evaluation/ud_gsd/data/`` に取得します (git が必要です)。

.. code-block:: sh

    pip install "monaka[dep]"
    python evaluation/ud_gsd/prepare.py
    python evaluation/ud_gsd/evaluate_gsd.py                       # 上の表の条件 (3 つの設定すべて)
    python evaluation/ud_gsd/evaluate_gsd.py --luw-model bccwj_core_bigbird --device 0   # アンサンブル、GPU 0
    python evaluation/ud_gsd/evaluate_gsd.py --settings gold_luw    # 設定を選ぶ (raw, gold_suw, gold_luw)

解析結果 (``pred_<設定>_<単位>.conllu``) と評価結果 (``results.json`` 、 ``results.md``) は
``evaluation/ud_gsd/output/`` に出力されます。CPU では 1 つの設定に 4 分ほどかかります。

.. _evaluation-ud-bccwj:

UD_Japanese-BCCWJ による係り受け解析の評価
==========================================

`UD_Japanese-BCCWJ <https://github.com/UniversalDependencies/UD_Japanese-BCCWJ>`_ (短単位) と、
同じ文を長単位で区切った `UD_Japanese-BCCWJLUW <https://github.com/UniversalDependencies/UD_Japanese-BCCWJLUW>`_ の
2.10 版 (UD_Japanese-BCCWJ-2.10-20220822) のテストセット (7,881 文) で、GSD と同じ方法で評価しました。
モデルの学習と同じ BCCWJ の文に適用した結果です。

評価の条件と 3 つの設定は :ref:`evaluation-ud-gsd` と同じです。正解の長単位・文節の境界は、BCCWJ の MISC 列の
``LUWBILabel`` 、 ``LUWPOS`` 、 ``BunsetuBILabel`` から与えます。

結果
----

.. list-table::
   :header-rows: 1

   * - 指標
     - 生テキスト (suw)
     - 生テキスト (luw)
     - 正解の短単位 (suw)
     - 正解の短単位 (luw)
     - 正解の短単位・長単位・文節 (suw)
     - 正解の短単位・長単位・文節 (luw)
   * - Words
     - 99.41
     - 99.22
     - 100.00
     - 99.47
     - 100.00
     - 100.00
   * - UPOS
     - 98.76
     - 98.64
     - 99.08
     - 98.73
     - 99.16
     - 100.00
   * - Lemmas
     - 97.49
     - 92.69
     - 97.13
     - 92.99
     - 97.13
     - 93.34
   * - UAS
     - 95.38
     - 94.31
     - 95.71
     - 94.31
     - 96.98
     - 96.29
   * - LAS
     - 93.84
     - 92.36
     - 94.04
     - 92.36
     - 95.40
     - 94.66
   * - CLAS
     - 90.32
     - 86.27
     - 90.45
     - 86.19
     - 92.25
     - 89.27
   * - MLAS
     - 89.44
     - 85.28
     - 89.37
     - 85.15
     - 91.23
     - 88.83
   * - BLEX
     - 87.55
     - 75.55
     - 86.33
     - 75.55
     - 87.91
     - 78.05

* 生テキストからの短単位の LAS は 93.84 で、GSD (91.50) より 2 ポイントほど高くなります。
  主な違いは短単位の分割と品詞で (Words 99.41 、 UPOS 98.76)、BCCWJ では MeCab + UniDic の短単位解析がほぼ正確です。
  そのため、正解の短単位を与えても LAS は 0.2 ポイントしか上がりません。
* 長単位・文節の境界を与えると、短単位の LAS はさらに 1.4 ポイント上がります。
* 長単位・文節解析モデル ``bccwj_core_bigbird`` は BCCWJ のコアデータで学習しているため、
  このテストセットの文を学習に含んでいる可能性があります。長単位・文節に関わる値は高めに出ている可能性があります。
  係り受け解析モデル ``dep_bccwj_bert_attn`` は UD_Japanese-BCCWJ の学習データ (train) で学習しており、
  テストセットは学習に使っていません。

評価の再現
----------

UD_Japanese-BCCWJ と UD_Japanese-BCCWJLUW は、表層形 (出現形) を含むデータを得るのに
BCCWJ の利用申請が必要なため、評価スクリプトでは取得しません。
入手したデータ (``ja_bccwj-ud-test.conllu`` と ``ja_bccwjluw-ud-test.conllu`` を含むフォルダ) を
``--data-dir`` で指定します (フォルダの中を再帰的に探します)。評価スクリプト ``conll18_ud_eval.py`` は
GSD の評価と共通で、なければ ``evaluation/ud_gsd/data/`` に取得します。

.. code-block:: sh

    pip install "monaka[dep]"
    python evaluation/ud_bccwj/evaluate_bccwj.py --data-dir /path/to/data            # 上の表の条件
    python evaluation/ud_bccwj/evaluate_bccwj.py --data-dir /path/to/data --device mps --reuse-docs

解析結果 (``pred_<設定>_<単位>.conllu``) 、評価結果 (``results.json`` 、 ``results.md``) と、
解析した文書 (``docs_<設定>.pkl``) は ``evaluation/ud_bccwj/output/`` に出力されます。
``--reuse-docs`` を付けると、保存した文書があれば解析し直さずに UD への変換と評価だけを行います。
文数が多いため、Apple M2 の GPU (``--device mps``) で 1 つの設定に 40 分から 1 時間ほどかかります。
