Python パイプライン (monaka.dsl)
################################

:py:mod:`monaka.dsl` は、短単位解析・長単位/文節境界解析・文節係り受け解析を、
spaCy に似た書き方で Python から扱うためのライブラリです。
解析器をパイプラインとしてつなぎ、結果を :py:class:`~monaka.dsl.Doc` (文)、
:py:class:`~monaka.dsl.Token` (短単位)、 :py:class:`~monaka.dsl.Span` (長単位)、
:py:class:`~monaka.dsl.Bunsetsu` (文節) のオブジェクトとして参照できます。

.. _dsl-basic:

基本的な使い方
================

:py:func:`~monaka.dsl.load` で標準的なパイプラインを作り、文を渡して解析します。
モデル名を指定した場合、未インストールのモデルは自動でダウンロードされます
(辞書・モデルの置き場所は :ref:`data-dirs` と同じ設定に従います)。

.. code-block:: python

    import monaka.dsl as monaka

    nlp = monaka.load("bccwj_core_bigbird", dic="gendai")
    doc = nlp("今日はいい天気ですね")

    # 短単位
    for token in doc:
        print(token.i, token.text, token.pos, token.lemma, token.reading)

    # 長単位
    for luw in doc.luws:
        print(luw.text, luw.pos, [t.text for t in luw])

    # 文節
    for b in doc.bunsetsu:
        print(b.text, [l.text for l in b.luws])

.. code-block:: text

    今日 は いい 天気 です ね        # 長単位
    今日は いい 天気ですね           # 文節

:py:meth:`~monaka.dsl.Doc.to_table` で、短単位ごとの解析結果を一覧できます。

.. code-block:: python

    print(doc.to_table())

.. code-block:: text

    i  text  pos                   luw                 bunsetsu  rel
    0  今日  名詞-普通名詞-副詞可能  名詞-普通名詞-一般   B
    1  は    助詞-係助詞            助詞-係助詞          I
    ...

.. _dsl-pipeline:

パイプラインの構成
===================

パイプラインは、短単位解析器(トークナイザ)と、その後に順に適用されるコンポーネントからなります。

.. code-block:: text

    テキスト -> [短単位解析 (MeCab + UniDic)] -> Doc -> [luw] -> [dependency] -> [luw_lemma] -> [ud] -> Doc

用意されているコンポーネントは以下の通りです。

.. list-table::
   :header-rows: 1

   * - 名前
     - クラス
     - 内容
     - 主な引数
   * - luw
     - :py:class:`~monaka.dsl.LUWChunker`
     - 長単位の境界・品詞と文節境界の解析(複数モデルのアンサンブル可)
     - ``model`` 、 ``device`` 、 ``batch_size`` 、 ``model_dir``
   * - dependency
     - :py:class:`~monaka.dsl.DependencyParser`
     - 文節係り受け解析(複数モデルのアンサンブル可)。 ``luw`` の後に置きます。extras の ``dep`` が必要です
       (``pip install "monaka[dep]"``)。
     - ``model`` 、 ``device`` 、 ``batch_size`` 、 ``left2right`` 、 ``model_dir``
   * - luw_lemma
     - :py:class:`~monaka.dsl.LUWLemmatizer`
     - 長単位の語彙素推定。 ``luw`` の後に置きます。
     - ``model`` 、 ``device`` 、 ``min_suws`` 、 ``use_pos``
   * - ud
     - :py:class:`~monaka.dsl.UDConverter`
     - 係り受け解析の結果を `cabocha2ud <https://github.com/udjapanese/cabocha2ud>`_ で UD 形式に変換し、
       短単位・長単位の係り受けを参照できるようにします(:ref:`dsl-ud`)。 ``dependency`` の後
       (``luw_lemma`` を使う場合はその後)に置きます。
     - ``unit`` 、 ``cabocha2ud_dir`` 、 ``cabocha2ud_conf``

:py:class:`~monaka.dsl.Pipeline` を直接作って、コンポーネントを追加することもできます。

.. code-block:: python

    from monaka.dsl import Pipeline

    nlp = Pipeline(dic="wabun", device="0")            # 中古和文の UniDic、GPU 0 番
    nlp.add_pipe("luw", model="heian_all_bigbird")
    nlp.add_pipe("dependency", model="dep_genji_bccwj_attn")

    print(nlp.pipe_names)    # ['luw', 'dependency']

``load`` でも、係り受け解析や語彙素推定のモデルを指定できます。

.. code-block:: python

    nlp = monaka.load("bccwj_core_bigbird", dic="gendai",
                      dep_model="dep_bccwj_bert_attn", lemma_model="/path/to/lemma_model",
                      device="cpu")

``Pipeline`` 、 ``load`` の主な引数は以下の通りです。

.. list-table::
   :header-rows: 1

   * - 引数
     - 説明
   * - ``dic``
     - 短単位解析に用いる UniDic 辞書名、または辞書フォルダへのパス
   * - ``dic_dir``
     - 辞書置き場(省略時は環境変数 ``MONAKA_DIC_DIR`` 、なければ ``~/.cache/monaka``)
   * - ``model_dir``
     - モデル置き場(省略時は環境変数 ``MONAKA_MODEL_DIR`` 、なければ ``~/.cache/monaka``)
   * - ``device``
     - ``"cpu"`` 、または GPU 番号。 ``add_pipe`` で個別に指定しなかったコンポーネントに使われます。
   * - ``batch_size``
     - ``Pipeline`` では :py:meth:`~monaka.dsl.Pipeline.pipe` で一度にコンポーネントへ渡す文数(既定 64)、
       ``load`` では推論時のバッチサイズ(既定 8)

コンポーネントの操作
---------------------

.. code-block:: python

    nlp.add_pipe("luw", model="bccwj_core_bigbird_cv0", name="luw_cv0")   # 名前を変えて追加
    nlp.add_pipe(my_func, before="dependency")                           # 位置を指定して追加
    nlp.get_pipe("luw")                                                  # 取得
    nlp.replace_pipe("luw", "luw", model="bccwj_core_bigbird_cv1")       # 置き換え
    nlp.remove_pipe("luw_cv0")                                           # 削除

    # 一時的に無効化
    with nlp.select_pipes(disable="dependency"):
        doc = nlp("今日はいい天気ですね")

    # この呼び出しだけ無効化
    doc = nlp("今日はいい天気ですね", disable=["dependency"])

.. _dsl-pipe:

複数文の解析
=============

:py:meth:`~monaka.dsl.Pipeline.pipe` に文のリスト(やジェネレータ)を渡すと、
各コンポーネントがまとめて推論するため、1文ずつ ``nlp(...)`` を呼ぶより高速です。
結果は入力と同じ順に返されます。

.. code-block:: python

    with open("input.txt") as f:
        for doc in nlp.pipe((line.strip() for line in f), batch_size=64):
            print(doc.format("bunsetsu-split"))

Monaka は1文単位で解析します。長い文章は文に分割してから渡してください。

短単位解析済みのデータ
-----------------------

短単位解析を自分で行った場合は、 :py:class:`~monaka.dsl.Doc` を作って渡すと、トークナイザを使わずに解析します。
長単位解析の精度のため、短単位品詞(UniDic 形式)も与えてください。

.. code-block:: python

    from monaka.dsl import Doc

    doc = Doc(["今日", "は", "いい", "天気", "です", "ね"],
              pos=["名詞-普通名詞-副詞可能", "助詞-係助詞", "形容詞-非自立可能-形容詞",
                   "名詞-普通名詞-一般", "助動詞-助動詞-デス", "助詞-終助詞"])
    doc = nlp(doc)

.. _dsl-reference:

解析結果の参照
===============

Doc
----

.. list-table::
   :header-rows: 1

   * - 属性・メソッド
     - 内容
   * - ``doc.text``
     - 文
   * - ``for t in doc`` / ``doc[i]`` / ``len(doc)``
     - 短単位(:py:class:`~monaka.dsl.Token`)
   * - ``doc[i:j]``
     - 短単位の範囲(:py:class:`~monaka.dsl.Span`)
   * - ``doc.luws``
     - 長単位のリスト
   * - ``doc.bunsetsu`` ( ``doc.chunks`` )
     - 文節のリスト
   * - ``doc.root``
     - 係り受けの根となる文節
   * - ``doc.to_conllu(unit)`` 、 ``doc.ud_units``
     - ``ud`` で変換した UD 形式(CoNLL-U)のテキスト、変換した単位(``"suw"`` / ``"luw"``)
   * - ``doc.user_data``
     - 独自コンポーネントなどが自由に使える辞書

Token (短単位)
---------------

.. list-table::
   :header-rows: 1

   * - 属性
     - 内容
   * - ``text`` 、 ``i`` 、 ``idx``
     - 表層形、文頭からの番号、文頭からの文字位置
   * - ``pos``
     - 短単位品詞(``名詞-普通名詞-一般`` の形式)
   * - ``lemma`` 、 ``reading`` 、 ``pron`` 、 ``orth_base`` 、 ``ctype`` 、 ``cform`` 、 ``goshu``
     - UniDic の語彙素、語彙素読み、発音形、書字形基本形、活用型、活用形、語種
   * - ``feature`` 、 ``feat(name)``
     - MeCab の素性そのもの、名前(:py:data:`~monaka.dsl.UNIDIC_FIELDS`)か位置で取り出した素性
   * - ``luw`` 、 ``bunsetsu``
     - この短単位を含む長単位、文節
   * - ``is_luw_start`` 、 ``is_bunsetsu_start``
     - 長単位・文節の先頭か
   * - ``rel`` 、 ``is_bunsetsu_head``
     - 係り受け解析による単語単位のラベル、文節の主辞か
   * - ``dep`` ( ``dep_`` ) 、 ``head`` 、 ``children`` 、 ``lefts`` 、 ``rights`` 、 ``ancestors`` 、 ``subtree`` 、 ``is_root``
     - 短単位の UD の係り受け(``ud`` で変換した場合。 :ref:`dsl-ud`)
   * - ``upos`` 、 ``xpos`` 、 ``feats`` ( ``morph`` )
     - 短単位の UD の UPOS、XPOS、FEATS

UniDic の素性の並びは辞書によって異なることがあります。
その場合は ``token.feature`` や ``token.feat(位置)`` で直接参照してください。

Span (長単位) / Bunsetsu (文節)
--------------------------------

.. list-table::
   :header-rows: 1

   * - 属性
     - 内容
   * - ``text`` 、 ``start`` 、 ``end`` 、 ``start_char`` 、 ``end_char``
     - 表層形、短単位の範囲、文字位置の範囲
   * - ``for t in span`` / ``span.tokens``
     - 含まれる短単位
   * - ``pos`` ( ``label`` )
     - 長単位品詞(長単位のみ)
   * - ``lemma``
     - 語彙素。 ``luw_lemma`` で推定した長単位語彙素、なければ短単位語彙素の連結
   * - ``bunsetsu.luws``
     - 文節に含まれる長単位
   * - ``bunsetsu.head`` 、 ``bunsetsu.dep`` 、 ``bunsetsu.children``
     - 係り先の文節(根は ``None``)、係り受け関係ラベル(根は ``root``)、この文節に係る文節
   * - ``bunsetsu.head_token``
     - 文節の主辞の短単位(係り受け解析で推定した主辞。推定しないモデルでは品詞から決めた主辞)
   * - ``bunsetsu.ancestors`` 、 ``bunsetsu.subtree``
     - 係り先をたどった文節、この文節を根とする部分木の文節
   * - ``luw.dep`` ( ``dep_`` ) 、 ``luw.head`` 、 ``luw.children`` 、 ``luw.ancestors`` 、 ``luw.subtree`` 、 ``luw.is_root``
     - 長単位の UD の係り受け(``ud`` で長単位を変換した場合。 :ref:`dsl-ud`)
   * - ``luw.upos`` 、 ``luw.feats``
     - 長単位の UD の UPOS、FEATS
   * - ``span.root``
     - 範囲の根の短単位(短単位の UD で、係り先が範囲の外にある最初の短単位)

係り受け解析の結果は以下のように参照できます。

.. code-block:: python

    nlp = monaka.load("bccwj_core_bigbird", dep_model="dep_bccwj_bert_attn")
    doc = nlp("今日はいい天気ですね")
    for b in doc.bunsetsu:
        print(b.text, "->", b.head.text if b.head else "ROOT", b.dep, b.head_token.text)

.. code-block:: text

    今日は -> 天気ですね dep 今日
    いい -> 天気ですね dep いい
    天気ですね -> ROOT root 天気

公開している係り受け解析モデルは係り先のみを推定し、係り受け関係のラベルは推定しません
(根以外は ``dep``。 :ref:`dependency-parsing` を参照)。

.. _dsl-ud:

UD の係り受け(短単位・長単位)
-------------------------------

``ud`` コンポーネントを加えると、文節係り受けの結果を `cabocha2ud <https://github.com/udjapanese/cabocha2ud>`_ で
UD 形式に変換し、spaCy と同じように短単位(``Token``)と長単位(``doc.luws`` の要素)の
係り先(``head``)、依存関係ラベル(``dep``)、UPOS(``upos``)などを参照できます。
cabocha2ud は初めて使うときに自動でインストールされます(:ref:`dependency-parsing` を参照)。

.. code-block:: python

    nlp = monaka.load("bccwj_core_bigbird", dep_model="dep_bccwj_bert_attn", ud=True)
    # または nlp.add_pipe("ud")  (unit="suw" / "luw" で単位を限定できます)

    doc = nlp("東京都立大学に行った。")
    for t in doc:          # 短単位
        print(t.text, t.upos, t.dep, t.head.text if t.head else "ROOT")
    for l in doc.luws:     # 長単位
        print(l.text, l.upos, l.dep, l.head.text if l.head else "ROOT")

.. code-block:: text

    東京 PROPN compound 大学
    都 NOUN compound 大学
    立 NOUN compound 大学
    大学 NOUN obl 行っ
    に ADP case 大学
    行っ VERB root ROOT
    た AUX aux 行っ
    。 PUNCT punct 行っ
    東京都立大学 PROPN obl 行っ
    に ADP case 東京都立大学
    行っ VERB root ROOT
    た AUX aux 行っ
    。 PUNCT punct 行っ

- ラベルと品詞は cabocha2ud の規則(既定は BCCWJ 用。 ``cabocha2ud_conf`` で変更可)で付きます。
- spaCy と異なり、根の ``head`` は ``None`` です(``Bunsetsu.head`` と同じ)。根かどうかは ``is_root`` で判定できます。
- 長単位以外の範囲(``doc[i:j]`` や文節)の ``dep`` 、 ``head`` 、 ``upos`` は、範囲の根の短単位(``span.root``)のものです。
  文節の ``dep`` 、 ``head`` は従来どおり文節係り受けの結果です。
- cabocha2ud は文節境界や空白をまたぐ長単位を分けて変換することがあります。その場合、長単位の ``dep`` 、 ``head`` は、
  分けられた語のうち係り先が長単位の外にある語のものです。
- 空白の短単位は UD の語にならないため、 ``dep`` 、 ``head`` は ``None`` です。
- :py:meth:`~monaka.dsl.Pipeline.pipe` では、まとめて渡された文を単位ごとに cabocha2ud を 1 回だけ実行して変換します。
- 変換結果は ``to_dict`` / ``to_json`` に含まれ、 ``from_dict`` / ``from_json`` で復元した Doc でも参照できます。

.. _dsl-output:

出力と保存
===========

:py:meth:`~monaka.dsl.Doc.format` で、 ``monaka parse --output-format`` と同じ形式の文字列にできます。
``node_format`` などの引数もそのまま渡せます。
係り受け解析を行った場合は ``conllu`` (UD 形式)と ``cabocha`` で係り受けを含めて出力します。
``conllu`` は `cabocha2ud <https://github.com/udjapanese/cabocha2ud>`_ で変換し(準備は :ref:`dependency-parsing` を参照)、
``unit`` で語の単位を短単位(``"suw"``、デフォルト)か長単位(``"luw"``)から選べます。
多くの文を変換する場合は、cabocha2ud を 1 回だけ実行する :py:func:`~monaka.dsl.to_conllu` のほうが速くなります。
cabocha2ud を使わない簡易な変換(短単位のみ)は ``ud`` です。

.. code-block:: python

    doc.format("bunsetsu-split")     # '今日は いい 天気ですね'
    doc.format("mecab", node_format="%m\t%l\t%b\n", eos_format="EOS\n")
    doc.format("conllu")             # 係り受け解析後のみ。短単位の UD
    doc.format("conllu", unit="luw") # 長単位の UD
    doc.format("conllu", cabocha2ud_conf="gsd")  # BCCWJ 以外の変換規則 (既定は "bccwj")

    docs = list(nlp.pipe(sentences))
    for out in monaka.to_conllu(docs, unit="luw"):   # まとめて変換 (変換できなかった文は None)
        print(out, end="\n\n")

:py:meth:`~monaka.dsl.Doc.to_dict` / :py:meth:`~monaka.dsl.Doc.to_json` で辞書・JSON にでき、
:py:meth:`~monaka.dsl.Doc.from_dict` / :py:meth:`~monaka.dsl.Doc.from_json` で元に戻せます。
キーは Monaka の JSON-L 出力(``tokens`` 、 ``pos`` 、 ``luw`` 、 ``chunk`` など)に準じます。

.. code-block:: python

    import json
    from monaka.dsl import Doc

    with open("out.jsonl", "w") as f:
        for doc in nlp.pipe(sentences):
            print(doc.to_json(), file=f)

    with open("out.jsonl") as f:
        docs = [Doc.from_json(line) for line in f]

.. _dsl-custom:

独自コンポーネント
===================

Doc を受け取って Doc を返す関数を :py:func:`~monaka.dsl.component` で登録すると、
名前でパイプラインに追加できます。関数を直接 ``add_pipe`` に渡すこともできます。

.. code-block:: python

    import monaka.dsl as monaka

    @monaka.component("noun_luws")
    def noun_luws(doc):
        doc.user_data["nouns"] = [l.text for l in doc.luws if l.pos.startswith("名詞")]
        return doc

    nlp = monaka.load("bccwj_core_bigbird")
    nlp.add_pipe("noun_luws", after="luw")
    print(nlp("今日はいい天気ですね").user_data["nouns"])   # ['今日', '天気']

設定を受け取るコンポーネントや、まとめて処理するコンポーネントは、
:py:class:`~monaka.dsl.Component` を継承して作ります。
``add_pipe`` のキーワード引数がコンストラクタに渡され、 ``pipe`` を実装するとバッチで処理できます。

.. code-block:: python

    @monaka.component("tagger")
    class MyTagger(monaka.Component):
        def __init__(self, label: str = "X"):
            self.label = label

        def __call__(self, doc):
            doc.user_data["tag"] = self.label
            return doc

    nlp.add_pipe("tagger", label="Y")

解析結果を書き込む場合は :py:meth:`~monaka.dsl.Doc.set_annotations` を使います
(長単位ラベルは先頭が長単位品詞・それ以外が ``*`` 、文節ラベルは ``B`` / ``I``)。
