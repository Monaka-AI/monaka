.. Monaka documentation master file, created by
   sphinx-quickstart on Mon Sep 21 14:16:38 2026.
   You can adapt this file completely to your liking, but it should at least
   contain the root `toctree` directive.

長単位・文節・係り受け解析器 Monaka
####################################

Monakaは長単位・文節境界解析、長単位語彙素（見出し語）解析、文節係り受け解析を実現する解析器です。
特徴は以下の通りです。

* 日本語を対象とした人文系研究での利活用を想定し、階層性を維持した解析結果を出力する
* 日本語に対して通時的に動作する

ソースコードは https://github.com/Monaka-AI/monaka 、学習済みモデルは https://github.com/Monaka-AI/datastore で公開しています。

解析の単位は次の 4 つで、それぞれ入れ子(階層)になっています。

.. list-table::
   :header-rows: 1

   * - 単位
     - 例(「国立国語研究所で日本語を研究している」)
   * - 短単位
     - 国立 / 国語 / 研究 / 所 / で / 日本 / 語 / を / 研究 / し / て / いる
   * - 長単位
     - 国立国語研究所 / で / 日本語 / を / 研究し / ている
   * - 文節
     - 国立国語研究所で / 日本語を / 研究している
   * - 係り受け
     - 文節の係り受けと、それを UD に変換した短単位・長単位の係り受け

チュートリアル
==============

インストールから、短単位・長単位・文節の解析、係り受け解析までを順に試します。
各手順の詳しい説明は、リンク先の章を参照してください。
出力例はモデルのバージョンによって異なる場合があります。

1. インストール
---------------

Python 3.11 以上が必要です。係り受け解析も試すため、extras の ``dep`` を付けてインストールします。

.. code-block:: sh

    pip install "monaka[dep]"

短単位解析に使う UniDic 辞書(現代書き言葉の ``gendai``)と解析モデルは、初めて解析するときに自動でダウンロードされます。
あらかじめダウンロードしておく場合は ``monaka_cli download gendai`` を実行します。

* GPU を使う場合や、開発版・その他の extras を入れる場合: :ref:`install`
* 古典語・話し言葉などの UniDic 辞書の一覧: :ref:`unidic-dicts`
* 辞書やモデルの置き場所を変える場合: :ref:`data-dirs`

2. コマンドラインで解析する
---------------------------

``monaka`` コマンドに文を渡します。モデルを指定しない場合は、現代語の ONNX (int8) モデル
``bccwj_core_bigbird_onnx_int8`` (約 560MB、初回に自動でダウンロード)を使います。
既定では、短単位ごとに 1 行の MeCab 形式で、長単位境界と文節境界の列を付けて出力します。

.. code-block:: sh

    monaka 国立国語研究所で日本語を研究している

.. code-block:: text

    国立	コクリツ	コクリツ	国立	名詞-普通名詞-一般	*	*	*	B	B
    国語	コクゴ	コクゴ	国語	名詞-普通名詞-一般	*	*	*	I	I
    研究	ケンキュー	ケンキュウ	研究	名詞-普通名詞-サ変可能	*	*	*	I	I
    所	ショ	ショ	所	接尾辞-名詞的-一般	*	*	シ濁	I	I
    で	デ	デ	で	助詞-格助詞	*	*	*	B	I
    日本	ニッポン	ニッポン	日本	名詞-固有名詞-地名-国	*	*	*	B	B
    語	ゴ	ゴ	語	名詞-普通名詞-一般	*	*	*	I	I
    を	オ	ヲ	を	助詞-格助詞	*	*	*	B	I
    研究	ケンキュー	ケンキュウ	研究	名詞-普通名詞-サ変可能	*	*	*	B	B
    し	シ	スル	為る	動詞-非自立可能	サ行変格	連用形-一般	*	I	I
    て	テ	テ	て	助詞-接続助詞	*	*	*	B	I
    いる	イル	イル	居る	動詞-非自立可能	上一段-ア行	終止形-一般	*	I	I
    EOS

各行は、表層形、発音形、語彙素読み、語彙素、品詞、活用型、活用形、語頭変化型、長単位境界、文節境界です。
最後の 2 列は、 ``B`` が長単位・文節の先頭、 ``I`` がそれ以外を表します。

``-f`` ( ``--output-format`` )で出力形式を変えられます。
例えば ``luw-split`` は長単位ごと、 ``bunsetsu-split`` は文節ごとに空白で区切って出力します。

.. code-block:: sh

    monaka 国立国語研究所で日本語を研究している -f luw-split
    国立国語研究所 で 日本語 を 研究し ている

    monaka 国立国語研究所で日本語を研究している -f bunsetsu-split
    国立国語研究所で 日本語を 研究している

1 行 1 文のテキストファイルを渡すと、ファイル全体を解析します。ファイルを省略すると標準入力から読みます。

.. code-block:: sh

    monaka input.txt > output.txt
    cat input.txt | monaka -f bunsetsu-split

* ``monaka`` コマンドの既定の出力(MeCab 形式)とオプション: :ref:`parse`
* 出力形式の一覧(JSON、MeCab 形式、CSV、CaboCha 形式など): :ref:`output-formats` 、 :ref:`mecab-format`
* ``-m`` で別のモデルを使えます。PyTorch のモデル(GPU を使う場合など)や 3 つのモデルのアンサンブル ``bccwj_core_bigbird``: :ref:`ensemble` 、 :ref:`onnx`

* 公開している学習済みモデル: :ref:`model-download`
* 辞書・モデルのダウンロードや JSON-L ファイルの解析などは ``monaka_cli`` コマンドで行います: :doc:`03_predict`

3. Python で解析する
--------------------

:py:mod:`monaka.dsl` を使うと、spaCy のように解析結果を Python のオブジェクトとして扱えます。

.. code-block:: python

    import monaka.dsl as monaka

    nlp = monaka.load("bccwj_core_bigbird_onnx_int8", dic="gendai")
    doc = nlp("国立国語研究所で日本語を研究している")

    print([t.text for t in doc])                  # 短単位
    print([(l.text, l.pos) for l in doc.luws])    # 長単位と長単位品詞
    print([b.text for b in doc.bunsetsu])         # 文節

.. code-block:: text

    ['国立', '国語', '研究', '所', 'で', '日本', '語', 'を', '研究', 'し', 'て', 'いる']
    [('国立国語研究所', '名詞-固有名詞-一般'), ('で', '助詞-格助詞'), ('日本語', '名詞-普通名詞-一般'), ('を', '助詞-格助詞'), ('研究し', '動詞-一般'), ('ている', '助動詞')]
    ['国立国語研究所で', '日本語を', '研究している']

* ``doc`` 、短単位(``Token``)、長単位・文節(``Span`` / ``Bunsetsu``)で参照できる属性: :ref:`dsl-reference`
* パイプラインとコンポーネントの構成: :ref:`dsl-pipeline`

4. 係り受けを解析する
---------------------

``dep_model`` に係り受け解析モデル ``dep_bccwj_bert_attn_onnx_int8`` (約 560MB、初回に自動でダウンロード)を指定すると、
文節の係り先(``head``)が得られます。さらに ``ud=True`` を指定すると、
`cabocha2ud <https://github.com/udjapanese/cabocha2ud>`_ で UD 形式に変換し(初回に自動でインストール)、
短単位・長単位の係り受けも spaCy と同じように ``head`` 、 ``dep`` 、 ``upos`` などで参照できます。

.. code-block:: python

    nlp = monaka.load("bccwj_core_bigbird_onnx_int8", dep_model="dep_bccwj_bert_attn_onnx_int8", ud=True)
    doc = nlp("国立国語研究所で日本語を研究している")

    for b in doc.bunsetsu:     # 文節
        print(b.text, "->", b.head.text if b.head else "ROOT")
    for l in doc.luws:         # 長単位 (UD)
        print(l.text, l.upos, l.dep, "->", l.head.text if l.head else "ROOT")
    for t in doc:              # 短単位 (UD)
        print(t.text, t.upos, t.dep, "->", t.head.text if t.head else "ROOT")

.. code-block:: text

    国立国語研究所で -> 研究している
    日本語を -> 研究している
    研究している -> ROOT

    国立国語研究所 PROPN obl -> 研究し
    で ADP case -> 国立国語研究所
    日本語 NOUN obj -> 研究し
    を ADP case -> 日本語
    研究し VERB root -> ROOT
    ている AUX aux -> 研究し

    国立 NOUN compound -> 所
    国語 NOUN compound -> 所
    研究 NOUN compound -> 所
    所 NOUN obl -> 研究
    で ADP case -> 所
    ...

コマンドラインでは ``--dep`` を付けます(モデルは ``dep_bccwj_bert_attn_onnx_int8`` 。 ``--dep-model`` で変更可)。
既定では、CaboCha の係り受け表示と同じ形の木で文節の係り受けを表示します。

.. code-block:: sh

    monaka 国立国語研究所で日本語を研究している --dep

.. code-block:: text

    国立国語研究所で---D
              日本語を-D
            研究している
    EOS

``-f conllu`` で UD 形式(CoNLL-U)、 ``--ud-unit luw`` で長単位の UD を出力します。

.. code-block:: sh

    monaka 国立国語研究所で日本語を研究している --dep -f conllu --ud-unit luw

.. code-block:: text

    # sent_id = 0
    # text = 国立国語研究所で日本語を研究している
    1	国立国語研究所	国立国語研究所	PROPN	名詞-固有名詞-一般	_	5	obl	...
    2	で	で	ADP	助詞-格助詞	_	1	case	...
    3	日本語	日本語	NOUN	名詞-普通名詞-一般	_	5	obj	...
    4	を	を	ADP	助詞-格助詞	_	3	case	...
    5	研究し	研究する	VERB	動詞-一般-サ行変格	_	0	root	...
    6	ている	ている	AUX	助動詞-上一段-ア行	_	5	aux	...

* 係り受け解析のモデル・出力形式・cabocha2ud の準備: :ref:`dependency-parsing`
* 短単位・長単位の UD の係り受けで使える属性(``children`` 、 ``subtree`` など)と注意点: :ref:`dsl-ud`
* 係り受け解析の精度: :ref:`evaluation-ud-gsd` 、 :ref:`evaluation-ud-bccwj`

5. たくさんの文を解析して保存する
---------------------------------

``nlp.pipe`` に文のリストを渡すと、まとめて推論するため 1 文ずつ解析するより高速です。
``doc.format`` でコマンドラインと同じ形式の文字列に、 ``doc.to_json`` で JSON にできます。

.. code-block:: python

    sentences = ["今日はいい天気ですね", "明日は雨が降るらしい"]
    for doc in nlp.pipe(sentences):
        print(doc.format("bunsetsu-split"))

.. code-block:: text

    今日は いい 天気ですね
    明日は 雨が 降るらしい

* 複数文の解析と、短単位解析済みのデータの解析: :ref:`dsl-pipe`
* 出力形式と、JSON での保存・復元: :ref:`dsl-output`

6. 古典語を解析する
-------------------

対象の時代に合った UniDic 辞書と、古典語向けのモデルを指定します。

.. code-block:: sh

    monaka 今は昔竹取の翁といふものありけり -m heian_all_bigbird -d wabun --dep-model dep_genji_bccwj_attn -f cabocha

.. code-block:: python

    nlp = monaka.load("heian_all_bigbird", dic="wabun", dep_model="dep_genji_bccwj_attn")

* 辞書とモデルの一覧: :ref:`unidic-dicts` 、 :ref:`model-download` 、 :ref:`pretrained-models`
* 利用できるモデルとインストール状況は ``monaka_cli models`` で確認できます(辞書も ``-d`` で指定すると自動でダウンロードされます)

次に読む
--------

* 独自の処理をパイプラインに加える: :ref:`dsl-custom`
* 自分のデータでモデルを学習する: :doc:`02_train`
* Claude などの AI から Monaka を使う(MCP サーバー): :doc:`06_mcp`
* すべてのコマンドとオプション: :ref:`cli-reference`
* Python API の一覧: :doc:`modules`

目次
====

.. toctree::
   :maxdepth: 1
   :numbered:

   ./01_howto
   ./02_train
   ./03_predict
   ./04_dsl
   ./07_evaluation
   ./06_mcp
   ./08_cli
   ./modules.rst

