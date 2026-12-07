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

Python 3.11 以上が必要です。係り受け解析も試すため、extras の ``dep`` を付けてインストールし、
短単位解析に使う UniDic 辞書(現代書き言葉の ``gendai``)をダウンロードします。

.. code-block:: sh

    pip install "monaka[dep]"
    monaka download gendai

* GPU を使う場合や、開発版・その他の extras を入れる場合: :ref:`install`
* 古典語・話し言葉などの UniDic 辞書の一覧: :ref:`unidic-dicts`
* 辞書やモデルの置き場所を変える場合: :ref:`data-dirs`

2. コマンドラインで解析する
---------------------------

``monaka parse`` にモデル名と文を渡します。ここでは手軽に試せるよう、1 つのモデル ``bccwj_core_bigbird_cv0``
(約 450MB、初回に自動でダウンロード)を使います。 ``--output-format`` で出力形式を選べます。

.. code-block:: sh

    monaka parse bccwj_core_bigbird_cv0 国立国語研究所で日本語を研究している --output-format bunsetsu-split
    国立国語研究所で 日本語を 研究している

    monaka parse bccwj_core_bigbird_cv0 国立国語研究所で日本語を研究している --output-format luw-split
    国立国語研究所 で 日本語 を 研究し ている

1 行 1 文のテキストファイルを渡すと、ファイル全体を解析します。

.. code-block:: sh

    monaka parse bccwj_core_bigbird_cv0 input.txt --output-format bunsetsu-split > output.txt

* 出力形式の一覧(JSON、MeCab 形式、CSV、CaboCha 形式など): :ref:`output-formats` 、 :ref:`mecab-format`
* 精度を重視する場合は、3 つのモデルのアンサンブル ``bccwj_core_bigbird`` を使います: :ref:`ensemble`
* 公開している学習済みモデル: :ref:`model-download`
* JSON-L ファイルの解析やオプションの一覧: :doc:`03_predict`

3. Python で解析する
--------------------

:py:mod:`monaka.dsl` を使うと、spaCy のように解析結果を Python のオブジェクトとして扱えます。

.. code-block:: python

    import monaka.dsl as monaka

    nlp = monaka.load("bccwj_core_bigbird_cv0", dic="gendai")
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

``dep_model`` に係り受け解析モデル ``dep_bccwj_bert_attn`` (約 2GB、初回に自動でダウンロード)を指定すると、
文節の係り先(``head``)が得られます。さらに ``ud=True`` を指定すると、
`cabocha2ud <https://github.com/udjapanese/cabocha2ud>`_ で UD 形式に変換し(初回に自動でインストール)、
短単位・長単位の係り受けも spaCy と同じように ``head`` 、 ``dep`` 、 ``upos`` などで参照できます。

.. code-block:: python

    nlp = monaka.load("bccwj_core_bigbird_cv0", dep_model="dep_bccwj_bert_attn", ud=True)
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

コマンドラインでは ``--dep-model`` を指定します。 ``--output-format conllu`` で UD 形式(CoNLL-U)、
``--ud-unit luw`` で長単位の UD を出力します。

.. code-block:: sh

    monaka parse bccwj_core_bigbird_cv0 国立国語研究所で日本語を研究している \
        --dep-model dep_bccwj_bert_attn --output-format conllu --ud-unit luw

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

    monaka download wabun     # 中古和文の UniDic
    monaka parse heian_all_bigbird 今は昔竹取の翁といふものありけり --dic wabun --dep-model dep_genji_bccwj_attn --output-format cabocha

.. code-block:: python

    nlp = monaka.load("heian_all_bigbird", dic="wabun", dep_model="dep_genji_bccwj_attn")

* 辞書とモデルの一覧: :ref:`unidic-dicts` 、 :ref:`model-download` 、 :ref:`pretrained-models`
* 利用できるモデルとインストール状況は ``monaka models`` で確認できます

次に読む
--------

* 独自の処理をパイプラインに加える: :ref:`dsl-custom`
* 自分のデータでモデルを学習する: :doc:`02_train`
* Claude などの AI から Monaka を使う(MCP サーバー): :doc:`06_mcp`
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
   ./modules.rst

