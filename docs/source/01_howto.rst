使い方
##########

.. _install:

インストール
===============

Monakaは PyPI で公開しており、pip でインストールできます。
最新の開発版を使う場合は、git リポジトリからpipインストールするか、クローンなどでローカルにおいたMonaka環境にPYTHONPATHを設定します。
Python 3.11 以上が必要です。

GPU を使う場合は、先に `PyTorch の公式手順 <https://pytorch.org/get-started/locally/>`_ に従って、
環境(CUDA のバージョンなど)に合った torch をインストールしてください。
インストールしていない場合は、標準の torch が自動でインストールされます。

.. code-block::
    :caption: PyPI からのインストール

        pip install monaka

.. code-block::
    :caption: git リポジトリからのpipインストール(最新の開発版)

        pip install git+https://github.com/Monaka-AI/monaka.git

用途に応じて、追加の機能(extras)を指定してインストールできます。

.. list-table::
   :header-rows: 1

   * - extras
     - 用途
   * - dep
     - 文節係り受け解析(``ufal.chu_liu_edmonds`` を追加)
   * - train
     - ``monaka_train`` によるモデル学習
   * - doc
     - ドキュメントのビルド

.. code-block::
    :caption: 係り受け解析と学習を含めたインストール

        pip install "monaka[dep,train]"

        # git リポジトリから(最新の開発版)
        pip install "monaka[dep,train] @ git+https://github.com/Monaka-AI/monaka.git"


.. code-block::
    :caption: ローカルでのインストール方法(posix bash)

        mkdir /hoge/fuga
        cd /hoge/fuga
        git clone https://github.com/Monaka-AI/monaka.git
        cd monaka
        export PYTHONPATH=`pwd`


インストールを行うと以下のインターフェースが使用可能になります。

.. list-table::
   :header-rows: 1

   * - インターフェース
     - pip install時 
     - ローカルインストール時
   * - 解析
     - monaka
     - (なし。 ``monaka/cli.py parse <モデル> <文>`` を使う)
   * - ダウンロード・モデル一覧・JSON-L の解析など
     - monaka_cli
     - monaka/cli.py
   * - 学習
     - monaka_train
     - monaka/train_cli.py
   * - Webサーバ
     - monaka_server
     - monaka/server.py

このドキュメントでは、pipインストール時をベースに解説を行います。

クイックスタート
=================

インストールから最初の解析までを、コマンドラインと Python のそれぞれで試す手順です。

1. インストールと辞書の準備
----------------------------

.. code-block:: sh

    pip install monaka

    # (省略可) 短単位解析に使う UniDic 辞書(現代書き言葉)を先にダウンロードしておく
    monaka_cli download gendai

``monaka`` コマンドは、モデルを省略すると現代語の ONNX (int8) モデル ``bccwj_core_bigbird_onnx_int8`` (約560MB)を、
辞書を省略すると現代書き言葉の UniDic ``gendai`` を使います。どちらも初回の解析時に自動でダウンロードされ、
``~/.cache/monaka`` に保存されます。古典語を解析する場合は ``-d wabun`` (中古和文)など、
対象に合った辞書を指定してください(辞書の一覧は :doc:`03_predict` を参照)。
GPU で解析する場合や精度を重視する場合は、 ``-m bccwj_core_bigbird`` で PyTorch の3つのモデルのアンサンブルを使えます。

2. コマンドラインで試す
------------------------

文を引数に渡すと、短単位ごとに1行の MeCab 形式で、長単位境界と文節境界を付けて出力します。

.. code-block:: sh

    monaka 今日はいい天気ですね

.. code-block:: text

    今日	キョー	キョウ	今日	名詞-普通名詞-副詞可能	*	*	*	B	B
    は	ワ	ハ	は	助詞-係助詞	*	*	*	B	I
    いい	イー	ヨイ	良い	形容詞-非自立可能	形容詞	連体形-一般	*	B	B
    天気	テンキ	テンキ	天気	名詞-普通名詞-一般	*	*	*	B	B
    です	デス	デス	です	助動詞	助動詞-デス	終止形-一般	*	B	I
    ね	ネ	ネ	ね	助詞-終助詞	*	*	*	B	I
    EOS

各行は、表層形、発音形、語彙素読み、語彙素、品詞、活用型、活用形、語頭変化型、長単位境界、文節境界(最後の 2 列。 ``B`` が長単位・文節の先頭、 ``I`` がそれ以外)です。
``-f jsonl`` では、短単位・長単位・文節の解析結果を JSON で出力します。

.. code-block:: sh

    monaka 今日はいい天気ですね -f jsonl

.. code-block:: json

    {
      "tokens": ["今日", "は", "いい", "天気", "です", "ね"],
      "pos": ["名詞-普通名詞-副詞可能", "助詞-係助詞", "形容詞-非自立可能-形容詞", "名詞-普通名詞-一般", "助動詞-助動詞-デス", "助詞-終助詞"],
      "luw": ["名詞-普通名詞-一般", "助詞-係助詞", "形容詞-一般", "名詞-普通名詞-一般", "助動詞", "助詞-終助詞"],
      "chunk": ["B", "I", "B", "B", "I", "I"],
      "sentence": "今日はいい天気ですね"
    }

``tokens`` / ``pos`` が短単位とその品詞、 ``luw`` が長単位品詞、 ``chunk`` が文節境界(``B`` が文節の先頭)です。
``--output-format`` で出力形式を変えられます。

.. code-block:: sh

    # 文節ごとに区切る
    monaka 今日はいい天気ですね --output-format bunsetsu-split
    今日は いい 天気ですね

    # MeCab 形式 (表層形, 品詞, 長単位品詞, 文節境界)
    monaka 今日はいい天気ですね --output-format mecab \
        --node-format "%m,%f[0,1,2],%lP,%b\n" --eos-format "\n"
    今日,名詞,普通名詞,副詞可能,名詞-普通名詞-一般,B
    は,助詞,係助詞,*,助詞-係助詞,I
    いい,形容詞,非自立可能,*,形容詞-一般,B
    天気,名詞,普通名詞,一般,名詞-普通名詞-一般,B
    です,助動詞,*,*,助動詞,I
    ね,助詞,終助詞,*,助詞-終助詞,I

1行1文のテキストファイルを指定すると、ファイル全体を解析します。

.. code-block:: sh

    monaka input.txt --output-format bunsetsu-split > output.txt

3. Python (DSL) で試す
-----------------------

:py:mod:`monaka.dsl` を使うと、解析結果を Python のオブジェクトとして扱えます。

.. code-block:: python

    import monaka.dsl as monaka

    nlp = monaka.load("bccwj_core_bigbird_onnx_int8", dic="gendai")
    doc = nlp("今日はいい天気ですね")

    print([t.text for t in doc])                  # 短単位
    print([(l.text, l.pos) for l in doc.luws])    # 長単位と長単位品詞
    print([b.text for b in doc.bunsetsu])         # 文節

.. code-block:: text

    ['今日', 'は', 'いい', '天気', 'です', 'ね']
    [('今日', '名詞-普通名詞-一般'), ('は', '助詞-係助詞'), ('いい', '形容詞-一般'), ('天気', '名詞-普通名詞-一般'), ('です', '助動詞'), ('ね', '助詞-終助詞')]
    ['今日は', 'いい', '天気ですね']

複数の文は ``nlp.pipe`` でまとめて解析すると高速です。結果は ``doc.format`` でコマンドラインと同じ形式にできます。

.. code-block:: python

    sentences = ["今日はいい天気ですね", "明日は雨が降るらしい"]
    for doc in nlp.pipe(sentences):
        print(doc.format("bunsetsu-split"))

``doc.to_table()`` で、短単位ごとの解析結果を表で確認することもできます。

4. 係り受け解析を試す
---------------------

文節係り受け解析には extras の ``dep`` が必要です(``pip install "monaka[dep]"``)。
``--dep`` で使う係り受け解析モデル ``dep_bccwj_bert_attn_onnx_int8`` (約560MB)は、初回に自動でダウンロードされます。

.. code-block:: sh

    monaka 子供が図書館で借りた本を読んでいる --dep

.. code-block:: text

    子供が-------D
    図書館で-D   |
        借りた-D |
            本を-D
        読んでいる
    EOS

``--dep`` の出力は、CaboCha の係り受け表示(``cabocha -f0``)と同じ形の木です。 ``-f cabocha`` で CaboCha 形式、
``-f conllu`` で UD 形式でも出力できます。


.. code-block:: python

    nlp = monaka.load("bccwj_core_bigbird_onnx_int8", dep_model="dep_bccwj_bert_attn_onnx_int8")
    doc = nlp("子供が図書館で借りた本を読んでいる")
    for b in doc.bunsetsu:
        print(b.text, "->", b.head.text if b.head else "ROOT")

.. code-block:: text

    子供が -> 読んでいる
    図書館で -> 借りた
    借りた -> 本を
    本を -> 読んでいる
    読んでいる -> ROOT

次のステップ
-------------

* コマンドラインのオプションや出力形式の詳細: :doc:`03_predict`
* DSL の詳しい使い方(係り受け解析、独自コンポーネントなど): :doc:`04_dsl`
* 自分のデータでモデルを学習する: :doc:`02_train`
* コマンドとオプションの一覧: :ref:`cli-reference`

上記の出力例は、モデルのバージョンによって異なる場合があります。

.. _pretrained-models:

学習済みモデル
================

学習済みモデルは
https://github.com/Monaka-AI/datastore

にて公開されています。

使用可能なモデルは上記学習済みモデルのサイトを参照してください。
モデルは ``monaka_cli download <モデル名>`` で取得できるほか、解析時にモデル名を指定すると自動でダウンロードされます。

辞書・モデルの置き場所
=======================

UniDic 辞書と解析モデルは、デフォルトではユーザーのキャッシュフォルダ ``~/.cache/monaka`` に置かれます
(環境変数 ``XDG_CACHE_HOME`` を設定している場合は ``$XDG_CACHE_HOME/monaka``)。
環境に既にある辞書置き場を使いたい場合や、モデルを別の場所に置きたい場合は、
以下の環境変数(またはコマンドの ``--dic-dir`` 、 ``--model-dir`` オプション)で変更できます。

.. code-block::
    :caption: 置き場所の設定例(posix bash)

        export MONAKA_DIC_DIR=/usr/local/lib/mecab/dic   # UniDic 辞書置き場
        export MONAKA_MODEL_DIR=~/monaka_models          # 解析モデル置き場

詳細は :ref:`data-dirs` を参照してください。

