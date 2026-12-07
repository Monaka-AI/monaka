.. _cli-reference:

コマンドラインリファレンス
##########################

Monaka をインストールすると使えるコマンドと、その引数・オプションの一覧です。
使い方の説明は、各項目からリンクしている章を参照してください。
すべてのコマンドは ``--help`` で引数の一覧を表示します。

.. list-table::
   :header-rows: 1
   :widths: 20 55 25

   * - コマンド
     - 用途
     - 説明のある章
   * - :ref:`monaka <cli-monaka>`
     - 文・テキストファイルの解析(短単位・長単位・文節、文節係り受け)。モデルと辞書を省略できる
     - :ref:`parse` 、 :doc:`index` のチュートリアル
   * - :ref:`monaka_cli <cli-monaka-cli>`
     - 辞書・モデルのダウンロード、モデルの一覧、JSON-L ファイルの解析、ONNX への書き出し、評価など
     - :doc:`03_predict`
   * - :ref:`monaka_train <cli-monaka-train>`
     - モデルの学習とデータの準備
     - :doc:`02_train`
   * - :ref:`monaka_server <cli-monaka-server>`
     - 解析用の Web サーバ
     - :ref:`web-server`
   * - :ref:`monaka_mcp <cli-monaka-mcp>`
     - MCP サーバー
     - :doc:`06_mcp`

ローカルインストール(:ref:`install`)では、 ``monaka_cli`` の代わりに ``python monaka/cli.py`` 、
``monaka_train`` の代わりに ``python monaka/train_cli.py`` 、 ``monaka_server`` の代わりに ``python monaka/server.py`` を使います。

.. _cli-common:

共通の指定
===========

モデルの指定
-------------

モデルを指定する引数・オプション(``monaka`` の ``-m`` 、 ``monaka_cli parse`` の ``MODEL`` 、 ``--dep-model`` など)には、
以下のいずれかを指定します。

* モデル名(例: ``bccwj_core_bigbird`` 、 ``bccwj_core_bigbird_onnx_int8``)。
  未インストールなら https://github.com/Monaka-AI/datastore から自動でダウンロードします(:ref:`model-download`)。
* モデルフォルダへのパス(``monaka_train`` で学習したモデルなど)
* カンマ区切りの複数のモデル。アンサンブルして推論します(:ref:`ensemble`)。
  ONNX のモデル(:ref:`onnx`)は、ほかのモデルとアンサンブルできません。

辞書の指定
-----------

``--dic`` ( ``monaka`` では ``-d`` も可)には、UniDic の辞書名(``gendai`` 、 ``wabun`` など。一覧は :ref:`unidic-dicts`)か、
辞書フォルダへのパスを指定します。 ``ipadic`` を指定すると IPA 辞書を使います。

置き場所と環境変数
-------------------

.. list-table::
   :header-rows: 1
   :widths: 30 25 45

   * - 環境変数
     - 対応するオプション
     - 内容
   * - ``MONAKA_DIC_DIR``
     - ``--dic-dir``
     - UniDic 辞書置き場(既定: ``~/.cache/monaka``。 :ref:`data-dirs`)
   * - ``MONAKA_MODEL_DIR``
     - ``--model-dir``
     - 解析モデル置き場(既定: ``~/.cache/monaka``。 :ref:`data-dirs`)
   * - ``XDG_CACHE_HOME``
     -
     - 設定されていれば、既定の置き場所が ``$XDG_CACHE_HOME/monaka`` になる
   * - ``MONAKA_CABOCHA2UD_DIR``
     - ``--cabocha2ud-dir``
     - UD 形式への変換に使う cabocha2ud 置き場(既定: ``~/.cache/monaka/cabocha2ud``。 :ref:`dependency-parsing`)
   * - ``MONAKA_ONNX_THREADS``
     -
     - ONNX Runtime のスレッド数(:ref:`onnx`)

オプションの値は、コマンドのオプション > 環境変数 > 既定値 の順に優先されます。

.. _cli-monaka:

monaka
=======

文、1行1文のテキストファイル、または標準入力を解析します。

.. code-block:: text

    monaka [OPTIONS] [INPUTS]...

* ``INPUTS`` には、解析する文か、1行1文のテキストファイル(複数可)を指定します。
  すべてが既存のファイルならファイルとして読み、それ以外は文として扱います。省略すると標準入力から読みます。
* ``#`` で始まる行は解析せず、そのまま出力します。
* モデルを省略すると ``bccwj_core_bigbird_onnx_int8`` (現代語、ONNX int8)を、辞書を省略すると ``gendai`` を使います。
  どちらも未インストールなら初回に自動でダウンロードします。
* 出力形式を省略すると、語の解析は ``mecab`` (最後の 2 列が長単位境界と文節境界)、
  係り受け解析(``--dep`` 、 ``--dep-model``)は ``tree`` (CaboCha の係り受け表示)で出力します(:ref:`parse` 、 :ref:`dependency-parsing`)。
* 以前のバージョンのサブコマンド(``monaka download`` など)を指定した場合は、 ``monaka_cli`` に渡します。

.. list-table::
   :header-rows: 1
   :widths: 30 25 45

   * - オプション
     - 既定値
     - 内容
   * - ``-m`` / ``--model``
     - bccwj_core_bigbird_onnx_int8
     - 長単位・文節解析モデル(:ref:`cli-common`)
   * - ``-d`` / ``--dic``
     - gendai
     - UniDic 辞書名か辞書フォルダへのパス。未インストールの辞書名は自動でダウンロードします
   * - ``-f`` / ``--output-format``
     - mecab(係り受け解析時は tree)
     - 出力形式。語の解析は ``mecab`` 、 ``jsonl`` 、 ``bunsetsu-split`` 、 ``luw-split`` 、 ``csv`` 、 ``cabocha`` など(:ref:`output-formats`)。
       係り受け解析時は ``tree`` 、 ``jsonl`` 、 ``cabocha`` 、 ``conllu`` 、 ``ud`` 、 ``excabocha`` (:ref:`dependency-parsing`)
   * - ``--dep``
     -
     - 文節係り受け解析も行います(モデルは ``dep_bccwj_bert_attn_onnx_int8``)。extras の ``dep`` が必要です
   * - ``--dep-model``
     -
     - 係り受け解析モデル。指定すると文節係り受け解析も行います
   * - ``--ud-unit``
     - suw
     - ``conllu`` の語の単位。 ``suw`` (短単位)か ``luw`` (長単位)
   * - ``--cabocha2ud-dir``
     - ``MONAKA_CABOCHA2UD_DIR``
     - cabocha2ud 置き場
   * - ``--cabocha2ud-conf``
     - bccwj
     - cabocha2ud の変換規則(``conf/<名前>_<単位>_args.yaml`` の名前か、設定ファイルへのパス)
   * - ``--node-format`` / ``--unk-format`` / ``--bos-format`` / ``--eos-format``
     - (下記)
     - ``mecab`` 形式での語・未知語・文頭・文末の出力フォーマット(:ref:`mecab-format`)
   * - ``--device``
     - cpu
     - ``cpu`` または GPU 番号(例: ``0``)
   * - ``--batch``
     - 8
     - 推論時のバッチサイズ
   * - ``--tokenizer``
     - mecab
     - 短単位解析器
   * - ``--dic-dir`` / ``--model-dir``
     - 環境変数、なければ ~/.cache/monaka
     - 辞書置き場・モデル置き場
   * - ``--version``
     -
     - バージョンを表示します

``--node-format`` の既定値は ``%m\t%f[9]\t%f[6]\t%f[7]\t%F-[0,1,2,3]\t%f[4]\t%f[5]\t%f[13]\t%l\t%b\n`` で、
表層形、発音形、語彙素読み、語彙素、品詞、活用型、活用形、語頭変化型、長単位境界、文節境界を出力します。
``--unk-format`` の既定値は ``%m\t%m\t%m\t%m\tUNK\t%f[4]\t%f[5]\t\n`` 、 ``--eos-format`` は ``EOS\n`` 、 ``--bos-format`` は空です。

.. code-block:: sh

    monaka 今日はいい天気ですね
    monaka input1.txt input2.txt -f bunsetsu-split > output.txt
    cat input.txt | monaka --dep -f conllu --ud-unit luw
    monaka 今は昔竹取の翁といふものありけり -m heian_all_bigbird -d wabun --dep-model dep_genji_bccwj_attn

.. _cli-monaka-cli:

monaka_cli
===========

サブコマンドで、ダウンロードやファイルの解析などを行います。

.. code-block:: text

    monaka_cli SUBCOMMAND [ARGS]... [OPTIONS]

.. list-table::
   :header-rows: 1
   :widths: 25 75

   * - サブコマンド
     - 内容
   * - :ref:`download <cli-download>`
     - UniDic 辞書、学習済みモデル、cabocha2ud をダウンロードする
   * - :ref:`models <cli-models>`
     - ダウンロードできるモデルとインストール済みのモデルを表示する
   * - :ref:`parse <cli-parse>`
     - 文やテキストファイルを解析する(モデルを必ず指定する、以前の ``monaka parse``)
   * - :ref:`predict <cli-predict>`
     - JSON-L ファイルを解析する
   * - :ref:`predict-dep <cli-predict-dep>`
     - 文節境界付きの JSON-L ファイルを係り受け解析する
   * - :ref:`export-onnx <cli-export-onnx>`
     - モデルを ONNX に書き出す
   * - :ref:`predict-bccwj <cli-predict-bccwj>`
     - BCCWJ 形式のファイルに長単位・文節の情報を付ける
   * - :ref:`request <cli-request>`
     - ``monaka_server`` に解析を依頼する
   * - :ref:`その他 <cli-other>`
     - ``predict-raw`` 、 ``predict-lemma`` 、 ``evaluate`` 、 ``evaluate-lemma`` 、 ``score`` 、 ``convert`` 、 ``test-loader``

.. _cli-download:

download
---------

.. code-block:: text

    monaka_cli download TARGET [--force] [--dic-dir DIR] [--model-dir DIR]

``TARGET`` の種類によって、以下をダウンロードします。

* UniDic の辞書名(``gendai`` 、 ``wabun`` など): 辞書置き場に辞書を置きます(:ref:`unidic-dicts`)
* モデル名: モデル置き場にモデルを置きます(:ref:`model-download`)。
  アンサンブルのモデル名(``bccwj_core_bigbird``)では、構成するすべてのモデルを取得します。
* ``cabocha2ud``: UD 形式への変換に使う cabocha2ud をインストールします(:ref:`dependency-parsing`)

``--force`` を付けると、インストール済みでも取得し直します。

.. _cli-models:

models
-------

.. code-block:: text

    monaka_cli models [--model-dir DIR]

ダウンロードできるモデルと、モデル置き場にインストール済みのモデルを表示します(:ref:`model-download`)。

.. _cli-parse:

parse
------

.. code-block:: text

    monaka_cli parse MODEL INPUTS... [OPTIONS]

:ref:`monaka <cli-monaka>` と同じ解析を、モデル ``MODEL`` を必ず指定して行います。
``INPUTS`` には文か、1つのテキストファイルを指定します(標準入力は読みません)。
オプションは ``monaka`` とほぼ同じですが、以下が異なります。

* 短いオプション(``-m`` 、 ``-d`` 、 ``-f``)と ``--dep`` 、 ``--version`` はありません
* ``--output-format`` の既定値は ``jsonl`` です
* 辞書は自動でダウンロードしません

.. _cli-predict:

predict
--------

.. code-block:: text

    monaka_cli predict MODEL INPUT_FILE [OPTIONS]

各行に ``sentence`` フィールドを持つ JSON-L ファイルを解析します(:ref:`predict-jsonl`)。
オプションは ``--device`` 、 ``--batch`` 、 ``--output-format`` (既定 ``jsonl``)、 ``--tokenizer`` 、 ``--dic`` 、
``--node-format`` などの出力フォーマット、 ``--dic-dir`` 、 ``--model-dir`` です。

.. _cli-predict-dep:

predict-dep
------------

.. code-block:: text

    monaka_cli predict-dep MODEL INPUT [OPTIONS]

文節境界まで解析済みの1行1文の JSON を、係り受け解析します(:ref:`dependency-parsing`)。

.. list-table::
   :header-rows: 1
   :widths: 30 20 50

   * - オプション
     - 既定値
     - 内容
   * - ``--decoder-name``
     - jsonl
     - 入力の形式
   * - ``--encoder-name``
     - jsonl
     - 出力の形式(``jsonl`` 、 ``tree`` 、 ``cabocha`` 、 ``excabocha`` 、 ``ud`` 、 ``conllu``)
   * - ``--batch-size``
     - 8
     - バッチサイズ
   * - ``--device``
     - cpu
     - ``cpu`` または GPU 番号
   * - ``--model-dir``
     - 環境変数、なければ ~/.cache/monaka
     - モデル置き場

.. _cli-export-onnx:

export-onnx
------------

.. code-block:: text

    monaka_cli export-onnx MODEL OUTPUT_DIR [--dep] [--int8] [--dic DIC] [--dic-dir DIR] [--model-dir DIR]

モデル(アンサンブルの場合はすべてのモデル)を1つの ONNX ファイルに書き出します(:ref:`onnx`)。
extras の ``onnx`` が必要です。 ``OUTPUT_DIR`` は、そのままモデル名・モデルフォルダとして使えます。

.. list-table::
   :header-rows: 1
   :widths: 30 20 50

   * - オプション
     - 既定値
     - 内容
   * - ``--dep``
     -
     - 係り受け解析モデルとして書き出します
   * - ``--int8``
     -
     - int8 に量子化します
   * - ``--dic``
     - gendai
     - 書き出し時の検証に使う UniDic 辞書

.. _cli-predict-bccwj:

predict-bccwj
--------------

.. code-block:: text

    monaka_cli predict-bccwj INPUTFILE OUTFILE MODEL... [OPTIONS]

BCCWJ の短単位のファイルに、長単位と文節の情報を付けて ``OUTFILE`` に書き出します(BCCWJ の開発用)。
``MODEL`` を複数指定するとアンサンブルします。

.. list-table::
   :header-rows: 1
   :widths: 30 20 50

   * - オプション
     - 既定値
     - 内容
   * - ``--input-format``
     - suw
     - 入力の形式。 ``suw`` (短単位の TSV)、 ``jsonl`` 、それ以外は BCCWJ の bcpexport 形式
   * - ``--output-format``
     - bccwj
     - 出力の形式(``bccwj`` 、 ``bcpexport`` など。 :ref:`output-formats`)
   * - ``--batch``
     - 1
     - バッチサイズ。GPU のメモリが足りない場合は自動で小さくします
   * - ``--buffer``
     - 10000
     - 一度に読み込む行数
   * - ``--use-predicted-pos``
     -
     - 1つの短単位からなる長単位で、推定した長単位品詞が短単位品詞と一致しない場合に、推定した長単位品詞を使います
       (指定しない場合は短単位品詞から長単位品詞を決めます)
   * - ``--device`` / ``--model-dir``
     - cpu / 環境変数
     - ``cpu`` または GPU 番号、モデル置き場

.. _cli-request:

request
--------

.. code-block:: text

    monaka_cli request INPUTS... [--model MODEL] [--server URL] [--output-format FORMAT] [--dic DIC] [...]

:ref:`monaka_server <cli-monaka-server>` に文を送って解析します(:ref:`web-server`)。
``--server`` の既定値は ``http://127.0.0.1:5000`` 、 ``--model`` は ``all_in_one`` です。
``--output-format`` 、 ``--dic`` 、 ``--node-format`` などの出力フォーマットも指定できます。

.. _cli-other:

その他のサブコマンド
---------------------

主に開発・評価用のサブコマンドです。

.. list-table::
   :header-rows: 1
   :widths: 45 55

   * - サブコマンド
     - 内容
   * - ``predict-raw MODEL_DIR INPUT_FILE``
     - 短単位解析済みの JSON-L ファイルを、1つのモデルで解析します(``--device`` 、 ``--batch`` 、 ``--output-format``)
   * - ``predict-lemma MODEL_DIR INPUT``
     - 長単位の語彙素を推定します(:ref:`train-lemma`)。 ``INPUT`` は長単位の JSON ファイル、
       ``--mode jsonl`` では JSON-L ファイル、ファイルでなければ JSON の文字列
   * - ``evaluate MODEL_DIR INPUTFILE``
     - テストデータでモデルを評価します(``--targets`` 、 ``--pos-level`` 、 ``--format`` 、 ``--outputfile``)
   * - ``evaluate-lemma TESTFILE PREDFILE``
     - 長単位語彙素の推定結果を評価します
   * - ``score GOLD_FILE PRED_FILE``
     - 2つの JSON-L ファイル(``monaka -f jsonl`` の出力など)の短単位・長単位・文節のスパンを比べて、適合率・再現率・F 値を出します
   * - ``convert DECODER ENCODER FILE_PATH``
     - JSON-L ファイルを、デコーダとエンコーダで別の形式に変換します
   * - ``test-loader INPUTFILE``
     - ``predict-bccwj`` の入力の読み込みを確かめます

.. _cli-monaka-train:

monaka_train
=============

モデルの学習とデータの準備を行います。extras の ``train`` が必要です。手順は :doc:`02_train` を参照してください。

.. list-table::
   :header-rows: 1
   :widths: 45 55

   * - サブコマンド
     - 内容
   * - ``ud2jsonl CONLLUFILE OUTPUT_FILE [--labeling L]``
     - UD の CoNLL-U ファイルを学習用の JSON-L に変換します(:ref:`train-ud2jsonl`)
   * - ``create-vocab OUTPUT_DIR JSONL_FILES...``
     - ラベル・品詞の辞書を作ります(:ref:`train-vocab`)
   * - ``create-split OUTPUT_DIR JSONL_FILES... [--dev-ratio R] [--test-ratio R] [--folds N]``
     - データを学習・開発・テストに分け、交差検定用に分割します(:ref:`train-split`)
   * - ``create-lemma-split OUTPUT_DIR JSON_FILES... [...]``
     - 長単位語彙素のデータを分割します(:ref:`train-lemma`)
   * - ``train CONFIG_FILE OUTPUT_DIR [--device D] [--trainer-name NAME] [...]``
     - モデルを学習します(:ref:`train-run`)。 ``--trainer-name`` は ``segmentation`` (既定。長単位・文節)、
       ``dependency`` (:ref:`train-dep`)、 ``lemma-decoder`` (:ref:`train-lemma`)など
   * - ``train-cv CONFIG_FILE OUTPUT_DIR --data-dir DIR [...]``
     - 交差検定の各分割でモデルを学習します(:ref:`train-run`)
   * - ``delete-old-bests MODEL_DIR``
     - 最良のもの以外の保存済みモデルを削除します(:ref:`train-results`)

.. _cli-monaka-server:

monaka_server
==============

解析用の Web サーバを起動します(:ref:`web-server`)。モデルは自動でダウンロードしないため、
事前に :ref:`monaka_cli download <cli-download>` で置いておきます。

.. list-table::
   :header-rows: 1
   :widths: 30 25 45

   * - オプション
     - 既定値
     - 内容
   * - ``--port``
     - 5000
     - 待ち受けるポート
   * - ``--device``
     - -1
     - ``cpu`` または GPU 番号。CPU で動かす場合は ``--device cpu`` を指定してください
   * - ``--model-dir`` / ``--dic-dir``
     - 環境変数、なければ ~/.cache/monaka
     - モデル置き場・辞書置き場

.. _cli-monaka-mcp:

monaka_mcp
===========

Monaka を MCP サーバーとして起動します。extras の ``mcp`` が必要です。
引数は :ref:`mcp-args` 、環境変数は :ref:`mcp-env` を参照してください。

.. code-block:: sh

    monaka_mcp --dep-model dep_bccwj_bert_attn                                   # stdio
    monaka_mcp --transport streamable-http --host 0.0.0.0 --port 8000 --preload  # HTTP
