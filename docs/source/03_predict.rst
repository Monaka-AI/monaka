推論(解析)方法
##############

学習済みモデルを用いて、テキストに長単位・文節境界を付与する方法を説明します。
コマンドは 2 つあります。

.. list-table::
   :header-rows: 1

   * - コマンド
     - 用途
   * - ``monaka``
     - 文やテキストファイルの解析(:ref:`parse`)。モデルと辞書を省略でき、
       現代語の ONNX (int8) モデル ``bccwj_core_bigbird_onnx_int8`` と現代書き言葉の UniDic ``gendai`` を使います。
   * - ``monaka_cli``
     - 辞書・モデルのダウンロード(``download``)、モデルの一覧(``models``)、JSON-L ファイルの解析(``predict`` 、 ``predict-dep``)、
       ONNX への書き出し(``export-onnx``)、評価など。 ``monaka_cli parse <モデル> <文>`` で、モデルを必ず指定する以前の形式の解析もできます。

ローカルインストール時は ``python monaka/cli.py`` が ``monaka_cli`` に当たります。
以前のバージョンの ``monaka download`` などのサブコマンドは、 ``monaka`` に指定しても ``monaka_cli`` に渡されます。
各コマンドのオプションの一覧は :ref:`cli-reference` を参照してください。

解析の流れは以下の通りです。

#. 短単位解析用の UniDic 辞書をダウンロードする(省略可。 ``monaka`` では初回の解析時に自動でダウンロードされます)
#. 学習済みモデルをダウンロードする(省略可。初回の解析時に自動でダウンロードされます)
#. ``monaka`` もしくは ``monaka_cli predict`` で解析する

準備
================

.. _unidic-dicts:

UniDic 辞書のダウンロード
--------------------------

Monaka は MeCab と UniDic で短単位解析を行い、その結果に対して長単位・文節境界を推定します。
まず、解析対象のテキストに合った UniDic 辞書をダウンロードします。

.. code-block:: sh

    monaka_cli download gendai

主な辞書名は以下の通りです(``x/y`` は ``y`` でも指定可能なことを表します)。

.. list-table::
   :header-rows: 1

   * - 辞書名
     - 説明
   * - gendai
     - 現代書き言葉
   * - spoken/unidic-spoken
     - 現代話し言葉
   * - novel/65_novel
     - 近現代口語小説
   * - qkana/60b_qkana
     - 旧仮名口語
   * - kindai/60a_kindai-bungo
     - 近代文語
   * - 50a_kinsei-bungo
     - 近世文語
   * - 50c_kinsei-edo
     - 近世江戸
   * - kinsei
     - 近世江戸口語
   * - 50b_kinsei-kamigata
     - 近世上方
   * - kyogen/40_chusei-kougo
     - 中世口語
   * - wakan/30_chusei-bungo
     - 中世文語
   * - wabun/20_chuko
     - 中古和文
   * - manyo/10_jodai
     - 上代語
   * - 70_waka
     - 和歌
   * - 80_kansai_hougen
     - 関西方言

辞書は ``<辞書置き場>/<辞書名>`` に保存されます。辞書置き場はデフォルトでは ``~/.cache/monaka`` で、
変更方法は :ref:`data-dirs` を参照してください。

インストール済みの UniDic の利用
---------------------------------

MeCab 用の UniDic が既に環境にインストールされている場合は、``--dic`` に辞書フォルダへのパスを指定すると、
ダウンロードせずにそのまま使えます。

.. code-block:: sh

    monaka -m bccwj_core_bigbird 今日はいい天気ですね --dic /usr/local/lib/mecab/dic/unidic

複数の UniDic を置いている辞書フォルダがある場合は、そのフォルダを辞書置き場に指定すると、
``--dic`` には辞書名(フォルダ名)だけを指定すれば済みます。

.. code-block:: sh

    export MONAKA_DIC_DIR=/usr/local/lib/mecab/dic
    monaka -m bccwj_core_bigbird 今日はいい天気ですね --dic unidic

.. _model-download:

学習済みモデルのダウンロード
-----------------------------

学習済みモデルは https://github.com/Monaka-AI/datastore で公開されています。
利用可能なモデルとインストール状況は ``monaka_cli models`` で確認できます。

.. code-block:: sh

    monaka_cli models

モデルを事前にダウンロードする場合は、``monaka_cli download`` にモデル名を指定します。
モデルは ``<モデル置き場>/<モデル名>`` に保存されます(モデル置き場はデフォルトでは ``~/.cache/monaka`` 。
:ref:`data-dirs` を参照)。
既にインストール済みのモデルを取得し直す場合は ``--force`` を付けてください。

.. code-block:: sh

    monaka_cli download bccwj_core_bigbird

なお、``monaka`` や ``monaka_cli predict`` でインストールされていないモデル名を指定した場合は、
自動でダウンロードされるため、この手順は省略できます。

主なモデルは以下の通りです。最新の一覧は上記リポジトリを参照してください。

.. list-table::
   :header-rows: 1

   * - モデル名
     - 説明
     - ライセンス
   * - bccwj_core_bigbird
     - nlp-waseda/bigbird-base-japanese を BCCWJ1 のコアデータで学習したモデル。
       3分割交差検定の各モデル ``bccwj_core_bigbird_cv0`` 、 ``_cv1`` 、 ``_cv2`` から構成され、
       このモデル名を指定すると3モデルのアンサンブルで解析します(各モデルを個別に使うこともできます)。
       BCCWJ2 の長単位付与の公式モデルです。
     - Apache License 2.0
   * - modern_kamrakura_PB_modern_bigbird
     - nlp-waseda/bigbird-base-japanese を CHJ 収録の明治期の明六雑誌で学習したモデル。お試しリリース。
     - Apache License 2.0

文節係り受け解析(:ref:`dependency-parsing`)のモデルは以下の通りです。
いずれも cl-tohoku/bert-base-japanese-whole-word-masking をファインチューニングしたもので、
元モデルのライセンスを継承して CC BY-SA 3.0 で公開しています。
1つのアーカイブに3つのモデルが含まれ、モデル名を指定すると3モデルのアンサンブルで解析します。

.. list-table::
   :header-rows: 1

   * - モデル名
     - 説明
     - ライセンス
   * - dep_bccwj_bert_attn
     - UD_Japanese-BCCWJ で学習した現代語のモデル。乱数シードを変えて学習した ``sd_0`` 〜 ``sd_2`` を含みます。
     - CC BY-SA 3.0
   * - dep_genji_bccwj_attn
     - 源氏物語の UD データと UD_Japanese-BCCWJ を合わせて学習した古典語向けのモデル。
       3分割交差検定の ``cv_0`` 〜 ``cv_2`` を含みます。
     - CC BY-SA 3.0

.. _data-dirs:

辞書・モデルの置き場所
-----------------------

UniDic 辞書と解析モデルの置き場所は、それぞれ環境変数かコマンドのオプションで変更できます。
優先順位は「オプション > 環境変数 > デフォルト(``~/.cache/monaka``)」です。
環境変数 ``XDG_CACHE_HOME`` を設定している場合、デフォルトは ``$XDG_CACHE_HOME/monaka`` になります。

.. list-table::
   :header-rows: 1

   * - 対象
     - オプション
     - 環境変数
     - デフォルト
   * - UniDic 辞書
     - ``--dic-dir``
     - ``MONAKA_DIC_DIR``
     - ``~/.cache/monaka``
   * - 解析モデル
     - ``--model-dir``
     - ``MONAKA_MODEL_DIR``
     - ``~/.cache/monaka``

``monaka_cli download`` はそれぞれの置き場所に保存し、 ``monaka`` 、 ``monaka_cli predict`` 、
``monaka_cli models`` 、 ``monaka_server`` はそれぞれの置き場所から辞書・モデルを探します。

.. code-block:: sh

    # 環境の MeCab 辞書置き場に UniDic を、ホームディレクトリにモデルを置く例
    export MONAKA_DIC_DIR=/usr/local/lib/mecab/dic
    export MONAKA_MODEL_DIR=~/monaka_models

    monaka_cli download wabun                  # -> /usr/local/lib/mecab/dic/wabun
    monaka_cli download bccwj_core_bigbird     # -> ~/monaka_models/bccwj_core_bigbird_cv0 ...

    # 一時的に別の場所を使う場合はオプションで指定
    monaka -m bccwj_core_bigbird 今は昔竹取の翁といふものありけり --dic wabun --model-dir /data/models

以前のバージョンでデフォルトだった ``monaka/resource`` (パッケージ内のフォルダ)にインストールした辞書・モデルも、
そのまま使えます(置き場所に見つからない場合は ``monaka/resource`` も探します)。

辞書置き場への書き込みに管理者権限が必要な場合は、書き込み可能な場所を指定してください。
ダウンロード中のファイルは置き場所の中に一時的に作られ、中断や失敗の際は削除されます。

モデルの指定方法
================

``monaka`` 、 ``monaka_cli predict`` の第1引数(``MODEL``)には、以下のいずれかを指定します。

* モデル名(例: ``bccwj_core_bigbird``)。未インストールの場合は自動でダウンロードされます。
* 学習済みモデルのフォルダへのパス(``monaka_train`` で学習したモデルなど)。

.. _ensemble:

アンサンブル
-------------

Monaka は複数のモデルの出力を平均するアンサンブルで解析します。

* フォルダ内に ``config.json`` がなく、サブフォルダ(``cv_0`` 、 ``cv_1`` …や ``sd_0`` 、 ``sd_1`` …)にモデルがある場合は、
  それらすべてを自動でアンサンブルします。
* モデル名やパスをカンマ区切りで並べると、それらをアンサンブルします。

.. code-block:: sh

    monaka -m bccwj_core_bigbird_cv0,bccwj_core_bigbird_cv1 今日はいい天気ですね
    monaka -m /path/to/my_model,bccwj_core_bigbird_cv2 今日はいい天気ですね

アンサンブルする複数のモデルは、同じラベル体系(``labels.json``)で学習されている必要があります。
ラベルや設定は、指定した最初のモデルのものが使われます。

文節係り受け解析のモデルも、同じ方法でアンサンブルできます(``monaka_cli predict-dep`` 、DSL の ``dependency`` コンポーネント、
MCP サーバーの ``--dep-model``)。係り先は各モデルの確率の平均、係り受け関係ラベルは各モデルの出力の平均から求めます。
係り受け解析モデルでは、設定(``config.json`` の ``model_name`` と ``model_config``)と
ラベル(``labels.json`` 、 ``rels.json`` 、 ``pos.json``)がすべてのモデルで一致している必要があり、
異なる場合はエラーになります。

.. code-block:: sh

    # dep_bccwj_bert_attn は sd_0 〜 sd_2 の3モデルのアンサンブル
    monaka -m bccwj_core_bigbird 今日はいい天気ですね --dep-model dep_bccwj_bert_attn
    # カンマ区切りで一部のモデルだけを指定する
    monaka -m bccwj_core_bigbird 今日はいい天気ですね \
        --dep-model ~/.cache/monaka/dep_bccwj_bert_attn/sd_0,~/.cache/monaka/dep_bccwj_bert_attn/sd_1

.. _onnx:

ONNX (int8) による高速化
-------------------------

モデルを ONNX に書き出して int8 に量子化すると、CPU での解析を速くできます。
``onnx`` extra が必要です(``pip install "monaka[onnx]"``)。

.. code-block:: sh

    # 長単位・文節解析モデル (3モデルのアンサンブルを1つのファイルに書き出す)
    monaka_cli export-onnx bccwj_core_bigbird ~/.cache/monaka/bccwj_core_bigbird_onnx_int8 --int8
    # 係り受け解析モデル
    monaka_cli export-onnx dep_bccwj_bert_attn ~/.cache/monaka/dep_bccwj_bert_attn_onnx_int8 --int8 --dep

    # 書き出したフォルダは、モデル名としてそのまま指定できる
    monaka -m bccwj_core_bigbird_onnx_int8 今日はいい天気ですね --dep-model dep_bccwj_bert_attn_onnx_int8

アンサンブルの全モデルが1つの ``model.onnx`` に入り、フォルダ内に ``model.onnx`` があれば
torch の代わりに ONNX Runtime で推論します(DSL や MCP サーバーでも同じです)。
``--int8`` を付けない場合は fp32 のまま書き出します(オプションは :ref:`cli-export-onnx`)。
書き出しの際、例文を使って、書き出した ONNX モデル(量子化前)を ONNX Runtime で動かした出力が元のモデルと一致することを確かめます。

現代語の50文で比べた結果は以下の通りです(Apple M2、2スレッド、1文ずつ解析)。
一致率は元の torch のモデルとの比較で、正解データに対する精度ではありません。

.. list-table::
   :header-rows: 1

   * - 
     - 1文あたりの時間 (長単位・文節 + 係り受け)
     - ファイルの大きさ (長単位・文節 / 係り受け)
     - torch との一致
   * - torch
     - 1.06 秒 (0.48 + 0.58)
     - 
     - 
   * - ONNX fp32
     - 0.65 秒 (0.25 + 0.40)
     - 1.3 GB / 1.3 GB
     - すべて一致
   * - ONNX int8
     - 0.22 秒 (0.09 + 0.12)
     - 563 MB / 628 MB
     - 長単位・文節はすべて一致、係り先は 318 中 317 が一致

ONNX Runtime のスレッド数は環境変数 ``MONAKA_ONNX_THREADS`` で指定できます(未指定時は CPU のコア数)。

.. note::

    BigBird のモデルは、通常の attention で書き出します。torch でも入力が 704 サブワード以下の場合は
    通常の attention になるため結果は同じですが、それより長い入力では結果が変わる可能性があります。

.. _parse:

文の解析 (monaka)
==================

``monaka`` は、コマンドラインで与えた文、もしくは1行1文のテキストファイルを解析します。
文もファイルも指定しない場合は、標準入力から1行1文で読みます。
モデルを省略すると現代語の ONNX (int8) モデル ``bccwj_core_bigbird_onnx_int8`` を、
辞書を省略すると現代書き言葉の UniDic ``gendai`` を使い、未インストールなら初回に自動でダウンロードします。

.. code-block:: sh

    monaka 今日はいい天気ですね
    echo 今日はいい天気ですね | monaka
    monaka 今日はいい天気ですね -m bccwj_core_bigbird -d gendai     # モデル・辞書を指定する

出力形式(``-f``)を省略すると、短単位ごとに1行の MeCab 形式で、長単位境界と文節境界の列を付けて出力します
(列は ``--node-format`` で変えられます。 :ref:`mecab-format` を参照)。

.. code-block:: text

    今日	キョー	キョウ	今日	名詞-普通名詞-副詞可能	*	*	*	B	B
    は	ワ	ハ	は	助詞-係助詞	*	*	*	B	I
    いい	イー	ヨイ	良い	形容詞-非自立可能	形容詞	連体形-一般	*	B	B
    天気	テンキ	テンキ	天気	名詞-普通名詞-一般	*	*	*	B	B
    です	デス	デス	です	助動詞	助動詞-デス	終止形-一般	*	B	I
    ね	ネ	ネ	ね	助詞-終助詞	*	*	*	B	I
    EOS

各行は、表層形、発音形、語彙素読み、語彙素、品詞、活用型、活用形、語頭変化型、長単位境界、文節境界(最後の 2 列。 ``B`` が長単位・文節の先頭、 ``I`` がそれ以外)です。

``-f jsonl`` では JSON で出力します(``monaka_cli parse`` の既定)。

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

``tokens`` と ``pos`` は短単位とその品詞、 ``luw`` は長単位品詞、 ``chunk`` は文節境界(``B`` が文節の先頭)です。
``luw`` が ``*`` の短単位は、直前の短単位と同じ長単位に含まれることを表します。

ファイルを解析する場合は、ファイルのパスを指定します(複数可)。
``#`` で始まる行は解析せず、そのまま出力します(メタ情報の保持などに使えます)。

.. code-block:: sh

    monaka input.txt --output-format mecab > output.txt
    monaka input1.txt input2.txt -f bunsetsu-split > output.txt

.. _predict-jsonl:

JSON-L ファイルの解析 (predict)
================================

``monaka_cli predict`` は、各行に ``sentence`` フィールドを持つ JSON-L ファイルを解析します(オプションは :ref:`cli-predict`)。

.. code-block:: json

    {"sentence": "今日はいい天気ですね"}
    {"sentence": "今は昔竹取の翁といふものありけり"}

.. code-block:: sh

    monaka_cli predict bccwj_core_bigbird input.jsonl --device 0 --batch 16 > output.jsonl

オプションは ``monaka_cli parse`` と同じです。

.. _dependency-parsing:

文節係り受け解析
=================

``monaka`` に ``--dep`` を付けるか、 ``--dep-model`` で係り受け解析モデルを指定すると、長単位・文節境界解析の後に
文節係り受け解析を行います。係り受け解析には extras の ``dep`` が必要です(``pip install "monaka[dep]"``)。
``--dep`` では現代語の ONNX (int8) モデル ``dep_bccwj_bert_attn_onnx_int8`` (約 560MB)を使います。
モデル名を指定した場合、未インストールであれば自動でダウンロードされます(PyTorch のモデルは各約2GB)。

``monaka`` で出力形式を省略すると、CaboCha の係り受け表示(``cabocha -f0``)と同じように、文節の係り受けを木で表示します
(``tree`` 形式)。各文節から ``-`` をたどった ``D`` の位置にある文節が係り先です。

.. code-block:: sh

    monaka 子供が図書館で借りた本を読んでいる --dep

.. code-block:: text

    子供が-------D
    図書館で-D   |
        借りた-D |
            本を-D
        読んでいる
    EOS

CaboCha 形式などで出力する場合は ``-f`` で指定します。

.. code-block:: sh

    monaka 今日はいい天気ですね --dep --output-format cabocha
    monaka -m bccwj_core_bigbird 今日はいい天気ですね --dep-model dep_bccwj_bert_attn --output-format cabocha

.. code-block:: text

    #! DOCATTR	<sent_id># sent_id = 0</sent_id>
    * 0 2D
    今日	名詞,普通名詞,副詞可能,*,*,*,キョウ,今日,今日,...
    は	助詞,係助詞,*,*,*,*,ハ,は,は,...
    * 1 2D
    いい	形容詞,非自立可能,*,*,形容詞,連体形-一般,ヨイ,良い,いい,...
    * 2 -1D
    天気	名詞,普通名詞,一般,*,*,*,テンキ,天気,天気,...
    です	助動詞,*,*,*,助動詞-デス,終止形-一般,デス,です,です,...
    ね	助詞,終助詞,*,*,*,*,ネ,ね,ね,...
    EOS

古典語は、時代に合った UniDic 辞書と古典語向けのモデルを指定します。

.. code-block:: sh

    monaka -m heian_all_bigbird 今は昔竹取の翁といふものありけり --dic wabun --dep-model dep_genji_bccwj_attn

``--dep-model`` を指定した場合の出力形式(``--output-format``)は以下の通りです。

.. list-table::
   :header-rows: 1

   * - 指定名
     - 説明
   * - jsonl
     - 長単位・文節境界解析の JSON に、文節(``bunsetsu``)、文節の係り受け(``dependency``)、
       短単位ごとのラベル(``rel``)を加えたもの。 ``monaka_cli parse`` のデフォルト。
   * - tree
     - CaboCha の係り受け表示(``cabocha -f0``)と同じ形式で、文節の係り受けを木で表示します。 ``monaka`` のデフォルト。
   * - cabocha
     - CaboCha 形式。文節行は ``* 文節番号 係り先D`` (根の係り先は ``-1``)
   * - conllu
     - UD の CoNLL-U 形式。 `cabocha2ud <https://github.com/udjapanese/cabocha2ud>`_ で変換します(下記)。
       ``--ud-unit`` で語の単位を短単位(``suw``、デフォルト)か長単位(``luw``)から選べます。
   * - ud
     - cabocha2ud を使わない簡易な CoNLL-U 形式(短単位のみ)。文節の主辞が係り先の文節の主辞に係り、
       文節内の語は主辞に係ります。品詞は UniDic の品詞のまま、係り受け関係はモデルの出力です。
   * - excabocha
     - cabocha2ud に渡す、長単位の情報を付けた CaboCha 形式
       (`UD-Japanese-GSDPUD-CaboCha <https://github.com/udjapanese/UD-Japanese-GSDPUD-Cabocha>`_ の形式)。

CoNLL-U 形式(``conllu``)への変換には cabocha2ud を使います。cabocha2ud は PyPI で公開されていないため、
初めて ``conllu`` を出力するときに、動作を確認したコミットの cabocha2ud を GitHub のリポジトリから pip で自動的に
インストールします(git が必要です)。あらかじめ ``monaka_cli download cabocha2ud`` でインストールしておくこともできます。

.. code-block:: sh

    monaka_cli download cabocha2ud     # 省略可(初回の conllu 出力時に自動で行う)

    monaka -m bccwj_core_bigbird 今日はいい天気ですね --dep-model dep_bccwj_bert_attn --output-format conllu
    monaka -m bccwj_core_bigbird 今日はいい天気ですね --dep-model dep_bccwj_bert_attn --output-format conllu --ud-unit luw

cabocha2ud は変換規則(``conf/``)をカレントディレクトリから読み、 ``conf/`` は pip でインストールされるパッケージに
含まれません。また、現在の cabocha2ud はサブパッケージが pip でインストールされるパッケージに含まれていません。
そのため Monaka は、pip で依存パッケージを入れたうえで、同じコミットのソース(``cabocha2ud/`` と ``conf/``)を
cabocha2ud 置き場(``~/.cache/monaka/cabocha2ud``)に取得し、そこで cabocha2ud を実行します。
置き場は ``--cabocha2ud-dir`` か環境変数 ``MONAKA_CABOCHA2UD_DIR`` で変えられ、clone した cabocha2ud のフォルダも指定できます。

変換規則は BCCWJ 用(cabocha2ud の ``conf/bccwj_<単位>_args.yaml``)を使います。 ``--cabocha2ud-conf`` で
ほかの規則(``default`` 、 ``gsd`` など、 ``conf/<名前>_<単位>_args.yaml`` の名前)や設定ファイルへのパスも指定できます。

UD の品詞(UPOS)と係り受け関係のラベル(``nsubj`` 、 ``obj`` 、 ``case`` など)は、cabocha2ud が規則で付けます。
そのため、係り先のみを推定するモデルでも、ラベルの付いた UD が得られます。長単位(``--ud-unit luw``)では、
「国立国語研究所」のような複数の短単位からなる長単位が 1 語になります。

.. code-block:: text

    # sent_id = 0
    # text = 今日はいい天気ですね
    1	今日	今日	NOUN	名詞-普通名詞-副詞可能	_	4	nsubj	_	BunsetuBILabel=B|BunsetuPositionType=SEM_HEAD|...
    2	は	は	ADP	助詞-係助詞	_	1	case	_	BunsetuBILabel=I|BunsetuPositionType=SYN_HEAD|...
    3	いい	良い	ADJ	形容詞-非自立可能-形容詞	_	4	acl	_	BunsetuBILabel=B|BunsetuPositionType=SEM_HEAD|...
    4	天気	天気	NOUN	名詞-普通名詞-一般	_	0	root	_	BunsetuBILabel=B|BunsetuPositionType=ROOT|...
    5	です	です	AUX	助動詞-助動詞-デス	_	4	cop	_	BunsetuBILabel=I|BunsetuPositionType=SYN_HEAD|...
    6	ね	ね	PART	助詞-終助詞	_	4	mark	_	BunsetuBILabel=I|BunsetuPositionType=FUNC|...

cabocha2ud に渡す長単位の素性のうち、活用型・活用形は長単位の最後の短単位のものを、読みは短単位の語形をつなげたものを使います。
長単位の語彙素は、 ``luw_lemma`` コンポーネント(:doc:`04_dsl`)で推定していればその結果を、なければ短単位から作ったもの
(「変更し」なら「変更する」)を使います。

``dependency`` は文節ごとの ``{"id": 文節番号, "head": 係り先の文節番号, "rel": 係り受け関係}`` のリストです
(根は ``head`` が自分自身、 ``rel`` が ``root``)。

.. code-block:: text

    {"bunsetsu": ["今日は", "いい", "天気ですね"],
     "dependency": [{"id": 0, "head": 2, "rel": "dep"}, {"id": 1, "head": 2, "rel": "dep"}, {"id": 2, "head": 2, "rel": "root"}], ...}

.. note::

    現在公開している係り受け解析モデル(``dep_bccwj_bert_attn`` 、 ``dep_genji_bccwj_attn``)は係り先のみを学習したモデルで、
    係り受け関係のラベル(``nsubj`` 、 ``obj`` など)は推定しません。係り受け関係は根が ``root`` 、それ以外は
    UD の未分類の関係 ``dep`` となり、短単位ごとのラベル(``rel``)は ``_`` になります
    (``conllu`` では cabocha2ud が規則でラベルを付けます)。
    簡易な CoNLL-U 形式(``ud``)で使う文節の主辞は、品詞から決めます(文節内の最後の内容語。助詞・助動詞・補助記号・接尾辞は除き、
    非自立可能の語よりそれ以外の語を優先)。

すでに文節に区切られたデータ(1行1文の JSON)を係り受け解析する場合は ``monaka_cli predict-dep`` を使います(オプションは :ref:`cli-predict-dep`)。
各行には短単位(``tokens``)、短単位品詞(``pos``)、各短単位の文節番号(``bid``)、文節(``bunsetsu``)が必要です。
短単位品詞は UniDic の品詞と活用型をつなげたもの(例: ``動詞-一般-五段-マ行``)です。

.. code-block:: json

    {"sent_id": 0, "text": "子供が本を読む", "tokens": ["子供", "が", "本", "を", "読む"],
     "pos": ["名詞-普通名詞-一般", "助詞-格助詞", "名詞-普通名詞-一般", "助詞-格助詞", "動詞-一般-五段-マ行"],
     "bid": [0, 0, 1, 1, 2], "bunsetsu": ["子供が", "本を", "読む"]}

.. code-block:: sh

    monaka_cli predict-dep dep_bccwj_bert_attn input.jsonl                        # JSON-L で出力
    monaka_cli predict-dep dep_bccwj_bert_attn input.jsonl --encoder-name ud      # 簡易な CoNLL-U 形式で出力

.. _output-formats:

出力形式
=========

``--output-format`` で出力形式を指定します。

.. list-table::
   :header-rows: 1

   * - 指定名
     - 説明
   * - jsonl
     - JSON 形式(1文1行)。 ``monaka_cli parse`` のデフォルト。文節・長単位のスパン(``chunk_span`` 、 ``luw_span`` など)も出力されます。
   * - bunsetsu-split
     - 文節ごとに空白で区切ったテキスト
   * - luw-split
     - 長単位ごとに空白で区切ったテキスト
   * - mecab
     - MeCab 互換の形式。 ``monaka`` のデフォルトで、既定では各行の最後の 2 列が長単位境界と文節境界です。 ``--node-format`` などで出力内容を変更できます。
   * - csv
     - 短単位、品詞、活用形、長単位品詞、文節境界の CSV
   * - cabocha
     - CaboCha 形式
   * - bccwj / bcpexport
     - BCCWJ 開発用の形式(主に ``predict-bccwj`` で使用)

.. code-block:: sh

    monaka -m bccwj_core_bigbird 今日はいい天気ですね --output-format bunsetsu-split

    今日は いい 天気ですね

.. _mecab-format:

MeCab 形式のフォーマット指定
-----------------------------

``mecab`` 形式では、MeCab のフォーマット指定子(``%m`` 、 ``%f[N]`` など)に加えて、以下の指定子を使用できます。

.. list-table::
   :header-rows: 1

   * - 指定子
     - 説明
   * - %l
     - 長単位品詞
   * - %b
     - 文節境界(``B`` / ``I``)

.. code-block:: sh

    monaka -m bccwj_core_bigbird 今日はいい天気ですね --output-format mecab --node-format "%m,%f[0,1,2],%lP,%b\n" --eos-format "\n"

    今日,名詞,普通名詞,副詞可能,名詞-普通名詞-一般,B
    は,助詞,係助詞,*,助詞-係助詞,I
    いい,形容詞,非自立可能,*,形容詞-一般,B
    天気,名詞,普通名詞,一般,名詞-普通名詞-一般,B
    です,助動詞,*,*,助動詞,I
    ね,助詞,終助詞,*,助詞-終助詞,I

.. _parse-options:

主なオプション
================

.. list-table::
   :header-rows: 1

   * - オプション
     - デフォルト
     - 説明
   * - ``-m`` / ``--model``
     - bccwj_core_bigbird_onnx_int8
     - 長単位・文節解析モデル(モデル名かモデルフォルダ。カンマ区切りでアンサンブル)。 ``monaka_cli parse`` では最初の引数で指定します。
   * - ``-d`` / ``--dic``
     - gendai
     - 短単位解析に用いる UniDic 辞書名(辞書置き場内のフォルダ名)、または辞書フォルダへのパス。
       ``monaka`` では、未インストールの辞書名を指定すると自動でダウンロードします。
   * - ``--dic-dir``
     - ``MONAKA_DIC_DIR`` 、なければ ~/.cache/monaka
     - UniDic 辞書置き場
   * - ``--model-dir``
     - ``MONAKA_MODEL_DIR`` 、なければ ~/.cache/monaka
     - 解析モデル置き場
   * - ``--device``
     - cpu
     - ``cpu`` 、もしくは使用する GPU の番号(例: ``0``)
   * - ``--batch``
     - 8
     - バッチサイズ。GPU のメモリが不足する場合は小さくしてください。
   * - ``-f`` / ``--output-format``
     - mecab(係り受け解析時は tree)
     - 出力形式(上記参照)。 ``monaka_cli parse`` ではデフォルトが jsonl で、 ``-f`` は使えません。
   * - ``--tokenizer``
     - mecab
     - 短単位解析器
   * - ``--dep``
     -
     - 文節係り受け解析も行います(モデルは ``dep_bccwj_bert_attn_onnx_int8`` 。 ``monaka`` のみ)
   * - ``--dep-model``
     -
     - 係り受け解析モデル。指定すると文節係り受け解析も行います(:ref:`dependency-parsing`)
   * - ``--node-format`` / ``--unk-format`` / ``--bos-format`` / ``--eos-format``
     -
     - ``mecab`` 形式での、語・未知語・文頭・文末の出力フォーマット

すべてのオプションは ``monaka --help`` (``monaka_cli parse --help``)もしくは :ref:`cli-monaka` で確認できます。
``monaka --version`` でバージョンを表示します。

Python からの利用
==================

:py:class:`~monaka.predictor.EnsemblePredictor` を使うと、Python のプログラムから解析できます。
モデル名からモデルフォルダへの変換(と未インストール時のダウンロード)には
:py:func:`~monaka.cli.resolve_model_dirs` が使えます。

.. code-block:: python

    from monaka.cli import resolve_model_dirs
    from monaka.predictor import EnsemblePredictor

    # model_dir を省略すると、環境変数 MONAKA_MODEL_DIR か ~/.cache/monaka を使う
    model_dirs = resolve_model_dirs("bccwj_core_bigbird", model_dir="~/monaka_models")
    predictor = EnsemblePredictor(model_dirs, device="cpu")

    sentences = ["今日はいい天気ですね", "今は昔竹取の翁といふものありけり"]
    for result in predictor.predict(sentences,
                                    suw_tokenizer="mecab",
                                    # dic_path を省略すると、環境変数 MONAKA_DIC_DIR か ~/.cache/monaka を使う
                                    suw_tokenizer_option={"dic": "gendai", "dic_path": "/usr/local/lib/mecab/dic"},
                                    encoder_name="jsonl",
                                    batch_size=8):
        print(result)

置き場所の決定には :py:func:`~monaka.predictor.get_dic_dir` 、 :py:func:`~monaka.predictor.get_model_dir` 、
辞書名から辞書フォルダへの変換には :py:func:`~monaka.predictor.resolve_dic` が使えます。

.. _web-server:

Web サーバでの利用
===================

``monaka_server`` で解析用の Web サーバを起動し、HTTP の POST で解析することもできます(オプションは :ref:`cli-monaka-server` 、クライアントは :ref:`cli-request`)。

.. code-block:: sh

    monaka_server --model-dir ~/monaka_models --dic-dir /usr/local/lib/mecab/dic

``--model-dir`` 、 ``--dic-dir`` を省略した場合は、環境変数 ``MONAKA_MODEL_DIR`` 、 ``MONAKA_DIC_DIR`` 、
それもなければ ``~/.cache/monaka`` を使います。
サーバはモデルの自動ダウンロードを行わないため、使用するモデルは事前に ``monaka_cli download`` でモデル置き場に置いてください。

``<サーバ>/model/<モデル名>/dic/<辞書名>/parse`` に、解析する文と出力形式を JSON で送ります。

.. code-block:: sh

    curl -X POST http://127.0.0.1:5000/model/all_in_one/dic/wabun/parse \
         -H "Content-Type: application/json" \
         -d '{"sentence": ["今は昔竹取の翁といふものありけり"], "output_format": "mecab"}'

``monaka_cli request`` コマンドからも同様に送信できます。詳細は ``scripts/monaka_client.sh`` を参照してください。
