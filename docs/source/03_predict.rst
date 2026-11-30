推論(解析)方法
##############

学習済みモデルを用いて、テキストに長単位・文節境界を付与する方法を説明します。
解析は ``monaka`` コマンド(ローカルインストール時は ``python monaka/cli.py``)で行います。

解析の流れは以下の通りです。

#. 短単位解析用の UniDic 辞書をダウンロードする
#. 学習済みモデルをダウンロードする(省略可。初回の解析時に自動でダウンロードされます)
#. ``monaka parse`` もしくは ``monaka predict`` で解析する

準備
================

UniDic 辞書のダウンロード
--------------------------

Monaka は MeCab と UniDic で短単位解析を行い、その結果に対して長単位・文節境界を推定します。
まず、解析対象のテキストに合った UniDic 辞書をダウンロードします。

.. code-block:: sh

    monaka download gendai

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

    monaka parse bccwj_core_bigbird 今日はいい天気ですね --dic /usr/local/lib/mecab/dic/unidic

複数の UniDic を置いている辞書フォルダがある場合は、そのフォルダを辞書置き場に指定すると、
``--dic`` には辞書名(フォルダ名)だけを指定すれば済みます。

.. code-block:: sh

    export MONAKA_DIC_DIR=/usr/local/lib/mecab/dic
    monaka parse bccwj_core_bigbird 今日はいい天気ですね --dic unidic

学習済みモデルのダウンロード
-----------------------------

学習済みモデルは https://github.com/Monaka-AI/datastore で公開されています。
利用可能なモデルとインストール状況は ``monaka models`` で確認できます。

.. code-block:: sh

    monaka models

モデルを事前にダウンロードする場合は、``monaka download`` にモデル名を指定します。
モデルは ``<モデル置き場>/<モデル名>`` に保存されます(モデル置き場はデフォルトでは ``~/.cache/monaka`` 。
:ref:`data-dirs` を参照)。
既にインストール済みのモデルを取得し直す場合は ``--force`` を付けてください。

.. code-block:: sh

    monaka download bccwj_core_bigbird

なお、``monaka parse`` や ``monaka predict`` でインストールされていないモデル名を指定した場合は、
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

``monaka download`` はそれぞれの置き場所に保存し、 ``monaka parse`` 、 ``monaka predict`` 、
``monaka models`` 、 ``monaka_server`` はそれぞれの置き場所から辞書・モデルを探します。

.. code-block:: sh

    # 環境の MeCab 辞書置き場に UniDic を、ホームディレクトリにモデルを置く例
    export MONAKA_DIC_DIR=/usr/local/lib/mecab/dic
    export MONAKA_MODEL_DIR=~/monaka_models

    monaka download wabun                  # -> /usr/local/lib/mecab/dic/wabun
    monaka download bccwj_core_bigbird     # -> ~/monaka_models/bccwj_core_bigbird_cv0 ...

    # 一時的に別の場所を使う場合はオプションで指定
    monaka parse bccwj_core_bigbird 今は昔竹取の翁といふものありけり --dic wabun --model-dir /data/models

以前のバージョンでデフォルトだった ``monaka/resource`` (パッケージ内のフォルダ)にインストールした辞書・モデルも、
そのまま使えます(置き場所に見つからない場合は ``monaka/resource`` も探します)。

辞書置き場への書き込みに管理者権限が必要な場合は、書き込み可能な場所を指定してください。
ダウンロード中のファイルは置き場所の中に一時的に作られ、中断や失敗の際は削除されます。

モデルの指定方法
================

``monaka parse`` 、 ``monaka predict`` の第1引数(``MODEL``)には、以下のいずれかを指定します。

* モデル名(例: ``bccwj_core_bigbird``)。未インストールの場合は自動でダウンロードされます。
* 学習済みモデルのフォルダへのパス(``monaka_train`` で学習したモデルなど)。

アンサンブル
-------------

Monaka は複数のモデルの出力を平均するアンサンブルで解析します。

* フォルダ内に ``config.json`` がなく、サブフォルダ(``cv_0`` 、 ``cv_1`` …)にモデルがある場合は、
  それらすべてを自動でアンサンブルします。
* モデル名やパスをカンマ区切りで並べると、それらをアンサンブルします。

.. code-block:: sh

    monaka parse bccwj_core_bigbird_cv0,bccwj_core_bigbird_cv1 今日はいい天気ですね
    monaka parse /path/to/my_model,bccwj_core_bigbird_cv2 今日はいい天気ですね

アンサンブルする複数のモデルは、同じラベル体系(``labels.json``)で学習されている必要があります。
ラベルや設定は、指定した最初のモデルのものが使われます。

文節係り受け解析のモデルも、同じ方法でアンサンブルできます(``monaka predict-dep`` 、DSL の ``dependency`` コンポーネント、
MCP サーバーの ``--dep-model``)。係り先は各モデルの確率の平均、係り受け関係ラベルは各モデルの出力の平均から求めます。
係り受け解析モデルでは、設定(``config.json`` の ``model_name`` と ``model_config``)と
ラベル(``labels.json`` 、 ``rels.json`` 、 ``pos.json``)がすべてのモデルで一致している必要があり、
異なる場合はエラーになります。

.. code-block:: sh

    # cv_0, cv_1, ... のサブフォルダを持つフォルダを指定すると、すべてをアンサンブルする
    monaka predict-dep /path/to/dep_model input.jsonl --encoder-name cabocha
    # カンマ区切りで複数のモデルを指定する
    monaka predict-dep /path/to/dep_cv0,/path/to/dep_cv1 input.jsonl

文の解析 (parse)
=================

``monaka parse`` は、コマンドラインで与えた文、もしくは1行1文のテキストファイルを解析します。

.. code-block:: sh

    monaka parse bccwj_core_bigbird 今日はいい天気ですね --dic gendai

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

ファイルを解析する場合は、ファイルのパスを1つだけ指定します。
``#`` で始まる行は解析せず、そのまま出力します(メタ情報の保持などに使えます)。

.. code-block:: sh

    monaka parse bccwj_core_bigbird input.txt --output-format mecab > output.txt

JSON-L ファイルの解析 (predict)
================================

``monaka predict`` は、各行に ``sentence`` フィールドを持つ JSON-L ファイルを解析します。

.. code-block:: json

    {"sentence": "今日はいい天気ですね"}
    {"sentence": "今は昔竹取の翁といふものありけり"}

.. code-block:: sh

    monaka predict bccwj_core_bigbird input.jsonl --device 0 --batch 16 > output.jsonl

オプションは ``monaka parse`` と同じです。

出力形式
=========

``--output-format`` で出力形式を指定します。

.. list-table::
   :header-rows: 1

   * - 指定名
     - 説明
   * - jsonl
     - JSON 形式(1文1行)。デフォルト。文節・長単位のスパン(``chunk_span`` 、 ``luw_span`` など)も出力されます。
   * - bunsetsu-split
     - 文節ごとに空白で区切ったテキスト
   * - luw-split
     - 長単位ごとに空白で区切ったテキスト
   * - mecab
     - MeCab 互換の形式。 ``--node-format`` などで出力内容を変更できます。
   * - csv
     - 短単位、品詞、活用形、長単位品詞、文節境界の CSV
   * - cabocha
     - CaboCha 形式
   * - bccwj / bcpexport
     - BCCWJ 開発用の形式(主に ``predict-bccwj`` で使用)

.. code-block:: sh

    monaka parse bccwj_core_bigbird 今日はいい天気ですね --output-format bunsetsu-split

    今日は いい 天気ですね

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

    monaka parse bccwj_core_bigbird 今日はいい天気ですね --output-format mecab --node-format "%m,%f[0,1,2],%l,%b\n" --eos-format "\n"

    今日,名詞,普通名詞,副詞可能,名詞-普通名詞-一般,B
    は,助詞,係助詞,*,助詞-係助詞,I
    いい,形容詞,非自立可能,*,形容詞-一般,B
    天気,名詞,普通名詞,一般,名詞-普通名詞-一般,B
    です,助動詞,*,*,助動詞,I
    ね,助詞,終助詞,*,助詞-終助詞,I

主なオプション
================

.. list-table::
   :header-rows: 1

   * - オプション
     - デフォルト
     - 説明
   * - ``--dic``
     - gendai
     - 短単位解析に用いる UniDic 辞書名(辞書置き場内のフォルダ名)、または辞書フォルダへのパス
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
   * - ``--output-format``
     - jsonl
     - 出力形式(上記参照)
   * - ``--tokenizer``
     - mecab
     - 短単位解析器
   * - ``--node-format`` / ``--unk-format`` / ``--bos-format`` / ``--eos-format``
     -
     - ``mecab`` 形式での、語・未知語・文頭・文末の出力フォーマット

すべてのオプションは ``monaka parse --help`` で確認できます。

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

Web サーバでの利用
===================

``monaka_server`` で解析用の Web サーバを起動し、HTTP の POST で解析することもできます。

.. code-block:: sh

    monaka_server --model-dir ~/monaka_models --dic-dir /usr/local/lib/mecab/dic

``--model-dir`` 、 ``--dic-dir`` を省略した場合は、環境変数 ``MONAKA_MODEL_DIR`` 、 ``MONAKA_DIC_DIR`` 、
それもなければ ``~/.cache/monaka`` を使います。
サーバはモデルの自動ダウンロードを行わないため、使用するモデルは事前に ``monaka download`` でモデル置き場に置いてください。

``<サーバ>/model/<モデル名>/dic/<辞書名>/parse`` に、解析する文と出力形式を JSON で送ります。

.. code-block:: sh

    curl -X POST http://127.0.0.1:5000/model/all_in_one/dic/wabun/parse \
         -H "Content-Type: application/json" \
         -d '{"sentence": ["今は昔竹取の翁といふものありけり"], "output_format": "mecab"}'

``monaka request`` コマンドからも同様に送信できます。詳細は ``scripts/monaka_client.sh`` を参照してください。
