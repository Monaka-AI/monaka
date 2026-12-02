MCP サーバー (monaka_mcp)
#########################

``monaka_mcp`` は、Monaka を `MCP (Model Context Protocol) <https://modelcontextprotocol.io/>`_
のサーバーとして動かすコマンドです。Claude などの MCP クライアントから、文節区切り・長単位解析・
文節係り受け解析をツールとして呼び出せます。

インストール
=============

Python 3.10 以上が必要です。 ``mcp`` extra を付けてインストールします
(``parse`` ツールを使う場合は ``dep`` も必要です)。

.. code-block:: sh

    pip install "monaka[mcp,dep]"

解析に使う UniDic 辞書は、あらかじめ ``monaka download`` でインストールしておきます
(辞書・モデルの置き場所は :ref:`data-dirs` と同じ設定に従います)。

.. code-block:: sh

    monaka download gendai
    monaka download wabun

ツール
=======

.. list-table::
   :header-rows: 1
   :widths: 22 30 30

   * - ツール
     - 機能
     - 返す形式 (``output_format``)
   * - ``segment_bunsetsu``
     - 文節区切り
     - ``text`` (1文1行、空白区切り) / ``json``
   * - ``segment_luw``
     - 長単位語区切りと品詞
     - ``text`` (「長単位/品詞」の空白区切り) / ``json``
   * - ``parse``
     - 文節係り受け解析
     - ``cabocha`` (CaboCha 形式) / ``json``
   * - ``list_dictionaries``
     - 時代別辞書 (UniDic) の一覧
     - JSON

解析を行う3つのツールは、次の引数をとります。

``text``
    解析するテキスト。複数の文を含んでよい。改行と「。．！？!?」で文に分割する
    (「」などの括弧の中の記号では区切らない)。
``dic``
    UniDic の辞書名 (既定は現代語の ``gendai``)。 ``list_dictionaries`` で一覧を取得できる。
    辞書名のみ指定でき、フォルダへのパスは指定できない。
``output_format``
    出力形式 (上の表を参照)。

出力例
-------

``segment_bunsetsu`` (``text``):

.. code-block:: text

    今日は いい 天気ですね

``segment_luw`` (``text``):

.. code-block:: text

    今日/名詞-普通名詞-一般 は/助詞-係助詞 いい/形容詞-非自立可能 天気/名詞-普通名詞-一般 です/助動詞 ね/助詞-終助詞

``segment_luw`` の ``json`` では、文ごとに長単位 (``text``, ``pos``, ``lemma``) と、
それを構成する短単位 (``suw``) のリストを返します。

``parse`` (``cabocha``) は、文節行・形態素行・ ``EOS`` の順に出力します。
文節行は ``* <文節番号> <係り先>D <主辞>/<機能語>`` で、根の係り先は ``-1`` です。
形態素行は ``表層形<TAB>UniDic の素性 (カンマ区切り)`` です。

.. code-block:: text

    * 0 2D 0/1
    今日	名詞,普通名詞,副詞可能,*,*,*,キョウ,今日,今日,...
    は	助詞,係助詞,*,*,*,*,ハ,は,は,...
    * 1 2D 0/0
    いい	形容詞,非自立可能,*,*,形容詞,連体形-一般,ヨイ,良い,いい,...
    * 2 -1D 0/2
    天気	名詞,普通名詞,一般,*,*,*,テンキ,天気,天気,...
    です	助動詞,*,*,*,助動詞-デス,終止形-一般,デス,です,です,...
    ね	助詞,終助詞,*,*,*,*,ネ,ね,ね,...
    EOS

``parse`` の ``json`` では、文ごとに文節 (``id``, ``text``, ``head``, ``dep``, ``luw``) のリストを返します。
``head`` は係り先の文節番号 (根は ``-1``)、 ``dep`` は係り受け関係のラベル (根は ``root``) です。
公開している係り受け解析モデル (``dep_bccwj_bert_attn`` など) は係り受け関係のラベルを推定しないため、
根以外の ``dep`` は ``dep`` になります。

.. note::

    上の出力例は形式を示すためのもので、実際の解析結果はモデルや辞書によって異なります。

使い方
=======

Claude Code から使う (ローカル)
---------------------------------

既定では標準入出力 (stdio) で動きます。

.. code-block:: sh

    claude mcp add monaka -- monaka_mcp --dep-model dep_bccwj_bert_attn

Claude Desktop から使う (ローカル)
------------------------------------

``claude_desktop_config.json`` に次のように追加します。

.. code-block:: json

    {
      "mcpServers": {
        "monaka": {
          "command": "monaka_mcp",
          "args": ["--dep-model", "dep_bccwj_bert_attn"]
        }
      }
    }

HTTP で公開する (Cloud Run など)
----------------------------------

``--transport streamable-http`` で、Streamable HTTP のサーバーとして動きます。
エンドポイントは ``/mcp`` 、ポートは ``--port`` (既定は環境変数 ``PORT`` 、なければ 8000) です。
Cloud Run で複数のインスタンスに振り分けられても動くよう、セッションを持たない (stateless) モードで動かします。

.. code-block:: sh

    export MONAKA_MCP_API_KEYS=<APIキー>
    monaka_mcp --transport streamable-http --host 0.0.0.0 --dep-model dep_bccwj_bert_attn --preload

``--preload`` を付けると、起動時にモデルを読み込みます (最初のリクエストが遅くならないようにするため)。

onnxruntime がインストールされていれば (``pip install "monaka[mcp,dep,onnx]"``)、既定で ONNX (int8) に
書き出したモデル(:ref:`onnx`) ``bccwj_core_bigbird_onnx_int8`` と ``dep_bccwj_bert_attn_onnx_int8`` を使います。
CPU では PyTorch のモデルより約5倍速くなります。

Cloud Run 用の ``Dockerfile`` がリポジトリにあります。CPU 版の PyTorch・onnxruntime、ONNX (int8) モデル、
現代語の UniDic (``gendai``) をイメージに含め、実行時は外部にアクセスしません
(古典語の辞書は含めず、 ``MONAKA_MCP_DICTIONARIES=gendai`` で現代語だけを許可しています)。

.. code-block:: sh

    gcloud builds submit --tag asia-northeast1-docker.pkg.dev/<プロジェクト>/monaka/monaka-mcp
    gcloud run deploy monaka-mcp --image asia-northeast1-docker.pkg.dev/<プロジェクト>/monaka/monaka-mcp \
        --region asia-northeast1 --cpu 2 --memory 4Gi --set-env-vars MONAKA_MCP_API_KEYS=<APIキー>

クライアントからは、API キーをヘッダーに付けて接続します。

.. code-block:: sh

    claude mcp add --transport http monaka https://<ホスト>/mcp --header "Authorization: Bearer <APIキー>"

コマンドライン引数
===================

.. list-table::
   :header-rows: 1
   :widths: 25 55

   * - 引数
     - 内容
   * - ``--transport``
     - ``stdio`` (既定) または ``streamable-http``
   * - ``--host`` / ``--port``
     - ``streamable-http`` の待ち受けアドレスとポート (既定: ``127.0.0.1`` / 環境変数 ``PORT`` か 8000)
   * - ``--model``
     - 長単位・文節解析モデル (既定: onnxruntime があれば ``bccwj_core_bigbird_onnx_int8`` 、
       なければ ``bccwj_core_bigbird``)
   * - ``--dep-model``
     - 係り受け解析モデル (例: 現代語は ``dep_bccwj_bert_attn`` 、古典語は ``dep_genji_bccwj_attn``)。
       既定は onnxruntime があれば ``dep_bccwj_bert_attn_onnx_int8`` 、なければ指定なし。
       指定がない (または ``none`` の) 場合、 ``parse`` はエラーを返す。カンマ区切りで複数指定するとアンサンブルする
   * - ``--device``
     - ``cpu`` (既定) または GPU 番号
   * - ``--model-dir`` / ``--dic-dir``
     - モデル置き場・辞書置き場 (:ref:`data-dirs` を参照)
   * - ``--preload``
     - 起動時にモデルを読み込む

環境変数
=========

.. list-table::
   :header-rows: 1
   :widths: 35 45

   * - 環境変数
     - 内容
   * - ``MONAKA_MCP_MODEL``
     - 長単位・文節解析モデル (既定は ``--model`` と同じ)
   * - ``MONAKA_MCP_DEP_MODEL``
     - 係り受け解析モデル (既定は ``--dep-model`` と同じ。カンマ区切りで複数指定するとアンサンブル)
   * - ``MONAKA_MCP_DEVICE``
     - ``cpu`` または GPU 番号 (既定: ``cpu``)
   * - ``MONAKA_MCP_DICTIONARIES``
     - 利用を許可する辞書名 (カンマ区切り。既定: すべて)
   * - ``MONAKA_MCP_MAX_CHARS``
     - 1回の呼び出しの最大文字数 (既定: 5000)
   * - ``MONAKA_MCP_MAX_SENTENCES``
     - 1回の呼び出しの最大文数 (既定: 100)
   * - ``MONAKA_MCP_MAX_SENTENCE_CHARS``
     - 1文の最大文字数 (既定: 300)
   * - ``MONAKA_MCP_TIMEOUT``
     - 1回の呼び出しのタイムアウト秒 (既定: 60)
   * - ``MONAKA_MCP_BATCH_SIZE``
     - 推論時のバッチサイズ (既定: 8)
   * - ``MONAKA_MCP_API_KEYS``
     - HTTP で受け付ける API キー (カンマ区切り)。設定すると、リクエストに
       ``Authorization: Bearer <キー>`` または ``X-API-Key: <キー>`` が必要になる
   * - ``MONAKA_MODEL_DIR`` / ``MONAKA_DIC_DIR``
     - モデル置き場・辞書置き場 (monaka 共通)

モデルと辞書は、最初の解析のときに読み込みます (``--preload`` を付けた場合は起動時)。
解析は1件ずつ順番に処理します。タイムアウトした場合はクライアントにエラーを返しますが、
実行中の解析は止められないため、裏で最後まで続きます。

制限事項
=========

* OAuth による認可、利用量 (文数) の計測、課金には、まだ対応していません。
  利用量の計測は :py:func:`monaka.mcpserver.record_usage` に追加する予定です。
* ``mcp`` パッケージの 1.x と 2.x の両方で動きます。
