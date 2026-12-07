MCP サーバー (monaka_mcp)
#########################

``monaka_mcp`` は、Monaka を `MCP (Model Context Protocol) <https://modelcontextprotocol.io/>`_
のサーバーとして動かすコマンドです。Claude などの MCP クライアントから、文節区切り・長単位解析・
文節係り受け解析をツールとして呼び出せます。

インストール
=============

Python 3.11 以上が必要です。 ``mcp`` extra を付けてインストールします
(``parse`` ツールを使う場合は ``dep`` も必要です)。

.. code-block:: sh

    pip install "monaka[mcp,dep]"

解析に使う UniDic 辞書は、あらかじめ ``monaka_cli download`` でインストールしておきます
(辞書・モデルの置き場所は :ref:`data-dirs` と同じ設定に従います)。

.. code-block:: sh

    monaka_cli download gendai
    monaka_cli download wabun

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
     - ``cabocha`` (CaboCha 形式) / ``json`` / ``conllu`` (UD 形式)
   * - ``list_dictionaries``
     - 時代別辞書 (UniDic) の一覧
     - JSON
   * - ``get_usage``
     - 呼び出した利用者の今月の利用文数と残り文数 (利用量を計測している場合)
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
``unit``
    ``parse`` の ``conllu`` の語の単位 (``parse`` のみ)。 ``suw`` (短単位、既定) か ``luw`` (長単位)。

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

``parse`` の ``conllu`` は、係り受け解析の結果を
`cabocha2ud <https://github.com/udjapanese/cabocha2ud>`_ で Universal Dependencies (UD) の
CoNLL-U 形式に変換して返します (BCCWJ の変換規則。 ``monaka --dep -f conllu`` と同じ変換です)。
UPOS、UD の依存関係ラベル、語単位の主辞が付き、文の区切りは空行、 ``sent_id`` は 1 からの通し番号です。
``unit`` に ``luw`` を指定すると長単位を単位とする UD を返します。
cabocha2ud が変換できなかった文は、 ``# text`` と ``# error`` のコメント行だけになります。

.. code-block:: text

    # sent_id = 1
    # text = 今日はいい天気ですね。
    1	今日	今日	NOUN	名詞-普通名詞-副詞可能	_	4	nsubj	_	BunsetuBILabel=B|...
    2	は	は	ADP	助詞-係助詞	_	1	case	_	BunsetuBILabel=I|...
    3	いい	良い	ADJ	形容詞-非自立可能-形容詞	_	4	acl	_	BunsetuBILabel=B|...
    4	天気	天気	NOUN	名詞-普通名詞-一般	_	0	root	_	BunsetuBILabel=B|...
    5	です	です	AUX	助動詞-助動詞-デス	_	4	cop	_	BunsetuBILabel=I|...
    6	ね	ね	PART	助詞-終助詞	_	4	mark	_	BunsetuBILabel=I|...
    7	。	。	PUNCT	補助記号-句点	_	4	punct	_	BunsetuBILabel=I|...

``conllu`` は、サーバーに cabocha2ud が用意されている場合だけ使えます
(``monaka_cli download cabocha2ud`` で取得。置き場は ``MONAKA_CABOCHA2UD_DIR``)。
サーバーは実行中に cabocha2ud をインストールしないため、用意されていなければエラーを返します。
cabocha2ud は別プロセスとして 1 つ常駐させ (``--preload`` を付けた場合は起動時に)、変換のたびに要求を送ります。
変換は 1 件ずつ順番に行い、ワーカーが応答しなくなった場合は止めて、次の変換のときに起動し直します。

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

HTTP で公開する
-----------------

``--transport streamable-http`` で、Streamable HTTP のサーバーとして動きます。
エンドポイントは ``/mcp`` 、ポートは ``--port`` (既定は環境変数 ``PORT`` 、なければ 8000) です。
複数のインスタンスに振り分けられても動くよう、セッションを持たない (stateless) モードで動かします。

.. code-block:: sh

    export MONAKA_MCP_API_KEYS=<APIキー>
    monaka_mcp --transport streamable-http --host 0.0.0.0 --dep-model dep_bccwj_bert_attn --preload

``--preload`` を付けると、起動時にモデルを読み込みます (最初のリクエストが遅くならないようにするため)。

既定では、ONNX (int8) に書き出したモデル(:ref:`onnx`) ``bccwj_core_bigbird_onnx_int8`` と
``dep_bccwj_bert_attn_onnx_int8`` を使います (onnxruntime は monaka の依存パッケージです)。
CPU では PyTorch のモデルより約5倍速くなります。PyTorch のモデルを使う場合は ``--model`` と ``--dep-model`` で指定します。

クライアントからは、API キーをヘッダーに付けて接続します。

.. code-block:: sh

    claude mcp add --transport http monaka https://<ホスト>/mcp --header "Authorization: Bearer <APIキー>"

OAuth で認証する
------------------

Claude のカスタムコネクタなどから利用者ごとにサインインしてもらう場合は、OAuth の認可サーバーを使います。
サーバーは MCP の認可仕様に沿った保護リソース (resource server) として動き、認可サーバーが発行した
アクセストークン (JWT) を検証します。OpenID Connect に対応した認可サーバー (Auth0 など) が使えます。

.. code-block:: sh

    export MONAKA_MCP_OAUTH_ISSUER=https://<認可サーバー>/
    export MONAKA_MCP_RESOURCE_URL=https://<ホスト>/mcp
    monaka_mcp --transport streamable-http --host 0.0.0.0 --preload

* ``/.well-known/oauth-protected-resource`` (と ``/.well-known/oauth-protected-resource/mcp``) で、
  保護リソースメタデータ (RFC 9728) を返します。クライアントはここから認可サーバーを見つけます。
* 未認証のリクエストには 401 と ``WWW-Authenticate: Bearer resource_metadata="..."`` を返します。
* トークンの署名鍵は issuer の ``.well-known/openid-configuration`` にある ``jwks_uri`` から取得してキャッシュし、
  issuer・audience・有効期限を確認します。
* API キー (``MONAKA_MCP_API_KEYS``) と併用できます。どちらかで認証できればよく、
  バッチ処理や開発用には API キーを使えます。
* 認証された利用者は :py:func:`monaka.mcpserver.current_principal` で取得でき、
  利用量の計測にも使われます (OAuth ではトークンの ``sub``)。

利用量の計測と無制限アカウント
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

``MONAKA_MCP_USAGE_BACKEND`` を ``memory`` (開発・テスト用) か ``firestore`` (Google Cloud Firestore。
``pip install "monaka[mcp-firestore]"`` が必要) にすると、利用者ごとに解析した文数を数えます。

* 利用者は OAuth のトークンの ``sub`` で区別します。解析の前に残り文数を確認し、足りなければ
  エラー (``MONAKA_MCP_PURCHASE_URL`` を設定すると購入ページの案内付き) を返します。
  解析に成功した文数だけを数えます。
* 文数は、その月のプランの文数 → パック残高の順に減らします。月の区切りは日本時間の月初で、
  プランの文数は翌月に繰り越しません。パック残高に期限 (``credits_until``) がある場合、期限を過ぎた残高は使えません。

  .. list-table::
     :header-rows: 1

     * - プラン
       - 月の文数
     * - ``free``
       - ``MONAKA_MCP_FREE_QUOTA`` (既定: 100)
     * - ``light``
       - 10,000
     * - ``standard``
       - 40,000

* 管理者・開発者・テストユーザーには、無制限の権限を付けられます (期限付きにもできます)。
  無制限の利用者も、文数は記録します。
* API キーでの呼び出しは無制限 (内部・サービス用) として記録だけします。認証なしの呼び出しは数えません。
* 利用者は ``get_usage`` ツールで、自分の利用者 ID と残り文数を確認できます。
* 保存先にアクセスできない場合は、安全のため解析せずにエラーを返します (解析後の記録に失敗した場合は、
  ログに残して結果を返します)。

権限やプランは ``monaka_mcp_admin`` コマンドで設定します (保存先は同じ環境変数で指定します)。

.. code-block:: sh

    export MONAKA_MCP_USAGE_BACKEND=firestore
    # テストユーザーに無制限の権限を付ける (tester は期限を省略すると 90 日)
    monaka_mcp_admin grant "google-oauth2|1234567890" --role tester
    # 開発者に無期限で付ける / 期限を指定する
    monaka_mcp_admin grant "auth0|abcdef" --role developer
    monaka_mcp_admin grant "auth0|abcdef" --role admin --until 2027-03-31
    # 取り消す
    monaka_mcp_admin revoke "auth0|abcdef"
    # 利用状況を見る、無制限の利用者の一覧
    monaka_mcp_admin show "auth0|abcdef"
    monaka_mcp_admin list --unlimited
    # プラン・パック残高を手動で設定する (テスト用や、課金サービスを使わずに付与する場合)
    monaka_mcp_admin set-plan "auth0|abcdef" light --until 2027-01-31
    monaka_mcp_admin add-credits "auth0|abcdef" 4000 --days 365

管理コマンドの操作は、保存先に記録します (Firestore では ``admin_log`` コレクション)。

回数制限
^^^^^^^^

HTTP で公開する場合は、回数制限がかかります (``streamable-http`` のみ)。

* 呼び出し元ごとに、1分あたり ``MONAKA_MCP_RATE_LIMIT`` 回 (既定: 120) までリクエストを受け付けます。
  呼び出し元は、OAuth なら利用者 (トークンの ``sub``)、API キーならキー、認証なしならクライアントの IP です。
  MCP クライアントは1回のツール呼び出しで数回リクエストを送ることがあるため、余裕を持たせてあります。
* API キーやトークンの総当たりを防ぐため、同じ IP からの認証の失敗が1分あたり
  ``MONAKA_MCP_AUTH_FAIL_LIMIT`` 回 (既定: 10) を超えると、その IP からのリクエストは
  (正しいキーでも) しばらく受け付けません。
* 上限を超えたリクエストには ``429 Too Many Requests`` と ``Retry-After`` (秒) を返します。
* 制限はプロセスごとにかかります。複数のプロセス (インスタンス) で動かす場合、全体ではその数だけ多く通ります。

.. _mcp-args:

コマンドライン引数
===================

他のコマンドのオプションは :ref:`cli-reference` を参照してください。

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

.. _mcp-env:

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
     - HTTP で受け付ける API キー (カンマ区切り)。 ``Authorization: Bearer <キー>`` または
       ``X-API-Key: <キー>`` で送る
   * - ``MONAKA_MCP_OAUTH_ISSUER``
     - OAuth 認可サーバーの issuer (例: ``https://<認可サーバー>/``)。指定するとアクセストークン (JWT) を受け付ける
   * - ``MONAKA_MCP_RESOURCE_URL``
     - このサーバーの公開 URL (例: ``https://<ホスト>/mcp``)。OAuth を使う場合は必須
   * - ``MONAKA_MCP_OAUTH_AUDIENCE``
     - アクセストークンの audience (既定: ``MONAKA_MCP_RESOURCE_URL``)
   * - ``MONAKA_MCP_OAUTH_SCOPES``
     - アクセストークンに必須のスコープ (カンマ区切り。既定: なし)
   * - ``MONAKA_MCP_USAGE_BACKEND``
     - 利用量 (文数) の保存先。 ``none`` (既定。計測しない)、 ``memory`` 、 ``firestore``
   * - ``MONAKA_MCP_FREE_QUOTA``
     - 無料プランの月の文数 (既定: 100)
   * - ``MONAKA_MCP_PURCHASE_URL``
     - 残り文数が足りないときに案内する URL
   * - ``MONAKA_MCP_FIRESTORE_PROJECT`` / ``MONAKA_MCP_FIRESTORE_DATABASE`` / ``MONAKA_MCP_FIRESTORE_PREFIX``
     - Firestore のプロジェクト・データベース・コレクション名の接頭辞 (既定: 実行環境の既定 / ``(default)`` / ``mcp_``)
   * - ``MONAKA_MCP_RATE_LIMIT``
     - 呼び出し元 (利用者・API キー。認証なしの場合はクライアントの IP) ごとの1分あたりの最大リクエスト数
       (既定: 120。0 で無効)
   * - ``MONAKA_MCP_AUTH_FAIL_LIMIT``
     - クライアントの IP ごとの1分あたりの認証失敗の上限 (既定: 10。0 で無効)
   * - ``MONAKA_MCP_PROXY_HOPS``
     - クライアントの IP を ``X-Forwarded-For`` の後ろから何番目で取るか (既定: 1)。
       ``X-Forwarded-For`` を付けるプロキシを何段経由するかに合わせる
   * - ``MONAKA_MODEL_DIR`` / ``MONAKA_DIC_DIR``
     - モデル置き場・辞書置き場 (monaka 共通)
   * - ``MONAKA_CABOCHA2UD_DIR``
     - ``parse`` の ``conllu`` に使う cabocha2ud の置き場 (monaka 共通。既定: ``~/.cache/monaka/cabocha2ud``)

モデルと辞書は、最初の解析のときに読み込みます (``--preload`` を付けた場合は起動時)。
解析は1件ずつ順番に処理します。タイムアウトした場合はクライアントにエラーを返しますが、
実行中の解析は止められないため、裏で最後まで続きます。

制限事項
=========

* API キーか OAuth のどちらも設定しない場合、HTTP でも認証なしで呼び出せます。
* 購入・サブスクの決済は、MCP サーバーとは別の課金サービス (リポジトリの ``billing/``。Stripe を使用) で行います。
  課金サービスは同じ保存先のプラン・パック残高を更新します。
* ``mcp`` パッケージの 1.x と 2.x の両方で動きます。
