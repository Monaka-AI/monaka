モデル学習方法
##############

Monaka の解析モデルを学習する方法を説明します。学習は ``monaka_train`` コマンド
(ローカルインストール時は ``python monaka/train_cli.py``)で行います。サブコマンドの一覧は :ref:`cli-monaka-train` を参照してください。

学習には追加のパッケージが必要です。pip でインストールする場合は extras の ``train`` を指定してください
(学習した文節係り受けモデルで解析する場合は ``dep`` も指定します)。

.. code-block:: sh

    pip install "monaka[train]"

学習の流れはどのモデルでも共通です。

#. 学習データを JSON-L 形式で用意する
#. ラベル・品詞の辞書を作る(``create-vocab``)
#. 必要に応じて学習・開発・評価データに分割する(``create-split``)
#. 設定ファイル(JSON)を用意する
#. 学習する(``train`` / ``train-cv``)

長単位・文節境界モデル
=======================

``monaka`` などで使う、長単位の境界・品詞と文節境界を推定するモデルです。

データセットの形式
-------------------

各行が以下のフィールドを持つ JSON-L ファイルを用意します。

.. code-block:: json

    {
        "sentence": "今日はいい天気ですね",
        "tokens": ["今日", "は", "いい", "天気", "です", "ね"],
        "pos": ["名詞-普通名詞-副詞可能", "助詞-係助詞", "形容詞-非自立可能-形容詞", "名詞-普通名詞-一般", "助動詞-助動詞-デス", "助詞-終助詞"],
        "labels": ["BB名詞-普通名詞-一般", "IB助詞-係助詞", "BB形容詞-一般-形容詞", "BB名詞-普通名詞-一般", "IB助動詞-助動詞-デス", "IB助詞-終助詞"]
    }

.. list-table::
   :header-rows: 1

   * - フィールド
     - 内容
   * - sentence
     - 文
   * - tokens
     - 短単位の列
   * - pos
     - 短単位品詞の列(UniDic の品詞を ``-`` でつないだもの)
   * - labels
     - 短単位ごとの正解ラベル

``labels`` は、短単位ごとに「文節境界(``B`` / ``I``)」「長単位境界(``B`` / ``I``)」「長単位品詞」を
この順につないだものです(:py:class:`~monaka.predictor.LUWChunkDecoder` の形式)。

.. _train-ud2jsonl:

UD Japanese のデータからの変換
-------------------------------

文節・長単位の情報(``misc`` の ``BunsetuBILabel`` 、 ``LUWBILabel`` 、 ``LUWPOS``)を含む
UD Japanese の CoNLL-U ファイルは、 ``ud2jsonl`` で上記の形式に変換できます。

.. code-block:: sh

    monaka_train ud2jsonl ja_gsd-ud-train.conllu ja_gsd-ud-train.jsonl
    monaka_train ud2jsonl ja_gsd-ud-dev.conllu ja_gsd-ud-dev.jsonl
    monaka_train ud2jsonl ja_gsd-ud-test.conllu ja_gsd-ud-test.jsonl

``--labeling`` で付与するラベルを選べます(既定は ``luw-bunsetsu``)。

.. list-table::
   :header-rows: 1

   * - 指定
     - ラベル
   * - luw-bunsetsu
     - 文節境界 + 長単位境界 + 長単位品詞
   * - luw
     - 長単位境界 + 長単位品詞
   * - bunsetsu
     - 文節境界
   * - comainu
     - 文節境界 + 長単位境界(+ 短単位品詞が長単位品詞に含まれる場合は ``a``)

.. _train-vocab:

ラベル・品詞辞書の作成
-----------------------

学習・開発・評価に使うすべてのデータから、ラベルと品詞の辞書を作ります。

.. code-block:: sh

    monaka_train create-vocab vocab ja_gsd-ud-train.jsonl ja_gsd-ud-dev.jsonl ja_gsd-ud-test.jsonl

出力先(この例では ``vocab``)に ``labels.json`` 、 ``pos.json`` 、 ``rels.json`` が作られます。

.. _train-split:

データの分割(交差検定)
-------------------------

学習・開発・評価データが分かれていない場合は、 ``create-split`` で分割できます。
``--folds`` で指定した数だけ、 ``train.{k}.jsonl`` 、 ``dev.{k}.jsonl`` 、 ``test.{k}.jsonl`` が作られます。
各分割の評価データは重ならないように選ばれます。

.. code-block:: sh

    monaka_train create-split split corpus_a.jsonl corpus_b.jsonl --dev-ratio 0.05 --test-ratio 0.05 --folds 3

設定ファイル
-------------

学習の設定は JSON ファイルで与えます。例は ``config/luw_chunk_base.config.json`` にあります。

.. code-block:: json

    {
        "train_files": ["ja_gsd-ud-train.jsonl"],
        "dev_files": ["ja_gsd-ud-dev.jsonl"],
        "test_files": null,
        "dataeset_options": {
            "label_file": "vocab/labels.json",
            "pos_file": "vocab/pos.json",
            "lm_tokenizer": "bert-tohoku-ja",
            "lm_tokenizer_config": {},
            "pos_as_tokens": false,
            "label_for_all_subwords": true,
            "max_length": 512
        },
        "model_name": "SeqTagging",
        "model_config": {
            "n_pos_emb": 256,
            "pos_dropout": 0.5,
            "mlp_dropout": 0.5,
            "lm_class_name": "AutoLM",
            "lm_class_config": {
                "model": "cl-tohoku/bert-base-japanese-whole-word-masking",
                "requires_grad": true,
                "use_scalar_mix": false,
                "sclar_mix_dropout": 0.5,
                "use_attentions": false
            },
            "pos_padding_idx": 1
        },
        "batch_size": 32,
        "epochs": 50,
        "lr": 2e-5,
        "decay": 0.75,
        "decay_steps": 5000,
        "evaluate_step": 500
    }

各フィールドは :py:class:`~monaka.trainer.Trainer` の引数に対応します。主なものは以下の通りです。

.. list-table::
   :header-rows: 1

   * - フィールド
     - 内容
   * - train_files / dev_files / test_files
     - 学習・開発・評価データ(``test_files`` は省略可)
   * - dataeset_options
     - データセットの設定。 ``label_file`` 、 ``pos_file`` には ``create-vocab`` で作った辞書を指定します。
       ``lm_tokenizer`` は言語モデルに合わせたトークナイザ(:py:class:`~monaka.tokenizer.Tokenizer` の登録名)です。
   * - model_name
     - モデルのクラス(:py:class:`~monaka.model.LUWParserModel` の登録名。 ``SeqTagging`` など)
   * - model_config.lm_class_name / lm_class_config
     - 言語モデルのクラス(:py:class:`~monaka.module.LMEmbedding` の登録名。 ``AutoLM`` など)と、
       使用する事前学習済み言語モデル(``model`` に Hugging Face のモデル名)
   * - batch_size / epochs / lr / decay / decay_steps / evaluate_step
     - バッチサイズ、エポック数、学習率、学習率の減衰率・減衰間隔、開発データで評価する間隔(ステップ数)

``config/`` には、BCCWJ や各時代のデータ向けの設定例(``luw_chunk_bccwj.json`` 、
``luw_chunk_heian_pooling.json`` など)もあります。

.. _train-run:

学習の実行
-----------

.. code-block:: sh

    monaka_train train --device 0 config/luw_chunk_base.config.json exp/gsd

``--device`` には ``cpu`` か GPU の番号を指定します。分散学習を行う場合は ``--local-rank`` も指定します。
設定ファイルの値は、以下のオプションで上書きできます。

.. list-table::
   :header-rows: 1

   * - オプション
     - 内容
   * - ``--train-files`` / ``--dev-files`` / ``--test-files``
     - 学習・開発・評価データ(ワイルドカード可、複数指定可)
   * - ``--vocab-dir``
     - ``labels.json`` 、 ``pos.json`` のあるフォルダ

``create-split`` で分割したデータで交差検定を行う場合は、 ``train-cv`` を使うと、
分割ごとに ``<出力先>/cv_0`` 、 ``cv_1`` … にモデルを学習します。

.. code-block:: sh

    monaka_train train-cv --device 0 --data-dir split config/luw_chunk_base.config.json exp/gsd_cv

.. _train-results:

学習結果
---------

出力先には以下が保存されます。

.. list-table::
   :header-rows: 1

   * - ファイル
     - 内容
   * - config.json
     - 学習に使った設定
   * - labels.json / pos.json
     - 学習データから作られたラベル・品詞の辞書(推論時に使われます)
   * - best_at_<エポック>.pt
     - 開発データで最も良かった時点のモデル(推論時は最も新しいものが使われます)
   * - tb/
     - TensorBoard のログ

学習の様子は TensorBoard で確認できます。

.. code-block:: sh

    tensorboard --logdir exp/gsd/tb

``delete-old-bests`` で、最も新しい ``best_at_*.pt`` 以外を削除できます。

.. code-block:: sh

    monaka_train delete-old-bests exp/gsd

学習したモデルを推論に使うには、出力先のフォルダのパスを ``monaka`` などに指定します。
``train-cv`` の出力先(``cv_*`` を含むフォルダ)を指定すると、
各分割のモデルをアンサンブルして解析します(:doc:`03_predict` を参照)。

.. code-block:: sh

    monaka -m exp/gsd 今日はいい天気ですね
    monaka -m exp/gsd_cv 今日はいい天気ですね     # cv_0, cv_1, ... のアンサンブル

.. _train-dep:

文節係り受けモデル
===================

文節係り受け解析モデル(:py:class:`~monaka.dsl.DependencyParser` などで使うモデル)は、
``--trainer-name dependency`` で学習します。

データは各行が以下のフィールドを持つ JSON-L ファイルです(:py:class:`~monaka.dataset.ChunkDepJsonLDataset`)。

.. list-table::
   :header-rows: 1

   * - フィールド
     - 内容
   * - sent_id / text
     - 文 ID、文
   * - tokens / pos
     - 短単位の列、短単位品詞の列
   * - bunsetsu
     - 文節の表層形の列
   * - bid
     - 短単位ごとの文節番号
   * - rel
     - 短単位ごとの係り受けラベル(文節の主辞は ``shead``)
   * - dependency
     - 文節ごとの係り受け ``{"id": 文節番号, "head": 係り先の文節番号, "rel": 係り受け関係}``

設定例は ``config/chunK_dep.json`` です。 ``create-vocab`` で作る ``rels.json`` を ``rel_file`` に指定します。

.. code-block:: sh

    monaka_train create-vocab vocab_dep dep-train.jsonl dep-dev.jsonl dep-test.jsonl
    monaka_train train --device 0 --trainer-name dependency config/chunK_dep.json exp/dep

係り受けモデルは出力先に ``best.pt`` として保存され、 ``labels.json`` 、 ``rels.json`` 、 ``pos.json`` も
同じフォルダに作られます。推論時はこのフォルダを指定します。

.. _train-lemma:

長単位語彙素モデル
===================

長単位の語彙素を推定するモデル(:py:class:`~monaka.dsl.LUWLemmatizer` などで使うモデル)は、
``--trainer-name lemma-decoder`` で学習します。
データは長単位ごとの JSON(:py:class:`~monaka.dataset.LemmaJsonDataset`)で、
``create-lemma-split`` で学習・開発・評価データに分割できます。
設定例は ``config/lemma_full.json`` などです。

.. code-block:: sh

    monaka_train create-lemma-split lemma_split lemma.json --folds 3
    monaka_train train --device 0 --trainer-name lemma-decoder config/lemma_full.json exp/lemma
