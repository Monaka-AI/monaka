使い方
##########

インストール
===============

Monakaの導入は、git リポジトリからpipインストールか、クローンなどでローカルにおいたMonaka環境にPYTHONPATHを設定することで動作します。
Python 3.9 以上が必要です。

GPU を使う場合は、先に `PyTorch の公式手順 <https://pytorch.org/get-started/locally/>`_ に従って、
環境(CUDA のバージョンなど)に合った torch をインストールしてください。
インストールしていない場合は、標準の torch が自動でインストールされます。

.. code-block::
    :caption: git リポジトリからのpipインストール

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
    :caption: git リポジトリからのpipインストール(係り受け解析と学習を含む)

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
     - monaka/cli.py
   * - 学習
     - monaka_train
     - monaka/train_cli.py
   * - Webサーバ
     - monaka_server
     - monaka/server.py

このドキュメントでは、pipインストール時をベースに解説を行います。

学習済みモデル
================

学習済みモデルは
https://github.com/Monaka-AI/datastore

にて公開されています。

使用可能なモデルは上記学習済みモデルのサイトを参照してください。
モデルは ``monaka download <モデル名>`` で取得できるほか、解析時にモデル名を指定すると自動でダウンロードされます。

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

