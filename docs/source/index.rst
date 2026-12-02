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

