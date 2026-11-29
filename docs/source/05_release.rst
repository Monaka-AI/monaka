リリース手順(開発者向け)
##########################

Monaka を PyPI に公開する手順です。公開は GitHub Actions のワークフロー
``.github/workflows/publish.yml`` で行い、PyPI の **Trusted Publishing** を使います。
API トークンを GitHub に保存する必要はありません。

.. list-table::
   :header-rows: 1

   * - きっかけ
     - 行われること
   * - タグ ``v*.*.*`` の push (例: ``v0.1.0``)
     - ビルド → TestPyPI に公開 → PyPI に公開
   * - Actions タブからの手動実行
     - ビルド → TestPyPI に公開(PyPI には公開しない)

タグのバージョンと ``monaka/__init__.py`` の ``__version__`` が一致しない場合、ワークフローは失敗します。

初回の設定
===========

最初に一度だけ、以下を設定します。すべてブラウザで行います。

1. PyPI / TestPyPI のアカウント
--------------------------------

https://pypi.org と https://test.pypi.org は別のサイトなので、それぞれでアカウントを作り、
2段階認証を有効にしてください。

2. Trusted Publisher の登録
----------------------------

まだ PyPI に存在しないプロジェクトは、 **pending publisher** として登録します。

#. PyPI にログインし、右上のアカウントメニューから **Your projects** → 左メニューの **Publishing** を開きます
   (https://pypi.org/manage/account/publishing/ )。
#. **Add a new pending publisher** の **GitHub** タブで、以下を入力して **Add** を押します。

   .. list-table::
      :header-rows: 1

      * - 項目
        - 値
      * - PyPI Project Name
        - ``monaka``
      * - Owner
        - ``Monaka-AI``
      * - Repository name
        - ``monaka``
      * - Workflow name
        - ``publish.yml``
      * - Environment name
        - ``pypi``

#. TestPyPI でも同じ操作をします(https://test.pypi.org/manage/account/publishing/ )。
   **Environment name** は ``testpypi`` にしてください。

最初の公開が成功すると、pending publisher は通常の publisher に切り替わります。

3. GitHub の Environment
-------------------------

リポジトリの **Settings → Environments → New environment** で、 ``pypi`` と ``testpypi`` の2つを作ります。

``pypi`` では **Required reviewers** に自分(またはメンテナ)を追加しておくことをおすすめします。
こうすると、PyPI への公開の直前で承認待ちになり、誤ってタグを push した場合でも止められます。

リリースの手順
===============

1. バージョンを上げる
----------------------

``monaka/__init__.py`` の ``__version__`` を新しいバージョンに書き換えて、main にコミット・push します。

.. code-block:: python

    __version__ = "0.1.0"

PyPI では、一度公開したバージョン番号は削除しても再利用できません。
TestPyPI も同様で、同じバージョンは2回公開できません(ワークフローでは既に公開済みの場合はスキップします)。

2. TestPyPI で確認する(推奨)
-------------------------------

#. Actions タブ → 左の一覧の **publish** → **Run workflow** で、main から実行します。
#. 成功したら、新しい環境で TestPyPI からインストールして動作を確認します。
   依存パッケージは TestPyPI にないものが多いため、 ``--extra-index-url`` で PyPI も参照します。

.. code-block:: sh

    python -m venv /tmp/monaka-test
    source /tmp/monaka-test/bin/activate
    pip install --index-url https://test.pypi.org/simple/ --extra-index-url https://pypi.org/simple/ monaka
    monaka --help
    monaka parse bccwj_core_bigbird 今日はいい天気ですね

問題があって修正した場合は、バージョンを上げ直してから再度確認してください
(TestPyPI では同じバージョンを上書きできないため)。

3. タグを push して公開する
----------------------------

.. code-block:: sh

    git tag v0.1.0
    git push origin v0.1.0

ワークフローが TestPyPI → PyPI の順に公開します。 ``pypi`` Environment に承認者を設定している場合は、
Actions タブで実行を開いて **Review deployments** から承認してください。

公開後は https://pypi.org/project/monaka/ で確認でき、 ``pip install monaka`` でインストールできるようになります。
GitHub の **Releases** でタグからリリースノートを作っておくと、変更点を利用者に伝えやすくなります。
