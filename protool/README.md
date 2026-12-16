# protool: 短単位ファイルの長単位解析 UI

短単位 (SUW) 情報の入った CSV / TSV / Excel (xlsx) ファイルをブラウザからアップロードし、
`monaka_cli predict-bccwj` と同じ処理で文節境界と長単位 (LUW) の情報を付与する Web UI です (Streamlit)。

- 推論は monaka の `EnsemblePredictor.predict_raw` と `bccwj` / `bcpexport` の Encoder をそのまま使います。
- 文への分割 (`to_sentence` / `monaka_loader`)、列の並び (`SUW_LIST` / `BCPEXPORT_LIST`)、
  モデル名の解決 (`resolve_model_dirs`) も `monaka.cli` のものを使います。
- TSV (見出し行なし) を入力したときの出力は、`monaka_cli predict-bccwj` の出力とバイト単位で同じです。

## セットアップ

Python 3.11 以上 (transformers4 系のブランチでは 3.10 以上)。リポジトリのルートで:

```bash
pip install -e .
pip install -r protool/requirements.txt
```

### モデル置き場の設定

モデル置き場は画面からは変えられません。デプロイ先の環境に合わせて `protool/config.toml` を書き換えます。

```toml
model_dir = "/opt/monaka/models"
```

- `model_dir` が空のときは、環境変数 `MONAKA_MODEL_DIR`、それもなければ `~/.cache/monaka` を使います。
- 別の場所の設定ファイルを使うときは、環境変数 `PROTOOL_CONFIG` にそのパスを指定します
  (例: `PROTOOL_CONFIG=/etc/protool/config.toml streamlit run protool/app.py`)。指定したファイルがなければエラーになります。
- 変更はブラウザでページを更新すると反映されます (再起動は不要)。

モデル置き場の直下にある次のフォルダを、長単位解析モデルとして画面の「モデル」に表示します。

- 学習済みモデルのフォルダ (`config.json`, `labels.json`, `*.pt` を含むもの)。例: `bccwj_core_bigbird_cv0`
- 直下に複数の学習済みモデルを持つフォルダ (交差検定 `cv_0`, `cv_1`, … やシード違いなど)。
  例: `heian_all_bigbird/cv_0`〜`cv_2`。選ぶと直下のモデルすべてのアンサンブルで解析します
  (`predict-bccwj` にそのフォルダを指定したときと同じ)

係り受け解析のモデル (`model_name` が `ChunkDep`) や ONNX のモデルは表示しません。

### 長単位表を作る後処理 (luw_postanalysis) の置き場所

解析結果から長単位表 (語彙素などを組み上げたもの) を作るには、luw_postanalysis とその辞書DB が要ります。
既定では、luw_postanalysis の README にある本番環境の置き場所を使います。

| 項目 | 既定 |
|---|---|
| luw_postanalysis (`luw` パッケージと `resources/`) | `/data/work/luw_postanalysis` |
| 辞書DB | 環境変数 `LUW_LEX_DB`、なければ `/data/work/luw_postanalysis/lex/lexicon.sqlite` |

ほかの場所にあるときは、`protool/config.toml` の `[postanalysis]` に書きます。

```toml
[postanalysis]
home = "/path/to/luw_postanalysis"
lex_db = "/path/to/luw_postanalysis/lex/lexicon.sqlite"
```

どちらかが見つからないときは、画面にその旨が出て、長単位表は作れません (長単位解析はできます)。
luw_postanalysis は Python 3 の標準ライブラリだけで動くので、protool と同じ Python で実行します。

### モデルのダウンロード

長単位解析モデルが入っていなければ、設定したモデル置き場にダウンロードします:

```bash
monaka_cli download bccwj_core_bigbird --model-dir /opt/monaka/models   # model_dir が空なら --model-dir は不要
```

(`bccwj_core_bigbird` は 3 つの CV モデル `bccwj_core_bigbird_cv0`〜`cv2` のアンサンブルです。
一覧は `monaka_cli models`。UI の「未インストールのモデルをダウンロードする」をオンにして実行しても取得できます。)

## 起動

```bash
streamlit run protool/app.py
```

ブラウザで http://localhost:8501 を開きます。ポートを変えるときは `--server.port 8599` などを付けます。

## 使い方

1. 左の「解析の設定」でモデルとオプションを選ぶ (`predict-bccwj` のオプションに対応)
   - モデル: インストール済みのモデル (モデル群を含む)。一覧にないものは「(モデル名・フォルダを入力)」で
     名前かフォルダのパスをカンマ区切りで指定
   - 出力形式 (`--output-format`): `bccwj` / `bcpexport`
   - デバイス (`--device`): `cpu` / `mps` (Apple Silicon) / GPU 番号
   - バッチサイズ (`--batch`)、`--use-predicted-pos`
2. 入力ファイルをアップロードする
   - 先頭行が列名かどうかと、入力形式 (`--input-format`: `suw` / `bcpexport`) は自動で判定し、画面で変更できます
3. 入力プレビューを確認して「解析を実行」
4. 結果プレビューを確認し、「結果をダウンロード」。ファイル形式は既定で入力と同じ (CSV / TSV / xlsx) で、
   ほかの形式も選べます。ファイル名は `<入力ファイル名>_luw.<拡張子>` です。
5. 長単位表は、左の「長単位表の設定」でコーパス名 (`--corpus-name`) などを指定しておくと、「解析を実行」のあとに続けて作ります
   (「解析のあとに長単位表も作る」をオフにしたときや、あとから設定を変えたときは「長単位表を作る」で作ります)。
   出力形式が `bccwj` のときだけ使えます。長単位表と確認用の一覧をプレビューし、ダウンロードできます
   (`<入力ファイル名>_luw_tbl.<拡張子>` と `<入力ファイル名>_luw_tbl.report.<拡張子>`)。

## 長単位表 (luw_postanalysis)

luw_postanalysis の README にある次のコマンドと同じことを、上の解析結果に対して行います。

```bash
python3 -m luw.postanalysis -i monaka.out -o luw.tsv --corpus-name KC女性雑誌
```

- 解析結果 (`predict-bccwj --output-format bccwj` の出力と同じもの) を一時ファイル `monaka.out` に書き、
  luw_postanalysis のフォルダで `python -m luw.postanalysis` を別プロセスとして実行します。
  辞書DB は `--lex-db` で渡します。
- 「長単位表の設定」の「複合辞・連語リストを使う」をオフにすると `--no-complex`、「リストにない助詞・助動詞の長単位を短単位に戻す」を
  オフにすると `--no-func-split` を付けます。そのほかのオプション (複合辞・連語リストなど) は luw_postanalysis の既定
  (`resources/` の下のファイル、環境変数 `LUW_COMPLEX` など) のままです。
- 長単位表は `luw_tbl` と同じ列で、1 行が 1 長単位です。確認用の一覧は `luw.tsv.report.tsv` と同じものです。
- TSV・列名つき・UTF-8 でダウンロードした長単位表と確認用の一覧は、上のコマンドの出力とバイト単位で同じです。
  CSV / TSV の文字コードは、解析結果と同じく入力ファイルに合わせます。
- 入力に `file` `start` `end` 列 (数字) がないと作れません (luw_postanalysis が長単位の位置に使うため)。

## 入力ファイルの形式

- 1 行が 1 短単位。`boundary(S)` 列が `B` の行から新しい文が始まります。空行は読み飛ばします。
- 必要な列: `boundary(S)`, `orthToken(S)`, `reading(S)`, `originalText(S)`, `pos(S)`, `sysCType(S)`, `cForm(S)`
- 先頭行に列名 (`boundary(S)` など) があれば、その名前で列を探します (列の順番は問いません)。
- 列名がなければ `predict-bccwj` と同じ列の並びとみなします。
  - `suw`: 25 列 (`monaka.cli.SUW_LIST`。`file(S)`, `start(S)`, `end(S)`, `boundary(S)`, `orthToken(S)`, … `originalText(S)`)
  - `bcpexport`: 68 列 (`monaka.cli.BCPEXPORT_LIST`。BCCWJ2 開発用のエクスポート形式)
- CSV / TSV の文字コードは UTF-8 (BOM 付き可) か Shift_JIS (cp932)。出力も入力と同じ文字コードで書きます。
  `.txt` は TSV として読みます。xlsx はシートを選べます。

## 出力

出力形式に応じた列 (`bccwj`: 短単位の 25 列 + `order`, `BOB`, `LUW`, `l_orthToken`, `l_reading`, `l_lemma`,
`l_pos`, `l_cType`, `l_cForm`, `depend`, `MID`, `m` / `bcpexport`: 68 列) を、入力と同じ行の並びで出力します。
文節境界 (`BOB` / `bunsetsu1(L)`) と長単位境界 (`LUW` / `luw(L)`) は `B` / `I`、長単位の書字形・読み・品詞・活用は
長単位の先頭の行に入り、続く行は `*` になります。

## サンプル

`protool/samples/` に同じ内容の 3 文 (27 短単位) を 3 つの形式で置いています。

- `sample.tsv`: 列名なしの TSV (`predict-bccwj` にそのまま渡せる形式)
- `sample.csv`: 列名つきの CSV
- `sample.xlsx`: 列名つきの Excel

作り直すときは `python protool/samples/make_samples.py` を実行します。

## ファイル

- `app.py`: Streamlit の画面
- `luw_runner.py`: ファイルの読み書き、解析と長単位表の組み上げの実行 (画面から独立。ほかのスクリプトからも使えます)
- `config.toml`: デプロイ先ごとの設定 (モデル置き場、luw_postanalysis の置き場所)
