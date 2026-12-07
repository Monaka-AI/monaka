# Monaka
日本語の解析器 (歴史的な日本語にも対応)

[English](README.md)

ドキュメント: https://monaka-ai.github.io/monaka/

## インストール

Monaka には Python 3.11 以降が必要です。

GPU を使う場合は、先に環境 (CUDA のバージョン) に合った [PyTorch](https://pytorch.org/get-started/locally/) をインストールしてください。
そうでなければ、標準の `torch` パッケージが自動でインストールされます。

```sh
pip install monaka
```

GitHub から最新の開発版をインストールするには:
```sh
pip install git+https://github.com/Monaka-AI/monaka.git
```

追加の機能は extras でインストールします:

| extra | 用途 |
|-------|------|
| `dep` | 文節係り受け解析 (`ufal.chu_liu_edmonds`) |
| `onnx` | ONNX Runtime による推論と `monaka_cli export-onnx` |
| `mcp` | MCP サーバー `monaka_mcp` (Python 3.11 以降) |
| `train` | `monaka_train` によるモデルの学習 |
| `doc` | ドキュメントのビルド |

```sh
pip install "monaka[dep,train]"
```

## 解析

`monaka` コマンドで文を解析します (GiNZA の `ginza` コマンドのような使い方です)。オプションを省略すると、現代語の ONNX (int8) モデル
`bccwj_core_bigbird_onnx_int8` と UniDic 辞書 `gendai` を使い、どちらも初回に自動でダウンロードします:
```sh
monaka 今日はいい天気ですね                      # MeCab format with LUW / Bunsetsu boundaries (last 2 columns)
monaka input.txt -f bunsetsu-split               # files (one sentence per line); stdin if no input is given
monaka 子供が図書館で借りた本を読んでいる --dep     # Bunsetsu dependency tree like CaboCha (dep_bccwj_bert_attn_onnx_int8)
echo 今日はいい天気ですね | monaka --dep -f conllu   # UD (CoNLL-U)
monaka 今は昔竹取の翁といふものありけり -m heian_all_bigbird -d wabun   # another model and dictionary
```
```text
$ monaka 今日はいい天気ですね
今日	キョー	キョウ	今日	名詞-普通名詞-副詞可能	*	*	*	B	B
は	ワ	ハ	は	助詞-係助詞	*	*	*	B	I
いい	イー	ヨイ	良い	形容詞-非自立可能	形容詞	連体形-一般	*	B	B
天気	テンキ	テンキ	天気	名詞-普通名詞-一般	*	*	*	B	B
です	デス	デス	です	助動詞	助動詞-デス	終止形-一般	*	B	I
ね	ネ	ネ	ね	助詞-終助詞	*	*	*	B	I
EOS
$ monaka 子供が図書館で借りた本を読んでいる --dep
子供が-------D
図書館で-D   |
    借りた-D |
        本を-D
    読んでいる
EOS
```
MeCab 形式の列は、表層形、発音形、語彙素読み、語彙素、品詞、活用型、活用形、語頭変化型、長単位境界、文節境界です (`B` が先頭)。
それ以外の処理 (辞書・モデルのダウンロード、モデルの一覧、JSON-L ファイルの解析、ONNX への書き出し、評価など) は
`monaka_cli` のサブコマンドで行います (例: `monaka_cli download wabun`、`monaka_cli models`)。
`monaka_cli parse {model} ...` は `monaka -m {model} ...` の以前の形式です。

UniDic 辞書をあらかじめダウンロードする場合は、次のようにします:
```sh
monaka_cli download wabun
```

利用できる辞書 (x/y は、y が x の別名であることを表します):
| 名前 | 説明 |
|------|------|
| gendai | 現代書き言葉 |
| spoken/unidic-spoken | 現代話し言葉 |
| novel/65_novel | 近現代口語小説 |
| qkana/60b_qkana | 旧仮名口語 |
| kindai/60a_kindai-bungo | 近代文語 |
| 50a_kinsei-bungo | 近世文語 |
| 50c_kinsei-edo | 近世江戸 |
| 50b_kinsei-kamigata | 近世上方 |
| kinsei | 近世江戸口語 |
| kyogen/40_chusei-kougo | 中世口語 |
| wakan/30_chusei-bungo | 中世文語 |
| wabun/20_chuko | 中古和文 |
| manyo/10_jodai | 上代語 |
| 70_waka | 和歌 |
| 80_kansai_hougen | 関西方言 |

辞書は辞書フォルダ (既定は `~/.cache/monaka`。[辞書とモデルのフォルダ](#辞書とモデルのフォルダ) を参照) に保存されます。
システムにインストール済みの UniDic 辞書を使うこともでき、そのパスを `--dic` に指定します:
```sh
monaka -m {model} 今日はいい天気ですね --dic /usr/local/lib/mecab/dic/unidic
```

### 辞書とモデルのフォルダ

UniDic 辞書と Monaka のモデルを置くフォルダは、環境変数かコマンドのオプションで変えられます。
優先順位は、コマンドのオプション > 環境変数 > `~/.cache/monaka` (既定。`XDG_CACHE_HOME` が設定されていれば `$XDG_CACHE_HOME/monaka`) です。

| 対象 | オプション | 環境変数 | 既定 |
|------|------------|----------|------|
| UniDic 辞書 | `--dic-dir` | `MONAKA_DIC_DIR` | `~/.cache/monaka` |
| Monaka のモデル | `--model-dir` | `MONAKA_MODEL_DIR` | `~/.cache/monaka` |

たとえば、辞書を共有の MeCab 辞書フォルダに置くには:
```sh
export MONAKA_DIC_DIR=/usr/local/lib/mecab/dic
monaka_cli download wabun          # -> /usr/local/lib/mecab/dic/wabun
monaka -m {model} 今は昔竹取の翁といふものありけり --dic wabun
```

`--dic` には、辞書フォルダの中の辞書名か、辞書のフォルダへのパスを指定できます。
以前の版の既定だった `monaka/resource` にインストールした辞書とモデルも、引き続き見つけられます。

次に、`monaka` コマンドを実行します (`-m` を省略すると既定のモデルを使います。`-f jsonl` で JSON を出力します):
```sh
monaka -m {model} 今日はいい天気ですね -f jsonl
```

`{model}` には、モデル名 (例: `bccwj_core_bigbird`) か、モデルのフォルダへのパスを指定します。
まだインストールしていないモデル名を指定すると、GitHub から自動でダウンロードします ([モデルのダウンロード](#モデルのダウンロード) を参照)。

出力:
```json
{
  "tokens": [
    "今日",
    "は",
    "いい",
    "天気",
    "です",
    "ね"
  ],
  "pos": [
    "名詞-普通名詞-副詞可能",
    "助詞-係助詞",
    "形容詞-非自立可能-形容詞",
    "名詞-普通名詞-一般",
    "助動詞-助動詞-デス",
    "助詞-終助詞"
  ],
  "luw": [
    "名詞-普通名詞-一般",
    "助詞-係助詞",
    "形容詞-一般",
    "名詞-普通名詞-一般",
    "助動詞",
    "助詞-終助詞"
  ],
  "chunk": [
    "B",
    "I",
    "B",
    "B",
    "I",
    "I"
  ],
  "sentence": "今日はいい天気ですね"
}
```

出力形式 ("bunsetu-split" や "luw-split") を指定できます:

```sh
monaka -m {model} 今日はいい天気ですね --output-format bunsetu-split

今日は いい 天気ですね
```

MeCab 互換の形式も指定できます:
```sh
monaka -m {model} 今日はいい天気ですね --output-format mecab

今日    キョー  キョウ  今日    名詞-普通名詞-副詞可能  *       *       *       名詞-普通名詞-一般      B
は      ワ      ハ      は      助詞-係助詞     *       *       *       助詞-係助詞     I
いい    イー    ヨイ    良い    形容詞-非自立可能       形容詞  連体形-一般     *       形容詞-一般      B
天気    テンキ  テンキ  天気    名詞-普通名詞-一般      *       *       *       名詞-普通名詞-一般      B
です    デス    デス    です    助動詞  助動詞-デス     終止形-一般     *       助動詞      I
ね      ネ      ネ      ね      助詞-終助詞     *       *       *       助詞-終助詞     I
EOS
```

MeCab の出力フォーマット文字列も使えます:
```sh
monaka -m {model} 今日はいい天気ですね --output-format mecab --node-format "%m,%f[0,1,2],%lP,%b\n" --eos-format "\n"

今日,名詞,普通名詞,副詞可能,名詞-普通名詞-一般,B
は,助詞,係助詞,*,助詞-係助詞,I
いい,形容詞,非自立可能,*,形容詞-一般,B
天気,名詞,普通名詞,一般,名詞-普通名詞-一般,B
です,助動詞,*,*,助動詞,I
ね,助詞,終助詞,*,助詞-終助詞,I
```

| フォーマット | 内容 |
|--------------|------|
| %b     | 文節境界のフラグ |
| %l     | 長単位の品詞 |

### 文節係り受け解析

`--dep-model` を付けると、長単位・文節の解析に続けて文節係り受けを解析します (`dep` extra が必要です: `pip install "monaka[dep]"`)。
係り受け解析モデル (約 2GB) は自動でダウンロードされます (`--dep` では ONNX のモデル `dep_bccwj_bert_attn_onnx_int8` (約 560MB) を使います)。
出力形式は `tree` (`monaka` の既定。`cabocha -f0` のような係り受けの木)、`jsonl` (`monaka_cli parse` の既定)、`cabocha`、`conllu`、`ud`、`excabocha` です。
```sh
monaka -m {model} 今日はいい天気ですね --dep-model dep_bccwj_bert_attn --output-format cabocha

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
```
古典語には `dep_genji_bccwj_attn` を使います (例: `--dic wabun`)。
公開している係り受け解析モデルは係り先だけを推定し、係り受け関係のラベルは推定しません。
関係は、根が `root`、それ以外が `dep` (UD で関係を特定しない係り受け) になります。
`conllu` の出力は [cabocha2ud](https://github.com/udjapanese/cabocha2ud) で変換され、UD の品詞と
係り受け関係のラベル (`nsubj`、`obj`、`case` など) が BCCWJ の規則で付きます (`--cabocha2ud-conf` で別の規則を選べます)。
`--ud-unit suw` (既定) で短単位の UD を、`--ud-unit luw` で長単位の UD を出力します。
cabocha2ud は PyPI にないため、初めて使うときに Monaka が GitHub のリポジトリから pip でインストールし (git が必要です)、
変換規則を `~/.cache/monaka/cabocha2ud` に取得します。`monaka_cli download cabocha2ud` で前もって行うこともできます:
```sh
monaka_cli download cabocha2ud   # optional
monaka -m {model} 今日はいい天気ですね --dep-model dep_bccwj_bert_attn --output-format conllu --ud-unit luw
```
`ud` は cabocha2ud を使わない、短単位の簡易な CoNLL-U 変換です (各文節の主辞は品詞から選びます)。
`monaka_cli predict-dep` は、文節に区切り済みの JSON-L を入力として解析します (`docs/source/03_predict.rst` を参照)。

## Python API (パイプライン DSL)

`monaka.dsl` は、短単位 (SUW)、長単位 (LUW)、文節、文節係り受けの解析を、spaCy のようなパイプラインで行う API です。

```python
import monaka.dsl as monaka

nlp = monaka.load("bccwj_core_bigbird", dic="gendai")   # MeCab + UniDic -> "luw" component
doc = nlp("今日はいい天気ですね")

for token in doc:                       # SUW
    print(token.text, token.pos, token.lemma, token.reading)
for luw in doc.luws:                    # LUW
    print(luw.text, luw.pos)
print([b.text for b in doc.bunsetsu])   # Bunsetsu: ['今日は', 'いい', '天気ですね']
print(doc.to_table())                   # all annotations as a table
```

パイプラインにコンポーネントを追加します (`dependency` と `luw_lemma` にはそれぞれ学習済みモデルが必要で、`dependency` には `dep` extra も必要です。
公開している係り受け解析モデルは、現代語用の `dep_bccwj_bert_attn` と古典語用の `dep_genji_bccwj_attn` です):
```python
nlp = monaka.Pipeline(dic="wabun", device="0")         # UniDic for Heian Japanese, GPU 0
nlp.add_pipe("luw", model="heian_all_bigbird")          # LUW and Bunsetsu
nlp.add_pipe("dependency", model="dep_genji_bccwj_attn")  # Bunsetsu dependency

doc = nlp("今は昔竹取の翁といふものありけり")
for b in doc.bunsetsu:
    print(b.text, "->", b.head.text if b.head else "ROOT", b.dep)
```

`ud` コンポーネントを (`dependency` の後に) 加えると、[cabocha2ud](https://github.com/udjapanese/cabocha2ud) で UD 形式に変換し、spaCy のように短単位・長単位の係り受け (`head`、`dep`、`children`、`upos` など) を参照できます。根の `head` は `None` です:
```python
nlp = monaka.load("bccwj_core_bigbird", dep_model="dep_bccwj_bert_attn", ud=True)  # or nlp.add_pipe("ud")
doc = nlp("東京都立大学に行った。")
for t in doc:          # SUW
    print(t.text, t.upos, t.dep, t.head.text if t.head else "ROOT")   # 大学 NOUN obl 行っ
for l in doc.luws:     # LUW
    print(l.text, l.upos, l.dep, l.head.text if l.head else "ROOT")   # 東京都立大学 PROPN obl 行っ
```

多数の文をバッチで処理し、任意の `--output-format` で書き出せます:
```python
for doc in nlp.pipe(sentences, batch_size=64):
    print(doc.format("mecab", node_format="%m\t%l\t%b\n"))
    # doc.format("conllu"), doc.to_json(), Doc.from_json(...) are also available
```

独自のコンポーネントは、`Doc` を受け取って `Doc` を返す関数 (または `monaka.Component` のサブクラス) です:
```python
@monaka.component("noun_luws")
def noun_luws(doc):
    doc.user_data["nouns"] = [l.text for l in doc.luws if l.pos.startswith("名詞")]
    return doc

nlp.add_pipe("noun_luws", after="luw")
```

| コンポーネント | 説明 | 主な引数 |
|----------------|------|----------|
| `luw` | 長単位の境界・品詞と文節境界 (モデルのアンサンブルに対応) | `model`, `device`, `batch_size`, `model_dir` |
| `dependency` | 文節係り受け (`luw` の後に置く) | `model`, `device`, `batch_size`, `left2right` |
| `luw_lemma` | 長単位の語彙素 (`luw` の後に置く) | `model`, `device`, `min_suws` |
| `ud` | cabocha2ud による UD 変換。短単位・長単位の係り受けを `token.dep`、`token.head`、`luw.dep`、`luw.head` などで参照 (`dependency` の後に置く) | `unit`, `cabocha2ud_conf` |

モデル名は `monaka` コマンドと同じ方法で解決 (およびダウンロード) され、
`dic_dir` / `model_dir` (または `MONAKA_DIC_DIR` / `MONAKA_MODEL_DIR`) も反映されます。
詳しくは `docs/source/04_dsl.rst` を参照してください。

## サーバー
解析サーバーを起動できます (`--model-dir` と `--dic-dir`、または `MONAKA_MODEL_DIR` と `MONAKA_DIC_DIR` も使えます):
```sh
monaka_server

 * Serving Flask app 'monaka.server'
 * Debug mode: off
WARNING: This is a development server. Do not use it in a production deployment. Use a production WSGI server instead.
 * Running on http://127.0.0.1:5000
Press CTRL+C to quit
```

解析サービスの URL: POST <server>/model/<model>/dic/<dic>/parse

例:
```
http://127.0.0.1:5000/model/all_in_one/dic/wabun/parse

{
  "sentence": ["今は昔竹取の翁といふものありけり"],
  "node_format": "%m\t%f[9]\t%f[6]\t%f[7]\t%F-[0,1,2,3]\t%f[4]\t%f[5]\t%f[13]\t%f[26]\t%f[27]\t%f[28]\n",
  "output_format": "mecab",
  "unk_format": "%m\t%m\t%m\t%m\tUNK\t%f[4]\t%f[5]\t\n",
  "eos_format": "EOS\n",
  "bos_format": ""
}

```

詳しくは scripts/monaka_client.sh を参照してください。


## MCP サーバー
Monaka は [MCP](https://modelcontextprotocol.io/) サーバーとしても動かせるので、Claude などの MCP クライアントからツールとして呼び出せます。
Python 3.11 以降と `mcp` extra が必要です:
```sh
pip install "monaka[mcp,dep]"
```

| ツール | 機能 | 出力 |
|--------|------|------|
| `segment_bunsetsu` | 文節区切り | 1 行 1 文で空白区切り / JSON |
| `segment_luw` | 品詞付きの長単位区切り | `長単位/品詞` を空白区切り / JSON |
| `parse` | 文節係り受け解析 | CaboCha 形式 / JSON / UD 形式 (CoNLL-U。cabocha2ud で変換。`unit` は `suw` か `luw`) |
| `list_dictionaries` | 時代別の UniDic 辞書の一覧 | JSON |

解析ツールはどれも `text`、`dic` (UniDic 辞書名、既定は `gendai`)、`output_format` を受け取ります。
長いテキストは、改行と `。．！？!?` で文に分割します (「」などの括弧の中では分割しません)。
既定では ONNX int8 のモデル (`bccwj_core_bigbird_onnx_int8` と `dep_bccwj_bert_attn_onnx_int8`) を使います
(CPU で約 5 倍速くなります。`monaka_cli download` でダウンロードします)。ほかのモデルは `--model` / `--dep-model` で指定します。

Claude Code からローカルで使う (stdio):
```sh
claude mcp add monaka -- monaka_mcp --dep-model dep_bccwj_bert_attn
```

Claude Desktop から使う (`claude_desktop_config.json`):
```json
{
  "mcpServers": {
    "monaka": {"command": "monaka_mcp", "args": ["--dep-model", "dep_bccwj_bert_attn"]}
  }
}
```

HTTP (Streamable HTTP、エンドポイント `/mcp`、ポートは `--port` または `PORT`) で提供する:
```sh
MONAKA_MCP_API_KEYS=<key> monaka_mcp --transport streamable-http --host 0.0.0.0 --dep-model dep_bccwj_bert_attn --preload
claude mcp add --transport http monaka https://<host>/mcp --header "Authorization: Bearer <key>"
```

主な設定 (環境変数): `MONAKA_MCP_MODEL`、`MONAKA_MCP_DEP_MODEL` (`none` で `parse` を無効にする)、
`MONAKA_MCP_DEVICE`、`MONAKA_MCP_DICTIONARIES` (使える辞書)、`MONAKA_MCP_MAX_CHARS` (5000)、
`MONAKA_MCP_MAX_SENTENCES` (100)、`MONAKA_MCP_MAX_SENTENCE_CHARS` (300)、`MONAKA_MCP_TIMEOUT` (60 秒)、
`MONAKA_MCP_API_KEYS` (HTTP のリクエストで `Authorization: Bearer <key>` か `X-API-Key: <key>` を送ります)。
Claude のコネクタから利用者ごとにサインインさせるには、`MONAKA_MCP_OAUTH_ISSUER` (Auth0 のテナントなどの OpenID Connect の issuer) と
`MONAKA_MCP_RESOURCE_URL` (`https://<host>/mcp`) を設定します。issuer の JWT アクセストークンを受け付け、
`/.well-known/oauth-protected-resource` で OAuth の保護リソースのメタデータを返すようになります。
`MONAKA_MCP_USAGE_BACKEND=firestore` を設定すると、利用者ごとの利用量 (月の文数、プラン、パックの残高、管理者・開発者・テストユーザー用の無制限アカウント) を記録し、`monaka_mcp_admin` で管理できます。
HTTP のリクエストには、呼び出し元ごとの回数制限 (`MONAKA_MCP_RATE_LIMIT`、1 分あたり 120) と、IP ごとの認証失敗の回数制限 (`MONAKA_MCP_AUTH_FAIL_LIMIT`、1 分あたり 10) がかかります。
詳しくは `docs/source/06_mcp.rst` を参照してください。

## モデルのダウンロード

学習済みモデルは https://github.com/Monaka-AI/datastore で公開しています。
利用できるモデルとインストール済みのモデルの一覧:
```sh
monaka_cli models
```

モデルを前もってダウンロードする (モデルは `<モデルフォルダ>/<モデル名>` に保存されます。モデルフォルダの既定は `~/.cache/monaka` で、`--model-dir` か `MONAKA_MODEL_DIR` で変えられます):
```sh
monaka_cli download bccwj_core_bigbird
```
ダウンロードし直すには `--force` を付けます。
この手順は省略できます。`monaka` と `monaka_cli predict` は、モデルがインストールされていなければ自動でダウンロードします。

利用できるモデル:
| 名前 | 説明 | ライセンス |
|------|------|------------|
| bccwj_core_bigbird | nlp-waseda/bigbird-base-japanese を BCCWJ1 のコアデータで学習したモデル。交差検証の 3 モデル `bccwj_core_bigbird_cv0`、`_cv1`、`_cv2` のアンサンブル (それぞれ単独でも使えます)。BCCWJ2 の公式モデル。 | Apache License 2.0 |
| modern_kamrakura_PB_modern_bigbird | nlp-waseda/bigbird-base-japanese を日本語歴史コーパス (CHJ) の明六雑誌 (明治期) で学習したモデル。試験公開。 | Apache License 2.0 |
| dep_bccwj_bert_attn | 文節係り受け解析モデル。cl-tohoku/bert-base-japanese-whole-word-masking を UD_Japanese-BCCWJ で学習したモデル。乱数のシードを変えて学習した 3 モデル (`sd_0`、`sd_1`、`sd_2`) のアンサンブル。 | CC BY-SA 3.0 |
| dep_genji_bccwj_attn | 古典語用の文節係り受け解析モデル。cl-tohoku/bert-base-japanese-whole-word-masking を源氏物語の UD データと UD_Japanese-BCCWJ で学習したモデル。交差検証の 3 モデル `cv_0`、`cv_1`、`cv_2` のアンサンブル。 | CC BY-SA 3.0 |

最新の一覧は datastore リポジトリを参照してください。

### アンサンブル

`parse` と `predict` は、複数のモデルの出力を平均します (アンサンブル)。
フォルダに複数のサブモデル (例: `cv_0`、`cv_1`、... や `sd_0`、`sd_1`、...) を含むモデルは、自動でアンサンブルされます。
名前かパスをコンマで区切って並べ、モデルを明示的に組み合わせることもできます:
```sh
monaka -m bccwj_core_bigbird_cv0,bccwj_core_bigbird_cv1 今日はいい天気ですね
monaka_cli predict bccwj_core_bigbird input.jsonl --device 0
```
`predict` の入力は、各行に `"sentence"` フィールドを持つ JSON-L ファイルです。

### ONNX (int8) による CPU での高速な推論
モデルを ONNX に書き出して int8 に量子化すると、CPU での推論が速くなります (`onnx` extra が必要: `pip install "monaka[onnx]"`)。
アンサンブルのメンバーはまとめて 1 つの `model.onnx` に書き出され、出力先のフォルダはモデル名として使えます:
```sh
monaka_cli export-onnx bccwj_core_bigbird ~/.cache/monaka/bccwj_core_bigbird_onnx_int8 --int8
monaka_cli export-onnx dep_bccwj_bert_attn ~/.cache/monaka/dep_bccwj_bert_attn_onnx_int8 --int8 --dep
monaka -m bccwj_core_bigbird_onnx_int8 今日はいい天気ですね --dep-model dep_bccwj_bert_attn_onnx_int8
```
現代語 50 文 (Apple M2、2 スレッド) で、長単位・文節解析と係り受け解析は int8 の ONNX で 1 文あたり約 0.22 秒でした
(PyTorch では約 1.06 秒)。長単位・文節の結果は同じで、係り先は 318 中 317 が一致しました。
`MONAKA_ONNX_THREADS` で ONNX Runtime のスレッド数を指定できます。
BigBird のモデルは full attention で書き出すため、704 サブワードを超える入力では PyTorch と結果が異なることがあります。

## 評価

[UD_Japanese-GSD](https://github.com/UniversalDependencies/UD_Japanese-GSD) (短単位) と
[UD_Japanese-GSDLUW](https://github.com/UniversalDependencies/UD_Japanese-GSDLUW) (長単位) のテストセット (543 文) で、BCCWJ で学習したモデル
(長単位・文節は `bccwj_core_bigbird_cv0`、係り受けは `dep_bccwj_bert_attn` のアンサンブル、MeCab + UniDic `gendai`) による係り受け解析を評価しました。
出力は cabocha2ud (BCCWJ の規則) で UD に変換し、CoNLL 2018 shared task の評価スクリプトで評価しています (F1)。
「正解の短単位」は正解の短単位分割を与えた設定、「正解の短単位・長単位・文節」はさらに正解の長単位と文節の境界も与え、係り受けだけを推定する設定です。

| 指標 | 生テキスト (短単位) | 生テキスト (長単位) | 正解の短単位 (短単位) | 正解の短単位 (長単位) | 正解の短単位・長単位・文節 (短単位) | 正解の短単位・長単位・文節 (長単位) |
|---|---|---|---|---|---|---|
| Words | 98.72 | 98.66 | 100.00 | 98.82 | 100.00 | 100.00 |
| UPOS | 96.87 | 96.51 | 97.89 | 96.60 | 98.07 | 99.99 |
| Lemmas | 98.13 | 93.14 | 99.17 | 93.29 | 99.17 | 94.34 |
| UAS | 92.55 | 92.53 | 94.62 | 92.79 | 95.99 | 96.42 |
| LAS | 91.50 | 91.36 | 93.48 | 91.58 | 94.94 | 96.23 |
| CLAS | 87.74 | 86.14 | 90.38 | 86.45 | 91.96 | 91.63 |
| MLAS | 86.59 | 84.41 | 88.89 | 84.67 | 90.64 | 91.39 |
| BLEX | 87.22 | 76.56 | 89.46 | 76.80 | 91.04 | 81.36 |

評価スクリプトは `evaluation/ud_gsd/` にあります (詳しくは `docs/source/07_evaluation.rst` を参照):
```sh
python evaluation/ud_gsd/prepare.py        # fetch the treebanks and the evaluation script
python evaluation/ud_gsd/evaluate_gsd.py   # parse, convert and score
```

同じ評価を、[UD_Japanese-BCCWJ](https://github.com/UniversalDependencies/UD_Japanese-BCCWJ) と
[UD_Japanese-BCCWJLUW](https://github.com/UniversalDependencies/UD_Japanese-BCCWJLUW) 2.10 のテストセット (7,881 文。学習データと同じ分野) で行った結果です:

| 指標 | 生テキスト (短単位) | 生テキスト (長単位) | 正解の短単位 (短単位) | 正解の短単位 (長単位) | 正解の短単位・長単位・文節 (短単位) | 正解の短単位・長単位・文節 (長単位) |
|---|---|---|---|---|---|---|
| Words | 99.41 | 99.22 | 100.00 | 99.47 | 100.00 | 100.00 |
| UPOS | 98.76 | 98.64 | 99.08 | 98.73 | 99.16 | 100.00 |
| Lemmas | 97.49 | 92.69 | 97.13 | 92.99 | 97.13 | 93.34 |
| UAS | 95.38 | 94.31 | 95.71 | 94.31 | 96.98 | 96.29 |
| LAS | 93.84 | 92.36 | 94.04 | 92.36 | 95.40 | 94.66 |
| CLAS | 90.32 | 86.27 | 90.45 | 86.19 | 92.25 | 89.27 |
| MLAS | 89.44 | 85.28 | 89.37 | 85.15 | 91.23 | 88.83 |
| BLEX | 87.55 | 75.55 | 86.33 | 75.55 | 87.91 | 78.05 |

長単位・文節解析モデルは BCCWJ のコアデータで学習しており、このテストセットの文を含んでいる可能性があります。
表層形を含む BCCWJ のツリーバンクは BCCWJ の利用申請が必要なため、評価スクリプトには手元のデータを指定します:
```sh
python evaluation/ud_bccwj/evaluate_bccwj.py --data-dir /path/to/UD_Japanese-BCCWJ_and_BCCWJLUW
```

## Monaka のモデルの学習

### 長単位・文節解析器

#### データセットの作成

データセットは JSON-L 形式で、各行に次のフィールドを持ちます:
```json
    {
        "sentence": "str", 
        "tokens": ["a list of SUW"],
        "pos": ["POS-tag labels for each SUW"],
        "labels": ["Target labels for each SUW"]
    }
```

UD-Japanese のデータを変換するスクリプトを用意しています。
UD-Japanese-GSD の学習データを変換するコマンドの例です:

```sh
monaka_train ud2jsonl ja_gsd-ud-train.conllu ja_gsd-ud-train.jsonl
```

データセットのファイルを作ったら、ラベルと品詞の辞書を作ります:

```sh
monaka_train create-vocab [output_dir] ja_gsd-ud-train.jsonl ja_gsd-ud-dev.jsonl ja_gsd-ud-test.jsonl
```

#### 学習の設定 JSON ファイルの作成
設定の例が config/luw_chunk_base.config.json にあります。

```json
{
    "train_files": [""],
    "dev_files": [""],
    "test_files": null,
    "dataeset_options" :{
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
```
上の各フィールドは monaka.Trainer の引数に対応します。
解析モデル (SeqTagging を monaka.model.LUWParserModel のサブクラスとして定義した任意のクラスに) や、言語モデルのクラス (AutoLM を monaka.module.LMEmbedding のサブクラスとして定義した任意のクラスに) を変えられます。

#### 実行
使うデバイスと、分散学習を行う場合は local_rank を指定できます。
```sh
monaka_train train --device "0" [config_file] [output_dir]
```

チェックポイントのデータ、ログファイル、設定ファイルはすべて [output_dir] の下に保存されます。
TensorBoard で学習を監視する場合は、TensorBoard のログが [output_dir]/tb の下に出力されます。

```sh
tensorboard --logdir [output_dir]/tb
```

## 参考文献と引用
[Long Unit Word Tokenization and Bunsetsu Segmentation of Historical Japanese](https://aclanthology.org/2024.ml4al-1.6) (Ozaki et al., ML4AL-WS 2024)

```bibtex
@inproceedings{ozaki-etal-2024-long,
    title = "Long Unit Word Tokenization and Bunsetsu Segmentation of Historical {J}apanese",
    author = "Ozaki, Hiroaki  and
      Komiya, Kanako  and
      Asahara, Masayuki  and
      Ogiso, Toshinobu",
    editor = "Pavlopoulos, John  and
      Sommerschield, Thea  and
      Assael, Yannis  and
      Gordin, Shai  and
      Cho, Kyunghyun  and
      Passarotti, Marco  and
      Sprugnoli, Rachele  and
      Liu, Yudong  and
      Li, Bin  and
      Anderson, Adam",
    booktitle = "Proceedings of the 1st Workshop on Machine Learning for Ancient Languages (ML4AL 2024)",
    month = aug,
    year = "2024",
    address = "Hybrid in Bangkok, Thailand and online",
    publisher = "Association for Computational Linguistics",
    url = "https://aclanthology.org/2024.ml4al-1.6",
    doi = "10.18653/v1/2024.ml4al-1.6",
    pages = "48--55",
    abstract = "In Japanese, the natural minimal phrase of a sentence is the {``}bunsetsu{''} and it serves as a natural boundary of a sentence for native speakers rather than words, and thus grammatical analysis in Japanese linguistics commonly operates on the basis of bunsetsu units.In contrast, because Japanese does not have delimiters between words, there are two major categories of word definition, namely, Short Unit Words (SUWs) and Long Unit Words (LUWs).Though a SUW dictionary is available, LUW is not.Hence, this study focuses on providing deep learning-based (or LLM-based) bunsetsu and Long Unit Words analyzer for the Heian period (AD 794-1185) and evaluating its performances.We model the parser as transformer-based joint sequential labels model, which combine bunsetsu BI tag, LUW BI tag, and LUW Part-of-Speech (POS) tag for each SUW token.We train our models on corpora of each period including contemporary and historical Japanese.The results range from 0.976 to 0.996 in f1 value for both bunsetsu and LUW reconstruction indicating that our models achieve comparable performance with models for a contemporary Japanese corpus.Through the statistical analysis and diachronic case study, the estimation of bunsetsu could be influenced by the grammaticalization of morphemes.",
}

```

[Structure Modeling Approach for UD Parsing of Historical Modern Japanese](https://aclanthology.org/2025.xllm-1.12/) (Ozaki et al., XLLM 2025)

```bibtex
@inproceedings{ozaki-etal-2025-structure,
    title = "Structure Modeling Approach for {UD} Parsing of Historical {M}odern {J}apanese",
    author = "Ozaki, Hiroaki  and
      Omura, Mai  and
      Komiya, Kanako  and
      Asahara, Masayuki  and
      Ogiso, Toshinobu",
    editor = "Fei, Hao  and
      Tu, Kewei  and
      Zhang, Yuhui  and
      Hu, Xiang  and
      Han, Wenjuan  and
      Jia, Zixia  and
      Zheng, Zilong  and
      Cao, Yixin  and
      Zhang, Meishan  and
      Lu, Wei  and
      Siddharth, N.  and
      {\O}vrelid, Lilja  and
      Xue, Nianwen  and
      Zhang, Yue",
    booktitle = "Proceedings of the 1st Joint Workshop on Large Language Models and Structure Modeling ({XLLM} 2025)",
    month = aug,
    year = "2025",
    address = "Vienna, Austria",
    publisher = "Association for Computational Linguistics",
    url = "https://aclanthology.org/2025.xllm-1.12/",
    doi = "10.18653/v1/2025.xllm-1.12",
    pages = "106--114",
    ISBN = "979-8-89176-286-2"
}
```

[Lemmatization of long unit words of historical Japanese](https://doi.org/10.1093/llc/fqag037) (Ozaki et al., Digital Scholarship in the Humanities, 2026)

```bibtex
@article{ozaki-etal-2026-lemmatization,
    title = "Lemmatization of long unit words of historical {J}apanese",
    author = "Ozaki, Hiroaki  and
      Komiya, Kanako  and
      Asahara, Masayuki  and
      Ogiso, Toshinobu",
    journal = "Digital Scholarship in the Humanities",
    volume = "41",
    number = "2",
    pages = "909--920",
    month = apr,
    year = "2026",
    publisher = "Oxford University Press",
    issn = "2055-7671",
    url = "https://doi.org/10.1093/llc/fqag037",
    doi = "10.1093/llc/fqag037"
}
```

[Monaka による BCCWJ2 における長単位情報の付与支援](https://www.anlp.jp/proceedings/annual_meeting/2026/pdf_dir/Q2-9.pdf) (尾崎ほか, 言語処理学会第32回年次大会, 2026)

```bibtex
@inproceedings{ozaki-etal-2026-bccwj2,
    title = "{Monaka} による {BCCWJ2} における長単位情報の付与支援",
    author = "尾崎, 太亮  and
      浅田, 宗磨  and
      古宮, 嘉那子  and
      近藤, 明日子  and
      小木曽, 智信",
    booktitle = "言語処理学会第32回年次大会 発表論文集",
    month = mar,
    year = "2026",
    pages = "907--912",
    note = "Q2-9",
    publisher = "言語処理学会",
    url = "https://www.anlp.jp/proceedings/annual_meeting/2026/pdf_dir/Q2-9.pdf"
}
```
