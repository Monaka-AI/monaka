# Monaka
A Japanese parser (including support for historical Japanese)

Documentation (Japanese): https://monaka-ai.github.io/monaka/

## Installation

Monaka requires Python 3.11 or later.

If you use a GPU, install [PyTorch](https://pytorch.org/get-started/locally/) for your environment (CUDA version) first.
Otherwise the default `torch` package is installed automatically.

```sh
pip install monaka
```

To install the latest development version from GitHub:
```sh
pip install git+https://github.com/Monaka-AI/monaka.git
```

Optional features are installed with extras:

| extra | for |
|-------|-----|
| `dep` | Bunsetsu dependency parsing (`ufal.chu_liu_edmonds`) |
| `onnx` | ONNX Runtime inference and `monaka_cli export-onnx` |
| `mcp` | MCP server `monaka_mcp` (Python 3.11+) |
| `train` | training models with `monaka_train` |
| `doc` | building the documentation |

```sh
pip install "monaka[dep,train]"
```

## Parse

`monaka` parses sentences (like the `ginza` command of GiNZA). Without options it uses the modern Japanese ONNX (int8) model
`bccwj_core_bigbird_onnx_int8` and the UniDic dictionary `gendai`, both downloaded automatically on first use:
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
The columns of the MeCab format are surface, pronunciation, lemma reading, lemma, POS, conjugation type, conjugation form,
initial sound change type, LUW boundary and Bunsetsu boundary (`B` marks the beginning).
Other tasks (downloading dictionaries and models, listing models, parsing JSON-L files, exporting to ONNX, evaluation, ...)
are subcommands of `monaka_cli` (e.g. `monaka_cli download wabun`, `monaka_cli models`).
`monaka_cli parse {model} ...` is the previous form of `monaka -m {model} ...`.

To download a UniDic dictionary in advance:
```sh
monaka_cli download wabun
```

Available dictionaries: (x/y means y is alternative of x.)
| name | discription |
|------|-------------|
| gendai | 現代書き言葉 |
| spoken/unidic-spoken | 現代話し言葉 |
| novel/65_novel | 近現代口語小説 |
| qkana/60b_qkana | 旧仮名口語 |
| kindai/60a_kindai-bungo" | 近代文語 |
| 50a_kinsei-bungo" | 近世文語 |
| 50c_kinsei-edo" | 近世江戸 |
| 50b_kinsei-kamigata" | 近世上方 |
| kinsei | 近世江戸口語 |
| kyogen/40_chusei-kougo | 中世口語 |
| wakan/30_chusei-bungo | 中世文語 |
| wabun/20_chuko | 中古和文 |
| manyo/10_jodai | 上代語 |
| 70_waka | 和歌 |
| 80_kansai_hougen | 関西方言 |

Dictionaries are stored in the dictionary directory (`~/.cache/monaka` by default; see [Dictionary and model directories](#dictionary-and-model-directories)).
You can also use a UniDic dictionary that is already installed on your system by passing its path to `--dic`:
```sh
monaka -m {model} 今日はいい天気ですね --dic /usr/local/lib/mecab/dic/unidic
```

### Dictionary and model directories

The directories for UniDic dictionaries and Monaka models can be changed with environment variables or command options.
The priority is: command option > environment variable > `~/.cache/monaka` (default; `$XDG_CACHE_HOME/monaka` if `XDG_CACHE_HOME` is set).

| target | option | environment variable | default |
|--------|--------|----------------------|---------|
| UniDic dictionaries | `--dic-dir` | `MONAKA_DIC_DIR` | `~/.cache/monaka` |
| Monaka models | `--model-dir` | `MONAKA_MODEL_DIR` | `~/.cache/monaka` |

For example, to keep dictionaries in a shared MeCab dictionary directory:
```sh
export MONAKA_DIC_DIR=/usr/local/lib/mecab/dic
monaka_cli download wabun          # -> /usr/local/lib/mecab/dic/wabun
monaka -m {model} 今は昔竹取の翁といふものありけり --dic wabun
```

`--dic` accepts either a dictionary name in the dictionary directory or a path to a dictionary directory.
Dictionaries and models that were installed in `monaka/resource` (the default of earlier versions) are still found.

Then, call the `monaka` command (`-m` can be omitted to use the default model; `-f jsonl` outputs JSON):
```sh
monaka -m {model} 今日はいい天気ですね -f jsonl
```

`{model}` is either a model name (e.g. `bccwj_core_bigbird`) or a path to a model directory.
A model name that is not installed yet is downloaded automatically from GitHub (see [Model download](#model-download)).

output:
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

You can specify output format ("bunsetsu-split" and "luw-split" )

```sh
monaka -m {model} 今日はいい天気ですね --output-format bunsetu-split

今日は いい 天気ですね
```

You can also specify MeCab compatible format:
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

You can use MeCab formatting strings:
```sh
monaka -m {model} 今日はいい天気ですね --output-format mecab --node-format "%m,%f[0,1,2],%lP,%b\n" --eos-format "\n"

今日,名詞,普通名詞,副詞可能,名詞-普通名詞-一般,B
は,助詞,係助詞,*,助詞-係助詞,I
いい,形容詞,非自立可能,*,形容詞-一般,B
天気,名詞,普通名詞,一般,名詞-普通名詞-一般,B
です,助動詞,*,*,助動詞,I
ね,助詞,終助詞,*,助詞-終助詞,I
```

| Format | Detail |
|--------|--------|
| %b     | Bunsetsu boundary flag |
| %l     | LUW PoS tag |

### Bunsetsu dependency parsing

Add `--dep-model` to parse Bunsetsu dependencies after LUW and Bunsetsu analysis (requires the `dep` extra: `pip install "monaka[dep]"`).
The dependency model (about 2GB) is downloaded automatically (`--dep` uses the ONNX model `dep_bccwj_bert_attn_onnx_int8`, about 560MB).
Output formats are `tree` (default of `monaka`; a dependency tree like `cabocha -f0`), `jsonl` (default of `monaka_cli parse`), `cabocha`, `conllu`, `ud` and `excabocha`.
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
Use `dep_genji_bccwj_attn` for classical Japanese (e.g. `--dic wabun`).
The published dependency models predict dependency heads only, not relation labels:
the relation is `root` for the root and `dep` (unspecified dependency in UD) for the others.
The `conllu` output is converted with [cabocha2ud](https://github.com/udjapanese/cabocha2ud), which assigns UD PoS tags and
relation labels (`nsubj`, `obj`, `case`, ...) by the BCCWJ rules (`--cabocha2ud-conf` selects others).
`--ud-unit suw` (default) outputs SUW-based UD and `--ud-unit luw` outputs LUW-based UD.
cabocha2ud is not on PyPI; on first use Monaka installs it from its GitHub repository with pip (git is required)
and fetches its conversion rules to `~/.cache/monaka/cabocha2ud`. `monaka_cli download cabocha2ud` does this in advance:
```sh
monaka_cli download cabocha2ud   # optional
monaka -m {model} 今日はいい天気ですね --dep-model dep_bccwj_bert_attn --output-format conllu --ud-unit luw
```
`ud` is a simple SUW-based CoNLL-U conversion without cabocha2ud (the head word of each Bunsetsu is chosen from its PoS).
`monaka_cli predict-dep` parses JSON-L input that is already split into Bunsetsu (see `docs/source/03_predict.rst`).

## Python API (pipeline DSL)

`monaka.dsl` provides a spaCy-like pipeline for SUW (short unit word), LUW (long unit word), Bunsetsu and Bunsetsu dependency analysis.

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

Add components to a pipeline (`dependency` and `luw_lemma` require their own trained models, and `dependency` requires the `dep` extra.
Published dependency models: `dep_bccwj_bert_attn` for modern Japanese, `dep_genji_bccwj_attn` for classical Japanese):
```python
nlp = monaka.Pipeline(dic="wabun", device="0")         # UniDic for Heian Japanese, GPU 0
nlp.add_pipe("luw", model="heian_all_bigbird")          # LUW and Bunsetsu
nlp.add_pipe("dependency", model="dep_genji_bccwj_attn")  # Bunsetsu dependency

doc = nlp("今は昔竹取の翁といふものありけり")
for b in doc.bunsetsu:
    print(b.text, "->", b.head.text if b.head else "ROOT", b.dep)
```

Add the `ud` component (after `dependency`) to convert the result to UD with [cabocha2ud](https://github.com/udjapanese/cabocha2ud) and access spaCy-like SUW and LUW dependencies (`head`, `dep`, `children`, `upos`, ...). The head of the root is `None`:
```python
nlp = monaka.load("bccwj_core_bigbird", dep_model="dep_bccwj_bert_attn", ud=True)  # or nlp.add_pipe("ud")
doc = nlp("東京都立大学に行った。")
for t in doc:          # SUW
    print(t.text, t.upos, t.dep, t.head.text if t.head else "ROOT")   # 大学 NOUN obl 行っ
for l in doc.luws:     # LUW
    print(l.text, l.upos, l.dep, l.head.text if l.head else "ROOT")   # 東京都立大学 PROPN obl 行っ
```

Process many sentences in batches and write them in any `--output-format`:
```python
for doc in nlp.pipe(sentences, batch_size=64):
    print(doc.format("mecab", node_format="%m\t%l\t%b\n"))
    # doc.format("conllu"), doc.to_json(), Doc.from_json(...) are also available
```

Custom components are functions (or `monaka.Component` subclasses) that take and return a `Doc`:
```python
@monaka.component("noun_luws")
def noun_luws(doc):
    doc.user_data["nouns"] = [l.text for l in doc.luws if l.pos.startswith("名詞")]
    return doc

nlp.add_pipe("noun_luws", after="luw")
```

| component | description | main arguments |
|-----------|-------------|----------------|
| `luw` | LUW boundary/PoS and Bunsetsu boundary (ensemble of models supported) | `model`, `device`, `batch_size`, `model_dir` |
| `dependency` | Bunsetsu dependency (place after `luw`) | `model`, `device`, `batch_size`, `left2right` |
| `luw_lemma` | LUW lemma (place after `luw`) | `model`, `device`, `min_suws` |
| `ud` | UD conversion with cabocha2ud; SUW/LUW dependencies via `token.dep`, `token.head`, `luw.dep`, `luw.head` (place after `dependency`) | `unit`, `cabocha2ud_conf` |

Model names are resolved (and downloaded) in the same way as the `monaka` command, and
`dic_dir` / `model_dir` (or `MONAKA_DIC_DIR` / `MONAKA_MODEL_DIR`) are respected.
See `docs/source/04_dsl.rst` for details.

## Server
You can start parsing server (`--model-dir` and `--dic-dir`, or `MONAKA_MODEL_DIR` and `MONAKA_DIC_DIR`, are also available)
```sh
monaka_server

 * Serving Flask app 'monaka.server'
 * Debug mode: off
WARNING: This is a development server. Do not use it in a production deployment. Use a production WSGI server instead.
 * Running on http://127.0.0.1:5000
Press CTRL+C to quit
```

Parse service URL: POST <server>/model/<model>/dic/<dic>/parse

Example:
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

Please see scripts/monaka_client.sh for more detail.


## MCP server
Monaka can also run as an [MCP](https://modelcontextprotocol.io/) server, so that Claude and other MCP clients can call it as tools.
It requires Python 3.11 or later and the `mcp` extra:
```sh
pip install "monaka[mcp,dep]"
```

| tool | what it does | output |
|------|--------------|--------|
| `segment_bunsetsu` | Bunsetsu segmentation | one sentence per line, separated by spaces / JSON |
| `segment_luw` | LUW segmentation with POS | `LUW/POS` separated by spaces / JSON |
| `parse` | Bunsetsu dependency parsing | CaboCha format / JSON / UD (CoNLL-U, via cabocha2ud; `unit` is `suw` or `luw`) |
| `list_dictionaries` | List the period-specific UniDic dictionaries | JSON |

Every analysis tool takes `text`, `dic` (UniDic dictionary name, default `gendai`) and `output_format`.
Long text is split into sentences on line breaks and `。．！？!?` (not inside brackets such as 「」).
By default the server uses the ONNX int8 models (`bccwj_core_bigbird_onnx_int8` and `dep_bccwj_bert_attn_onnx_int8`),
which are about 5x faster on CPU (they are downloaded with `monaka_cli download`). Use `--model` / `--dep-model` to choose other models.

Use it locally from Claude Code (stdio):
```sh
claude mcp add monaka -- monaka_mcp --dep-model dep_bccwj_bert_attn
```

Or from Claude Desktop (`claude_desktop_config.json`):
```json
{
  "mcpServers": {
    "monaka": {"command": "monaka_mcp", "args": ["--dep-model", "dep_bccwj_bert_attn"]}
  }
}
```

Serve it over HTTP (Streamable HTTP, endpoint `/mcp`, port from `--port` or `PORT`):
```sh
MONAKA_MCP_API_KEYS=<key> monaka_mcp --transport streamable-http --host 0.0.0.0 --dep-model dep_bccwj_bert_attn --preload
claude mcp add --transport http monaka https://<host>/mcp --header "Authorization: Bearer <key>"
```

Main settings (environment variables): `MONAKA_MCP_MODEL`, `MONAKA_MCP_DEP_MODEL` (`none` disables `parse`),
`MONAKA_MCP_DEVICE`, `MONAKA_MCP_DICTIONARIES` (allowed dictionaries), `MONAKA_MCP_MAX_CHARS` (5000),
`MONAKA_MCP_MAX_SENTENCES` (100), `MONAKA_MCP_MAX_SENTENCE_CHARS` (300), `MONAKA_MCP_TIMEOUT` (60 sec) and
`MONAKA_MCP_API_KEYS` (HTTP requests send `Authorization: Bearer <key>` or `X-API-Key: <key>`).
For per-user sign-in from Claude connectors, set `MONAKA_MCP_OAUTH_ISSUER` (an OpenID Connect issuer such as an Auth0 tenant)
and `MONAKA_MCP_RESOURCE_URL` (`https://<host>/mcp`): the server then accepts the issuer's JWT access tokens and serves
the OAuth protected resource metadata at `/.well-known/oauth-protected-resource`.
Per-user usage (sentences per month, plans, pack credits and unlimited accounts for admins/developers/testers) can be metered with `MONAKA_MCP_USAGE_BACKEND=firestore` and managed with `monaka_mcp_admin`.
HTTP requests are rate limited per caller (`MONAKA_MCP_RATE_LIMIT`, 120/min) and per IP for failed authentication (`MONAKA_MCP_AUTH_FAIL_LIMIT`, 10/min).
See `docs/source/06_mcp.rst` for details.

## Model download

Trained models are published at https://github.com/Monaka-AI/datastore .
List available and installed models:
```sh
monaka_cli models
```

Download a model in advance (models are stored in `<model directory>/<model name>`; the model directory is `~/.cache/monaka` by default and can be changed with `--model-dir` or `MONAKA_MODEL_DIR`):
```sh
monaka_cli download bccwj_core_bigbird
```
Use `--force` to download a model again.
You can skip this step: `monaka` and `monaka_cli predict` download a model automatically when it is not installed.

Available models:
| name | description | License |
|------|-------------|---------|
| bccwj_core_bigbird | nlp-waseda/bigbird-base-japanese trained on BCCWJ1 core data. Ensemble of the three cross-validation models `bccwj_core_bigbird_cv0`, `_cv1` and `_cv2` (each can also be used alone). BCCWJ2 official model. | Apache License 2.0 |
| modern_kamrakura_PB_modern_bigbird | nlp-waseda/bigbird-base-japanese trained on CHJ Meiroku-zasshi (Meiji period). Sample release. | Apache License 2.0 |
| dep_bccwj_bert_attn | Bunsetsu dependency model. cl-tohoku/bert-base-japanese-whole-word-masking trained on UD_Japanese-BCCWJ. Ensemble of three models trained with different random seeds (`sd_0`, `sd_1`, `sd_2`). | CC BY-SA 3.0 |
| dep_genji_bccwj_attn | Bunsetsu dependency model for classical Japanese. cl-tohoku/bert-base-japanese-whole-word-masking trained on UD data of the Tale of Genji and UD_Japanese-BCCWJ. Ensemble of the three cross-validation models `cv_0`, `cv_1`, `cv_2`. | CC BY-SA 3.0 |

See the datastore repository for the latest list.

### Ensemble

`parse` and `predict` average the outputs of multiple models (ensemble).
A model whose directory contains several sub-models (e.g. `cv_0`, `cv_1`, ... or `sd_0`, `sd_1`, ...) is ensembled automatically.
You can also combine models explicitly with a comma-separated list of names or paths:
```sh
monaka -m bccwj_core_bigbird_cv0,bccwj_core_bigbird_cv1 今日はいい天気ですね
monaka_cli predict bccwj_core_bigbird input.jsonl --device 0
```
The input of `predict` is a JSON-L file in which each line has a `"sentence"` field.

### Faster CPU inference with ONNX (int8)
Models can be exported to ONNX and quantized to int8 for faster CPU inference (requires the `onnx` extra: `pip install "monaka[onnx]"`).
All members of an ensemble are exported together into one `model.onnx`, and the output directory can be used as a model name:
```sh
monaka_cli export-onnx bccwj_core_bigbird ~/.cache/monaka/bccwj_core_bigbird_onnx_int8 --int8
monaka_cli export-onnx dep_bccwj_bert_attn ~/.cache/monaka/dep_bccwj_bert_attn_onnx_int8 --int8 --dep
monaka -m bccwj_core_bigbird_onnx_int8 今日はいい天気ですね --dep-model dep_bccwj_bert_attn_onnx_int8
```
On 50 modern Japanese sentences (Apple M2, 2 threads), int8 ONNX took about 0.22 s per sentence for LUW/bunsetsu + dependency parsing
(PyTorch: about 1.06 s), and gave the same LUW/bunsetsu results and 317 of 318 identical heads.
`MONAKA_ONNX_THREADS` sets the number of threads used by ONNX Runtime.
BigBird models are exported with full attention, so results may differ from PyTorch for inputs longer than 704 subwords.

## Evaluation

Dependency parsing evaluated on the test sets (543 sentences) of [UD_Japanese-GSD](https://github.com/UniversalDependencies/UD_Japanese-GSD) (SUW) and
[UD_Japanese-GSDLUW](https://github.com/UniversalDependencies/UD_Japanese-GSDLUW) (LUW), with models trained on BCCWJ
(`bccwj_core_bigbird_cv0` for LUW and Bunsetsu, the `dep_bccwj_bert_attn` ensemble for dependencies, MeCab + UniDic `gendai`).
The output is converted to UD with cabocha2ud (BCCWJ rules) and scored with the CoNLL 2018 shared task evaluation script (F1).
"Gold SUW" gives the gold SUW segmentation; "gold SUW+LUW+Bunsetsu" also gives the gold LUW and Bunsetsu boundaries, so only dependencies are predicted.

| Metric | Raw text (SUW) | Raw text (LUW) | Gold SUW (SUW) | Gold SUW (LUW) | Gold SUW+LUW+Bunsetsu (SUW) | Gold SUW+LUW+Bunsetsu (LUW) |
|---|---|---|---|---|---|---|
| Words | 98.72 | 98.66 | 100.00 | 98.82 | 100.00 | 100.00 |
| UPOS | 96.87 | 96.51 | 97.89 | 96.60 | 98.07 | 99.99 |
| Lemmas | 98.13 | 93.14 | 99.17 | 93.29 | 99.17 | 94.34 |
| UAS | 92.55 | 92.53 | 94.62 | 92.79 | 95.99 | 96.42 |
| LAS | 91.50 | 91.36 | 93.48 | 91.58 | 94.94 | 96.23 |
| CLAS | 87.74 | 86.14 | 90.38 | 86.45 | 91.96 | 91.63 |
| MLAS | 86.59 | 84.41 | 88.89 | 84.67 | 90.64 | 91.39 |
| BLEX | 87.22 | 76.56 | 89.46 | 76.80 | 91.04 | 81.36 |

The scripts are in `evaluation/ud_gsd/` (see `docs/source/07_evaluation.rst` for details):
```sh
python evaluation/ud_gsd/prepare.py        # fetch the treebanks and the evaluation script
python evaluation/ud_gsd/evaluate_gsd.py   # parse, convert and score
```

The same evaluation on the test sets (7,881 sentences) of [UD_Japanese-BCCWJ](https://github.com/UniversalDependencies/UD_Japanese-BCCWJ) and
[UD_Japanese-BCCWJLUW](https://github.com/UniversalDependencies/UD_Japanese-BCCWJLUW) 2.10 (the same domain as the training data):

| Metric | Raw text (SUW) | Raw text (LUW) | Gold SUW (SUW) | Gold SUW (LUW) | Gold SUW+LUW+Bunsetsu (SUW) | Gold SUW+LUW+Bunsetsu (LUW) |
|---|---|---|---|---|---|---|
| Words | 99.41 | 99.22 | 100.00 | 99.47 | 100.00 | 100.00 |
| UPOS | 98.76 | 98.64 | 99.08 | 98.73 | 99.16 | 100.00 |
| Lemmas | 97.49 | 92.69 | 97.13 | 92.99 | 97.13 | 93.34 |
| UAS | 95.38 | 94.31 | 95.71 | 94.31 | 96.98 | 96.29 |
| LAS | 93.84 | 92.36 | 94.04 | 92.36 | 95.40 | 94.66 |
| CLAS | 90.32 | 86.27 | 90.45 | 86.19 | 92.25 | 89.27 |
| MLAS | 89.44 | 85.28 | 89.37 | 85.15 | 91.23 | 88.83 |
| BLEX | 87.55 | 75.55 | 86.33 | 75.55 | 87.91 | 78.05 |

The LUW and Bunsetsu model was trained on the BCCWJ core data, which may include these test sentences.
The BCCWJ treebanks with surface forms require a BCCWJ license, so the script takes a local copy:
```sh
python evaluation/ud_bccwj/evaluate_bccwj.py --data-dir /path/to/UD_Japanese-BCCWJ_and_BCCWJLUW
```

## Training monaka model

### LUW and Bunsetsu tokenizer/chunker

#### Creating Dataset

A dataset should be JSON-L formatted and its each line shoud contains following fields:
```json
    {
        "sentence": "str", 
        "tokens": ["a list of SUW"],
        "pos": ["POS-tag labels for each SUW"],
        "labels": ["Target labels for each SUW"]
    }
```

We provide data conversion script for UD-Japanese data.
Here is an example command to convert UD-Japanese-GSD train data.

```sh
monaka_train ud2jsonl ja_gsd-ud-train.conllu ja_gsd-ud-train.jsonl
```

After creating the dataset files, then create label and pos-tag dictionaries:

```sh
monaka_train create-vocab [output_dir] ja_gsd-ud-train.jsonl ja_gsd-ud-dev.jsonl ja_gsd-ud-test.jsonl
```

#### Creating training configuration JSON file
An example configuration is in config/luw_chunk_base.config.json.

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
Each field in the above corresponds to the arguments of monaka.Trainer.
You can change parser model (SeqTagging to any class defined as subclass of monaka.model.LUWParserModel) and LM class (AutoLM to any class defined as subclass of monaka.module.LMEmbedding).

#### Execution
You can specify device to use and local_rank if you do distribute training.
```sh
monaka_train train --device "0" [config_file] [output_dir]
```

All checkpoint data, a log file, and configuration files are saved under [output_dir].
If you want to mointor training with tensorboad, tensorboad logs are output under [output_dir]/tb.
 
```sh
tensorboard --logdir [output_dir]/tb
```

## References and Citations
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
