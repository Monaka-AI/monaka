# -*- coding: utf-8 -*-
"""Monaka の MCP サーバー (FastMCP)

Claude などの MCP クライアントから、Monaka の文節区切り・長単位解析・文節係り受け解析を
ツールとして呼び出せるようにする。設計は ``mcp-service-plan.md`` に従う。

提供するツール:

* ``segment_bunsetsu``: 文節区切り (空白区切り / JSON)
* ``segment_luw``: 長単位語区切り＋品詞 (空白区切り / JSON)
* ``parse``: 文節係り受け解析 (CaboCha 形式 / JSON)
* ``list_dictionaries``: 時代別辞書 (UniDic) の一覧 (JSON)

起動例::

    # Claude Desktop / Claude Code からローカルで使う (stdio)
    monaka_mcp

    # Cloud Run などで公開する (Streamable HTTP、エンドポイントは /mcp)
    monaka_mcp --transport streamable-http --host 0.0.0.0 --port 8080

設定 (コマンドライン引数、または環境変数):

* ``MONAKA_MCP_MODEL``: 長単位・文節解析モデル (既定: onnxruntime があれば
  bccwj_core_bigbird_onnx_int8、なければ bccwj_core_bigbird)
* ``MONAKA_MCP_DEP_MODEL``: 係り受け解析モデル (既定: onnxruntime があれば dep_bccwj_bert_attn_onnx_int8、
  なければ未指定。未指定の場合 parse は使えない。カンマ区切りで複数指定するとアンサンブル。
  "none" で無効化)
* ``MONAKA_MCP_DEVICE``: "cpu" または GPU 番号 (既定: cpu)
* ``MONAKA_MCP_DICTIONARIES``: 利用を許可する辞書名 (カンマ区切り。既定: すべて)
* ``MONAKA_MCP_MAX_CHARS``: 1回の呼び出しの最大文字数 (既定: 5000)
* ``MONAKA_MCP_MAX_SENTENCES``: 1回の呼び出しの最大文数 (既定: 100)
* ``MONAKA_MCP_MAX_SENTENCE_CHARS``: 1文の最大文字数 (既定: 300)
* ``MONAKA_MCP_TIMEOUT``: 1回の呼び出しのタイムアウト秒 (既定: 60)
* ``MONAKA_MCP_BATCH_SIZE``: 推論時のバッチサイズ (既定: 8)
* ``MONAKA_MCP_API_KEYS``: HTTP 公開時に受け付ける API キー (カンマ区切り。指定時は
  ``Authorization: Bearer <key>`` または ``X-API-Key: <key>`` を必須にする)
* ``MONAKA_MODEL_DIR`` / ``MONAKA_DIC_DIR``: モデル・辞書置き場 (monaka 共通)

OAuth・利用量計測 (Firestore)・課金 (Stripe) は今後追加する。 :py:func:`record_usage` が
利用量計測の差し込み口になっている。

Note:
    torch などの重いライブラリは、最初の解析時に読み込む (起動を速くするため)。
"""

import os
import re
import json
import threading

from typing import Any, Callable, Dict, List, Literal, Optional, Sequence

import anyio

try:  # mcp 2.x (FastMCP は MCPServer に改名された)
    from mcp.server.mcpserver import MCPServer as _MCPServer
    from mcp.server.mcpserver.exceptions import ToolError
    _MCP_V2 = True
except ImportError:  # mcp 1.x
    from mcp.server.fastmcp import FastMCP as _MCPServer
    from mcp.server.fastmcp.exceptions import ToolError
    _MCP_V2 = False

from monaka import __version__


# ---------------------------------------------------------------------------
# 設定
# ---------------------------------------------------------------------------

def _env_int(name: str, default: int) -> int:
    v = os.environ.get(name)
    return int(v) if v else default


#: onnxruntime がある場合の既定モデル (CPU で速い ONNX int8 版)
ONNX_MODEL = "bccwj_core_bigbird_onnx_int8"
ONNX_DEP_MODEL = "dep_bccwj_bert_attn_onnx_int8"


def _has_onnxruntime() -> bool:
    import importlib.util
    return importlib.util.find_spec("onnxruntime") is not None


class Settings:
    """サーバーの設定 (環境変数から読み込み、コマンドライン引数で上書きする)"""

    def __init__(self) -> None:
        onnx = _has_onnxruntime()
        self.model: str = os.environ.get("MONAKA_MCP_MODEL") or (ONNX_MODEL if onnx else "bccwj_core_bigbird")
        dep = os.environ.get("MONAKA_MCP_DEP_MODEL") or (ONNX_DEP_MODEL if onnx else None)
        self.dep_model: Optional[str] = None if dep is None or dep.lower() == "none" else dep
        self.device: str = os.environ.get("MONAKA_MCP_DEVICE", "cpu")
        self.model_dir: Optional[str] = None
        self.dic_dir: Optional[str] = None
        dics = os.environ.get("MONAKA_MCP_DICTIONARIES", "")
        self.dictionaries: Optional[List[str]] = [d.strip() for d in dics.split(",") if d.strip()] or None
        self.max_chars: int = _env_int("MONAKA_MCP_MAX_CHARS", 5000)
        self.max_sentences: int = _env_int("MONAKA_MCP_MAX_SENTENCES", 100)
        self.max_sentence_chars: int = _env_int("MONAKA_MCP_MAX_SENTENCE_CHARS", 300)
        self.timeout: float = float(os.environ.get("MONAKA_MCP_TIMEOUT", "60"))
        self.batch_size: int = _env_int("MONAKA_MCP_BATCH_SIZE", 8)
        keys = os.environ.get("MONAKA_MCP_API_KEYS", "")
        self.api_keys: List[str] = [k.strip() for k in keys.split(",") if k.strip()]


settings = Settings()


# ---------------------------------------------------------------------------
# 辞書
# ---------------------------------------------------------------------------

#: 辞書名と説明 (時代・資料)。名前は ``monaka download <name>`` と同じ。
DICTIONARY_DESCRIPTIONS: Dict[str, str] = {
    "gendai": "現代書き言葉 (UniDic-cwj)",
    "spoken": "現代話し言葉 (UniDic-csj)",
    "unidic-spoken": "現代話し言葉 (UniDic-csj)",
    "novel": "近現代口語小説",
    "qkana": "旧仮名口語",
    "kindai": "近代文語",
    "kinsei": "近世口語 (江戸)",
    "kyogen": "中世口語 (狂言)",
    "wakan": "中世文語 (和漢混淆文)",
    "wabun": "中古和文",
    "manyo": "上代語 (万葉集)",
    "65_novel": "近現代口語小説 (202203)",
    "60b_qkana": "旧仮名口語 (202203)",
    "60a_kindai-bungo": "近代文語 (202203)",
    "50a_kinsei-bungo": "近世文語 (202203)",
    "50c_kinsei-edo": "近世口語 江戸 (202203)",
    "50b_kinsei-kamigata": "近世口語 上方 (202203)",
    "40_chusei-kougo": "中世口語 (202203)",
    "30_chusei-bungo": "中世文語 (202203)",
    "20_chuko": "中古和文 (202203)",
    "10_jodai": "上代語 (202203)",
    "70_waka": "和歌",
    "80_kansai_hougen": "関西方言",
}

_DIC_NAME_RE = re.compile(r"^[A-Za-z0-9_\-]+$")


def _known_dictionaries() -> Dict[str, Optional[str]]:
    """辞書名 -> ダウンロード URL"""
    try:
        from monaka.cli import UNIDIC_URLS
        return dict(UNIDIC_URLS)
    except Exception:  # torch などが無い環境でも一覧だけは返せるようにする
        return {k: None for k in DICTIONARY_DESCRIPTIONS}


def _is_installed(name: str) -> bool:
    from monaka.predictor import get_dic_dir, _is_mecab_dic, RESC_DIR
    return any(os.path.isdir(p) and _is_mecab_dic(p)
               for p in (os.path.join(get_dic_dir(settings.dic_dir), name), os.path.join(RESC_DIR, name)))


def available_dictionaries() -> List[Dict[str, Any]]:
    """利用可能な辞書の一覧 (許可されたもののみ)"""
    out = list()
    for name, url in _known_dictionaries().items():
        if settings.dictionaries is not None and name not in settings.dictionaries:
            continue
        out.append({"name": name, "description": DICTIONARY_DESCRIPTIONS.get(name, ""),
                    "installed": _is_installed(name), "url": url})
    return out


def _check_dictionary(dic: str) -> None:
    # パスの指定 (任意のフォルダの読み込み) は許可しない
    if not _DIC_NAME_RE.match(dic):
        raise ValueError(f"invalid dictionary name: {dic!r}")
    if settings.dictionaries is not None and dic not in settings.dictionaries:
        raise ValueError(f"dictionary '{dic}' is not available. available: {', '.join(settings.dictionaries)}")
    if dic not in _known_dictionaries():
        raise ValueError(f"unknown dictionary '{dic}'. call list_dictionaries to see available dictionaries")
    if not _is_installed(dic):
        raise ValueError(f"dictionary '{dic}' is not installed on this server")


# ---------------------------------------------------------------------------
# 解析エンジン (遅延読み込み・共有)
# ---------------------------------------------------------------------------

class Engine:
    """解析モデルを1度だけ読み込み、辞書ごとのパイプラインで共有する

    推論はスレッドセーフではないため、ロックで1件ずつ処理する。
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._luw = None
        self._dep = None
        self._pipelines: Dict[str, Any] = dict()

    def _components(self):
        from monaka import dsl
        if self._luw is None:
            self._luw = dsl.LUWChunker(model=settings.model, device=settings.device,
                                       batch_size=settings.batch_size, model_dir=settings.model_dir)
        return dsl

    def _dependency(self, dsl):
        if self._dep is None:
            if settings.dep_model is None:
                raise RuntimeError("dependency parsing is not enabled on this server (MONAKA_MCP_DEP_MODEL is not set)")
            self._dep = dsl.DependencyParser(model=settings.dep_model, device=settings.device,
                                             batch_size=settings.batch_size, model_dir=settings.model_dir)
        return self._dep

    def preload(self, dic: Optional[str] = None) -> None:
        """モデルを読み込み、辞書 dic で1文解析してパイプラインを準備しておく

        係り受けモデルは設定されている場合のみ読み込む。dic を省略すると、許可された辞書の先頭
        (制限がなければ gendai) を使う。インストールされていなければ解析は省略する。
        """
        with self._lock:
            dsl = self._components()
            if settings.dep_model is not None:
                self._dependency(dsl)
        dic = dic or (settings.dictionaries[0] if settings.dictionaries else "gendai")
        if _is_installed(dic):
            # トークナイザの読み込みなど、最初の解析だけにかかる処理を済ませておく
            self.analyze(["今日はいい天気ですね。"], dic)
            if settings.dep_model is not None:
                self.analyze(["今日はいい天気ですね。"], dic, dependency=True)

    def pipeline(self, dic: str, dependency: bool = False):
        dsl = self._components()
        if dependency:
            self._dependency(dsl)
        key = f"{dic}:{'dep' if dependency else 'luw'}"
        if key not in self._pipelines:
            nlp = dsl.Pipeline(tokenizer=dsl.SUWTokenizerComponent(dic=dic, dic_dir=settings.dic_dir),
                               dic=dic, dic_dir=settings.dic_dir, device=settings.device,
                               model_dir=settings.model_dir, batch_size=settings.batch_size)
            nlp.add_pipe(self._luw, name="luw")
            if dependency:
                nlp.add_pipe(self._dep, name="dependency")
            self._pipelines[key] = nlp
        return self._pipelines[key]

    def analyze(self, sentences: List[str], dic: str, dependency: bool = False) -> List[Any]:
        with self._lock:
            nlp = self.pipeline(dic, dependency)
            docs = list(nlp.pipe(sentences))
        _release_memory()
        return docs


def _release_memory() -> None:
    """GPU のメモリを解放する

    gc.collect() は torch などを読み込んだプロセスでは 1 回 0.4 秒ほどかかり、1 文の解析より遅いため、
    GPU を使う場合だけ行う (CPU では通常の GC に任せる)。
    """
    if settings.device == "cpu":
        return
    import gc
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


engine = Engine()


# ---------------------------------------------------------------------------
# 入力の分割と制限
# ---------------------------------------------------------------------------

_SENT_END = set("。．！？!?")
_OPEN_BRACKETS = set("「『（(【〔“")
_CLOSE_BRACKETS = set("」』）)】〕”")


def split_sentences(text: str) -> List[str]:
    """テキストを文に分割する

    改行と文末記号「。．！？!?」で区切る。括弧 (「」など) の中の文末記号では区切らない。
    """
    out = list()
    for line in text.splitlines():
        buf, depth = "", 0
        for i, c in enumerate(line):
            buf += c
            if c in _OPEN_BRACKETS:
                depth += 1
            elif c in _CLOSE_BRACKETS:
                depth = max(depth - 1, 0)
            elif c in _SENT_END and depth == 0:
                nxt = line[i + 1] if i + 1 < len(line) else ""
                if nxt not in _SENT_END:  # 「！？」のような連続は1つの文末とする
                    if buf.strip():
                        out.append(buf.strip())
                    buf = ""
        if buf.strip():
            out.append(buf.strip())
    return out


def _prepare(text: str) -> List[str]:
    if not isinstance(text, str) or not text.strip():
        raise ValueError("text is empty")
    if len(text) > settings.max_chars:
        raise ValueError(f"text is too long ({len(text)} chars). the limit is {settings.max_chars} chars per call")
    sentences = split_sentences(text)
    if len(sentences) > settings.max_sentences:
        raise ValueError(f"too many sentences ({len(sentences)}). the limit is {settings.max_sentences} sentences per call")
    for s in sentences:
        if len(s) > settings.max_sentence_chars:
            raise ValueError(f"sentence is too long ({len(s)} chars, limit {settings.max_sentence_chars}): {s[:30]}...")
    return sentences


def record_usage(tool: str, n_sentences: int) -> None:
    """利用量 (文数) の記録 (Firestore 連携の差し込み口。現状は何もしない)"""
    return None


async def _run(tool: str, text: str, dic: str, dependency: bool = False) -> List[Any]:
    """入力を検証して解析する。クライアントに見せるエラーは ToolError にする"""
    try:
        _check_dictionary(dic)
        sentences = _prepare(text)
        if dependency and settings.dep_model is None:
            raise RuntimeError("dependency parsing is not enabled on this server")
        with anyio.fail_after(settings.timeout):
            docs = await anyio.to_thread.run_sync(engine.analyze, sentences, dic, dependency)
    except TimeoutError:
        raise ToolError(f"analysis timed out ({settings.timeout:g} sec). try shorter text")
    except (ValueError, RuntimeError, FileNotFoundError) as e:
        raise ToolError(str(e))
    record_usage(tool, len(sentences))
    return docs


# ---------------------------------------------------------------------------
# 出力ライタ
# ---------------------------------------------------------------------------

def _dumps(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False)


def _luw_info(luw) -> Dict[str, str]:
    return {"text": luw.text, "pos": luw.pos, "lemma": luw.lemma}


def to_cabocha(doc) -> str:
    """係り受け解析済みの Doc を CaboCha 形式にする

    文節行 ``* <文節番号> <係り先>D <主辞>/<機能語>``、形態素行 ``表層形\\t素性 (カンマ区切り)``、
    最後に ``EOS`` を出力する。根の係り先は -1。主辞は "shead" の短単位 (なければ文節内の最後の
    内容語)、機能語は文節末の短単位の、文節内での位置。
    """
    out = list()
    for b in doc.bunsetsu:
        head = b.head.i if b.head is not None else -1
        ht = b.head_token
        hpos = ht.i - b.start if ht is not None else 0
        out.append(f"* {b.i} {head}D {hpos}/{len(b) - 1}")
        for t in b:
            feat = [f.replace(",", "，") for f in t.feature] or [t.pos]
            out.append(f"{t.text}\t{','.join(feat)}")
    out.append("EOS")
    return "\n".join(out)


# ---------------------------------------------------------------------------
# MCP サーバー
# ---------------------------------------------------------------------------

mcp = _MCPServer(
    "monaka",
    instructions=(
        "Monaka は現代語から古典語まで対応した日本語解析器です。"
        "文節区切り (segment_bunsetsu)、長単位語区切りと品詞 (segment_luw)、"
        "文節係り受け解析 (parse、CaboCha 形式) ができます。"
        "古典語などを解析する場合は list_dictionaries で時代別辞書を確認し、dic に辞書名を指定してください。"
        "長いテキストは改行と「。！？」で文に分割して解析します。"
    ),
    # initialize 応答の serverInfo.version に monaka のバージョンを入れる
    **({"version": __version__} if _MCP_V2 else {}),
)
if not _MCP_V2:
    # mcp 1.x の FastMCP は version 引数がなく、指定しないと mcp SDK のバージョンを返す
    mcp._mcp_server.version = __version__

DicParam = str
FormatParam = Literal["text", "json"]


@mcp.tool()
async def segment_bunsetsu(text: str, dic: DicParam = "gendai", output_format: FormatParam = "text") -> str:
    """日本語テキストを文節に区切る

    Args:
        text: 解析するテキスト (複数文可。改行と「。！？」で文に分割する)
        dic: UniDic 辞書名 (時代別。list_dictionaries で一覧を取得できる)。既定は現代語の "gendai"
        output_format: "text" は1文1行の空白区切り、"json" は文ごとの文節のリスト
    """
    docs = await _run("segment_bunsetsu", text, dic)
    if output_format == "json":
        return _dumps([{"sentence": d.text, "bunsetsu": [b.text for b in d.bunsetsu]} for d in docs])
    return "\n".join(" ".join(b.text for b in d.bunsetsu) for d in docs)


@mcp.tool()
async def segment_luw(text: str, dic: DicParam = "gendai", output_format: FormatParam = "text") -> str:
    """日本語テキストを長単位語に区切り、品詞を付ける

    Args:
        text: 解析するテキスト (複数文可。改行と「。！？」で文に分割する)
        dic: UniDic 辞書名 (時代別。list_dictionaries で一覧を取得できる)。既定は現代語の "gendai"
        output_format: "text" は1文1行で「長単位/品詞」の空白区切り、
            "json" は文ごとの長単位 (text, pos, lemma) と、それを構成する短単位のリスト
    """
    docs = await _run("segment_luw", text, dic)
    if output_format == "json":
        return _dumps([{
            "sentence": d.text,
            "luw": [dict(_luw_info(l), suw=[{"text": t.text, "pos": t.pos, "lemma": t.lemma} for t in l])
                    for l in d.luws],
        } for d in docs])
    return "\n".join(" ".join(f"{l.text}/{l.pos}" for l in d.luws) for d in docs)


@mcp.tool()
async def parse(text: str, dic: DicParam = "gendai", output_format: Literal["cabocha", "json"] = "cabocha") -> str:
    """日本語テキストの文節係り受け解析を行う

    Args:
        text: 解析するテキスト (複数文可。改行と「。！？」で文に分割する)
        dic: UniDic 辞書名 (時代別。list_dictionaries で一覧を取得できる)。既定は現代語の "gendai"
        output_format: "cabocha" は CaboCha 形式 (文節行「* 文節番号 係り先D 主辞/機能語」、
            形態素行「表層形<TAB>UniDic 素性」、文末に EOS。根の係り先は -1)。
            "json" は文ごとの文節 (id, text, head, dep, luw) のリスト
    """
    docs = await _run("parse", text, dic, dependency=True)
    if output_format == "json":
        return _dumps([{
            "sentence": d.text,
            "bunsetsu": [{"id": b.i, "text": b.text, "head": b.head.i if b.head is not None else -1,
                          "dep": b.dep, "luw": [_luw_info(l) for l in b.luws]} for b in d.bunsetsu],
        } for d in docs])
    return "\n".join(to_cabocha(d) for d in docs)


@mcp.tool()
def list_dictionaries() -> str:
    """利用できる時代別辞書 (UniDic) の一覧を返す

    各要素は name (dic に指定する名前)、description (時代・資料)、installed (このサーバーで使えるか)。
    """
    return _dumps([{k: v for k, v in d.items() if k != "url"} for d in available_dictionaries()])


# ---------------------------------------------------------------------------
# HTTP (Streamable HTTP) 用の API キー認証
# ---------------------------------------------------------------------------

class APIKeyMiddleware:
    """API キーを検証する ASGI ミドルウェア (MONAKA_MCP_API_KEYS が設定されている場合のみ)"""

    def __init__(self, app: Callable, keys: Sequence[str]) -> None:
        self.app = app
        self.keys = set(keys)

    def _candidates(self, scope) -> List[str]:
        """リクエストに含まれるキーの候補

        Cloud Run の IAM 認証を併用すると Authorization には ID トークンが入るため、
        X-API-Key も合わせて確認する。
        """
        headers = {k.decode("latin-1").lower(): v.decode("latin-1") for k, v in scope.get("headers", [])}
        out = list()
        auth = headers.get("authorization", "")
        if auth.lower().startswith("bearer "):
            out.append(auth[7:].strip())
        if headers.get("x-api-key"):
            out.append(headers["x-api-key"].strip())
        return out

    async def __call__(self, scope, receive, send):
        if scope["type"] == "http" and not any(k in self.keys for k in self._candidates(scope)):
            body = b'{"error": "unauthorized"}'
            await send({"type": "http.response.start", "status": 401,
                        "headers": [(b"content-type", b"application/json"),
                                    (b"www-authenticate", b"Bearer")]})
            await send({"type": "http.response.body", "body": body})
            return
        await self.app(scope, receive, send)


def http_app(host: str = "127.0.0.1"):
    """Streamable HTTP 用の ASGI アプリ (エンドポイントは /mcp)

    Cloud Run で複数インスタンスに振り分けられても動くよう、セッションを持たない
    stateless モードで動かす。
    """
    if _MCP_V2:
        app = mcp.streamable_http_app(stateless_http=True, host=host)
    else:
        mcp.settings.stateless_http = True
        mcp.settings.host = host
        app = mcp.streamable_http_app()
    if settings.api_keys:
        app = APIKeyMiddleware(app, settings.api_keys)
    return app


# ---------------------------------------------------------------------------
# コマンドライン
# ---------------------------------------------------------------------------

def main(argv: Optional[List[str]] = None) -> None:
    import argparse
    p = argparse.ArgumentParser(prog="monaka_mcp", description="Monaka MCP server")
    p.add_argument("--transport", choices=["stdio", "streamable-http"], default="stdio")
    p.add_argument("--host", default="127.0.0.1", help="streamable-http の待ち受けアドレス")
    p.add_argument("--port", type=int, default=int(os.environ.get("PORT", "8000")),
                   help="streamable-http の待ち受けポート (既定: 環境変数 PORT、なければ 8000)")
    p.add_argument("--model", default=settings.model, help="長単位・文節解析モデル")
    p.add_argument("--dep-model", default=settings.dep_model, help="係り受け解析モデル (parse ツールに必要)")
    p.add_argument("--device", default=settings.device)
    p.add_argument("--model-dir", default=None, help="モデル置き場 (既定: MONAKA_MODEL_DIR か ~/.cache/monaka)")
    p.add_argument("--dic-dir", default=None, help="辞書置き場 (既定: MONAKA_DIC_DIR か ~/.cache/monaka)")
    p.add_argument("--preload", action="store_true", help="起動時にモデルを読み込む (コールドスタート対策)")
    p.add_argument("--version", action="version", version=f"monaka {__version__}")
    args = p.parse_args(argv)

    settings.model = args.model
    settings.dep_model = None if args.dep_model is None or args.dep_model.lower() == "none" else args.dep_model
    settings.device = args.device
    settings.model_dir = args.model_dir
    settings.dic_dir = args.dic_dir

    if args.preload:
        engine.preload()

    if args.transport == "stdio":
        mcp.run("stdio")
    else:
        import uvicorn
        uvicorn.run(http_app(args.host), host=args.host, port=args.port)


if __name__ == "__main__":
    main()
