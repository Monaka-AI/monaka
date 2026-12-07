# -*- coding: utf-8 -*-
"""Monaka の MCP サーバー (FastMCP)

Claude などの MCP クライアントから、Monaka の文節区切り・長単位解析・文節係り受け解析を
ツールとして呼び出せるようにする。設計は ``mcp-service-plan.md`` に従う。

提供するツール:

* ``segment_bunsetsu``: 文節区切り (空白区切り / JSON)
* ``segment_luw``: 長単位語区切り＋品詞 (空白区切り / JSON)
* ``parse``: 文節係り受け解析 (CaboCha 形式 / JSON / UD 形式 (CoNLL-U))
* ``list_dictionaries``: 時代別辞書 (UniDic) の一覧 (JSON)
* ``get_usage``: 呼び出した利用者の今月の利用文数と残り文数 (JSON。利用量を計測している場合)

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
* ``MONAKA_MCP_API_KEYS``: HTTP 公開時に受け付ける API キー (カンマ区切り。
  ``Authorization: Bearer <key>`` または ``X-API-Key: <key>`` で送る)
* ``MONAKA_MCP_OAUTH_ISSUER``: OAuth 認可サーバー (Auth0 など) の issuer。例: ``https://<認可サーバー>/``。
  指定すると、その認可サーバーが発行したアクセストークン (JWT) を受け付ける
* ``MONAKA_MCP_RESOURCE_URL``: このサーバーの公開 URL (例: ``https://mcp.example.com/mcp``)。OAuth 利用時は必須
* ``MONAKA_MCP_OAUTH_AUDIENCE``: アクセストークンの audience (既定: ``MONAKA_MCP_RESOURCE_URL``)
* ``MONAKA_MCP_OAUTH_SCOPES``: 必須のスコープ (カンマ区切り。既定: なし)
* ``MONAKA_MCP_RATE_LIMIT``: 呼び出し元 (利用者・API キー、認証なしならクライアントの IP) ごとの
  1分あたりの最大リクエスト数 (既定: 120。0 で無効)
* ``MONAKA_MCP_AUTH_FAIL_LIMIT``: クライアントの IP ごとの1分あたりの認証失敗の上限。超えると
  しばらく 429 を返す (既定: 10。0 で無効)
* ``MONAKA_MCP_PROXY_HOPS``: クライアントの IP を X-Forwarded-For の後ろから何番目で取るか
  (既定: 1。X-Forwarded-For を付けるプロキシを何段経由するかに合わせる)
* ``MONAKA_MCP_USAGE_BACKEND``: 利用量 (文数) の保存先。 ``none`` (既定。計測しない)、 ``memory``、 ``firestore``
  (詳しくは :py:mod:`monaka.mcp_usage`)
* ``MONAKA_MCP_FREE_QUOTA``: 無料プランの月の文数 (既定: 100)
* ``MONAKA_MCP_PURCHASE_URL``: 残り文数が足りないときに案内する URL
* ``MONAKA_MCP_FIRESTORE_PROJECT`` / ``MONAKA_MCP_FIRESTORE_DATABASE`` / ``MONAKA_MCP_FIRESTORE_PREFIX``:
  Firestore のプロジェクト・データベース・コレクション名の接頭辞 (既定: 実行環境の既定 / ``(default)`` / ``mcp_``)
* ``MONAKA_MODEL_DIR`` / ``MONAKA_DIC_DIR``: モデル・辞書置き場 (monaka 共通)
* ``MONAKA_CABOCHA2UD_DIR``: UD 形式への変換に使う cabocha2ud の置き場 (monaka 共通)。
  parse の UD 形式 (``output_format="conllu"``) は、cabocha2ud が用意されている場合だけ使える
  (``monaka_cli download cabocha2ud``)。サーバーは cabocha2ud を自動でインストールしない。
  cabocha2ud は別プロセスとして常駐させ、変換のたびに要求を送る

API キーか OAuth のどちらかを設定すると、HTTP での呼び出しに認証が必要になる (両方の併用も可)。
OAuth を設定すると、MCP の認可仕様に沿って ``/.well-known/oauth-protected-resource`` で
保護リソースメタデータ (RFC 9728) を公開し、未認証のリクエストにはその URL を ``WWW-Authenticate`` で返す。

利用量を計測する場合、OAuth で認証された利用者ごとに、解析の前に残り文数を確認し
(足りなければエラーを返す)、解析に成功したら文数を記録する (:py:func:`record_usage`)。
API キーでの呼び出しは無制限 (内部・サービス用) として記録だけする。認証なしの呼び出しは計測しない。
購入・サブスクの決済は別の課金サービス (``billing/``) が行い、同じ保存先のプラン・パック残高を更新する。

Note:
    torch などの重いライブラリは、最初の解析時に読み込む (起動を速くするため)。
"""

import os
import re
import hmac
import logging
import json
import time
import threading
import contextvars

from dataclasses import dataclass, field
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
from monaka import mcp_usage

logger = logging.getLogger(__name__)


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
        self.oauth_issuer: Optional[str] = os.environ.get("MONAKA_MCP_OAUTH_ISSUER") or None
        self.resource_url: Optional[str] = os.environ.get("MONAKA_MCP_RESOURCE_URL") or None
        self.oauth_audience: Optional[str] = os.environ.get("MONAKA_MCP_OAUTH_AUDIENCE") or None
        scopes = os.environ.get("MONAKA_MCP_OAUTH_SCOPES", "")
        self.oauth_scopes: List[str] = [x.strip() for x in scopes.split(",") if x.strip()]
        self.rate_limit: int = _env_int("MONAKA_MCP_RATE_LIMIT", 120)
        self.auth_fail_limit: int = _env_int("MONAKA_MCP_AUTH_FAIL_LIMIT", 10)
        self.proxy_hops: int = _env_int("MONAKA_MCP_PROXY_HOPS", 1)


settings = Settings()


# ---------------------------------------------------------------------------
# 辞書
# ---------------------------------------------------------------------------

#: 辞書名と説明 (時代・資料)。名前は ``monaka_cli download <name>`` と同じ。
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
                docs = self.analyze(["今日はいい天気ですね。"], dic, dependency=True)
                # cabocha2ud があれば、常駐させて 1 回変換しておく
                try:
                    to_conllu(docs)
                except RuntimeError:
                    pass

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


_usage_store: Optional[mcp_usage.UsageStore] = None
_usage_store_ready = False
_usage_store_lock = threading.Lock()


def usage_store() -> Optional[mcp_usage.UsageStore]:
    """利用量の保存先 (MONAKA_MCP_USAGE_BACKEND から作る。計測しない場合は None)"""
    global _usage_store, _usage_store_ready
    with _usage_store_lock:
        if not _usage_store_ready:
            _usage_store = mcp_usage.create_store()
            _usage_store_ready = True
        return _usage_store


def set_usage_store(store: Optional[mcp_usage.UsageStore]) -> None:
    """利用量の保存先を差し替える (テスト用)"""
    global _usage_store, _usage_store_ready
    with _usage_store_lock:
        _usage_store, _usage_store_ready = store, True


def _metered_user(principal: Optional["Principal"]) -> Optional[str]:
    """利用量を計測する利用者 ID (計測しない場合は None)"""
    if principal is None:
        return None
    return principal.subject


def check_quota(n_sentences: int, principal: Optional["Principal"] = None) -> None:
    """n 文を解析できるか確認する。足りなければ mcp_usage.QuotaExceeded

    保存先にアクセスできない場合は mcp_usage.UsageUnavailable (安全のため解析しない)。
    """
    store, user = usage_store(), _metered_user(principal)
    if store is None or user is None:
        return
    store.check(user, n_sentences)


def record_usage(tool: str, n_sentences: int, principal: Optional["Principal"] = None) -> None:
    """解析に成功した文数を記録する (記録に失敗しても解析結果は返す)

    Args:
        tool: ツール名
        n_sentences: 解析した文数
        principal: 呼び出した利用者 (stdio や認証なしの HTTP では None。計測しない)
    """
    store, user = usage_store(), _metered_user(principal)
    if store is None or user is None:
        return
    try:
        store.commit(user, tool, n_sentences)
    except Exception:
        logger.exception("failed to record usage: user=%s tool=%s sentences=%d", user, tool, n_sentences)


async def _run(tool: str, text: str, dic: str, dependency: bool = False,
               post: Optional[Callable[[List[Any]], Any]] = None) -> Any:
    """入力を検証し、残り文数を確認して解析する。クライアントに見せるエラーは ToolError にする

    post を指定すると、解析結果 (Doc のリスト) を post で変換したものを返す (UD 形式への変換など)。
    post もタイムアウトの対象で、post まで成功した場合だけ利用量を記録する。
    """
    principal = current_principal()
    try:
        _check_dictionary(dic)
        sentences = _prepare(text)
        if dependency and settings.dep_model is None:
            raise RuntimeError("dependency parsing is not enabled on this server")
        await anyio.to_thread.run_sync(check_quota, len(sentences), principal)
        with anyio.fail_after(settings.timeout):
            docs = await anyio.to_thread.run_sync(engine.analyze, sentences, dic, dependency)
            if post is not None:
                docs = await anyio.to_thread.run_sync(post, docs)
    except TimeoutError:
        raise ToolError(f"analysis timed out ({settings.timeout:g} sec). try shorter text")
    except (ValueError, RuntimeError, FileNotFoundError, mcp_usage.QuotaExceeded, mcp_usage.UsageUnavailable) as e:
        raise ToolError(str(e))
    await anyio.to_thread.run_sync(record_usage, tool, len(sentences), principal)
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


UnitParam = Literal["suw", "luw"]


_ud_worker = None
_ud_worker_lock = threading.Lock()


def cabocha2ud_dir() -> str:
    """UD 形式への変換に使う cabocha2ud の置き場を返す (用意されていなければ RuntimeError)

    サーバーの実行中に pip でインストールしないよう、自動インストールはしない。
    """
    from monaka.ud_util import ensure_cabocha2ud
    try:
        return ensure_cabocha2ud(auto_install=False)
    except FileNotFoundError:
        raise RuntimeError("UD (conllu) output is not enabled on this server")


def ud_worker():
    """UD 形式への変換に使う、常駐させた cabocha2ud (:py:class:`~monaka.ud_util.Cabocha2UDWorker`) を返す

    呼び出しごとに cabocha2ud を起動すると 1 回あたり 0.4〜1.5 秒ほどかかるため、1 つ常駐させて共有する。
    """
    global _ud_worker
    base = cabocha2ud_dir()
    with _ud_worker_lock:
        if _ud_worker is None or _ud_worker.cabocha2ud_dir != base:
            from monaka.ud_util import Cabocha2UDWorker
            _ud_worker = Cabocha2UDWorker(base)
        return _ud_worker


def to_conllu(docs: Sequence[Any], unit: str = "suw") -> str:
    """係り受け解析済みの Doc を、cabocha2ud でまとめて UD 形式 (CoNLL-U) にする

    unit は語の単位 ("suw" は短単位、"luw" は長単位)。sent_id は 1 からの通し番号。
    cabocha2ud が変換できなかった文は、トークンを含まないコメント行 (``# text`` と ``# error``) だけにする。
    """
    from monaka import dsl
    worker = ud_worker()
    try:
        outs = dsl.to_conllu(docs, unit=unit, cabocha2ud_dir=worker.cabocha2ud_dir,
                             sent_ids=list(range(1, len(docs) + 1)), worker=worker, timeout=settings.timeout)
    except RuntimeError:
        logger.exception("UD conversion (cabocha2ud) failed")
        raise RuntimeError("UD conversion failed")
    blocks = list()
    for i, (d, o) in enumerate(zip(docs, outs), start=1):
        if o is None:
            o = f"# sent_id = {i}\n# text = {d.text}\n# error = could not convert this sentence to UD"
        blocks.append(o.strip("\n") + "\n")
    return "\n".join(blocks)


# ---------------------------------------------------------------------------
# MCP サーバー
# ---------------------------------------------------------------------------

mcp = _MCPServer(
    "monaka",
    instructions=(
        "Monaka は現代語から古典語まで対応した日本語解析器です。"
        "文節区切り (segment_bunsetsu)、長単位語区切りと品詞 (segment_luw)、"
        "文節係り受け解析 (parse。CaboCha 形式、JSON、UD の CoNLL-U 形式) ができます。"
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
async def parse(text: str, dic: DicParam = "gendai",
                output_format: Literal["cabocha", "json", "conllu"] = "cabocha", unit: UnitParam = "suw") -> str:
    """日本語テキストの文節係り受け解析を行う

    Args:
        text: 解析するテキスト (複数文可。改行と「。！？」で文に分割する)
        dic: UniDic 辞書名 (時代別。list_dictionaries で一覧を取得できる)。既定は現代語の "gendai"
        output_format: "cabocha" は CaboCha 形式 (文節行「* 文節番号 係り先D 主辞/機能語」、
            形態素行「表層形<TAB>UniDic 素性」、文末に EOS。根の係り先は -1)。
            "json" は文ごとの文節 (id, text, head, dep, luw) のリスト。
            "conllu" は Universal Dependencies (UD) の CoNLL-U 形式 (cabocha2ud で BCCWJ の規則により変換。
            UPOS、UD の依存関係ラベル、主辞は語単位。文の区切りは空行)
        unit: "conllu" の語の単位。"suw" (短単位、既定) か "luw" (長単位)
    """
    if output_format == "conllu":
        return await _run("parse", text, dic, dependency=True, post=lambda docs: to_conllu(docs, unit))
    docs = await _run("parse", text, dic, dependency=True)
    if output_format == "json":
        return _dumps([{
            "sentence": d.text,
            "bunsetsu": [{"id": b.i, "text": b.text, "head": b.head.i if b.head is not None else -1,
                          "dep": b.dep, "luw": [_luw_info(l) for l in b.luws]} for b in d.bunsetsu],
        } for d in docs])
    return "\n".join(to_cabocha(d) for d in docs)


@mcp.tool()
async def get_usage() -> str:
    """呼び出した利用者の今月の利用状況を返す (JSON)

    user_id (利用者 ID)、plan (プラン)、unlimited (無制限か)、month (年月)、used (今月の利用文数)、
    monthly_quota / monthly_remaining (今月のプランの文数と残り)、credits (パック残高)、
    remaining (使える残り文数の合計。無制限なら null) を返す。
    """
    store, user = usage_store(), _metered_user(current_principal())
    if store is None or user is None:
        return _dumps({"metered": False, "message": "usage is not metered for this connection"})
    try:
        st = await anyio.to_thread.run_sync(store.status, user)
    except mcp_usage.UsageUnavailable as e:
        raise ToolError(str(e))
    return _dumps(dict(st.to_dict(), metered=True))


@mcp.tool()
def list_dictionaries() -> str:
    """利用できる時代別辞書 (UniDic) の一覧を返す

    各要素は name (dic に指定する名前)、description (時代・資料)、installed (このサーバーで使えるか)。
    """
    return _dumps([{k: v for k, v in d.items() if k != "url"} for d in available_dictionaries()])


# ---------------------------------------------------------------------------
# HTTP (Streamable HTTP) 用の認証 (API キー / OAuth)
# ---------------------------------------------------------------------------

@dataclass
class Principal:
    """認証された呼び出し元

    Attributes:
        kind: "oauth" (OAuth のアクセストークン) または "apikey"
        subject: 利用者の識別子。OAuth はトークンの ``sub`` (Auth0 のユーザー ID など)、
            API キーは "apikey:<キーの SHA-256 の先頭 12 文字>"
        client_id: OAuth クライアント (Claude など) の ID。API キーでは None
        scopes: 許可されたスコープ
        claims: アクセストークンのクレーム (API キーでは空)
    """
    kind: str
    subject: str
    client_id: Optional[str] = None
    scopes: List[str] = field(default_factory=list)
    claims: Dict[str, Any] = field(default_factory=dict)


_PRINCIPAL: contextvars.ContextVar[Optional[Principal]] = contextvars.ContextVar("monaka_mcp_principal", default=None)


def current_principal() -> Optional[Principal]:
    """処理中のリクエストの呼び出し元 (認証なしの場合は None)"""
    return _PRINCIPAL.get()


class OAuthTokenVerifier:
    """OAuth 認可サーバー (Auth0 など) が発行した JWT のアクセストークンを検証する

    署名鍵は issuer の OpenID Connect メタデータ (``.well-known/openid-configuration``) の ``jwks_uri``
    から取得してキャッシュする。issuer・audience・有効期限・署名 (RS256 / ES256) を確認する。
    """

    def __init__(self, issuer: str, audience: str, algorithms: Sequence[str] = ("RS256", "ES256")) -> None:
        self.issuer = issuer if issuer.endswith("/") else issuer + "/"
        self.audience = audience
        self.algorithms = list(algorithms)
        self._jwks_client = None
        self._lock = threading.Lock()

    def _jwks(self):
        with self._lock:
            if self._jwks_client is None:
                import jwt
                import urllib.request
                with urllib.request.urlopen(self.issuer + ".well-known/openid-configuration", timeout=10) as r:
                    jwks_uri = json.load(r)["jwks_uri"]
                self._jwks_client = jwt.PyJWKClient(jwks_uri, cache_keys=True, lifespan=3600)
            return self._jwks_client

    def verify(self, token: str) -> Optional[Principal]:
        """トークンを検証する (同期処理。鍵の取得でネットワークにアクセスすることがある)

        Returns:
            Optional[Principal]: 有効なら呼び出し元、無効なら None
        """
        import jwt
        try:
            key = self._jwks().get_signing_key_from_jwt(token).key
            claims = jwt.decode(token, key, algorithms=self.algorithms, audience=self.audience,
                                issuer=self.issuer, options={"require": ["exp", "iss", "aud", "sub"]})
        except Exception:
            return None
        scopes = str(claims.get("scope", "")).split() + list(claims.get("permissions", []) or [])
        return Principal(kind="oauth", subject=str(claims["sub"]),
                         client_id=claims.get("azp") or claims.get("client_id"),
                         scopes=sorted(set(scopes)), claims=claims)


def resource_metadata_url(resource_url: str) -> str:
    """保護リソースメタデータの URL (RFC 9728: ホストの直後に /.well-known/oauth-protected-resource を挟む)"""
    from urllib.parse import urlsplit
    u = urlsplit(resource_url)
    path = u.path.rstrip("/")
    return f"{u.scheme}://{u.netloc}/.well-known/oauth-protected-resource{path}"


class RateLimiter:
    """キーごとのトークンバケットによる回数制限 (1分あたり limit 回。プロセス内で管理する)

    Cloud Run で複数のインスタンスが動く場合、制限はインスタンスごとにかかる。

    Args:
        limit: 1分あたりの上限 (0 以下で無効)
        max_keys: 覚えておくキーの最大数 (超えたら満杯に戻ったキーを捨てる)
    """

    def __init__(self, limit: int, max_keys: int = 100000) -> None:
        self.limit = limit
        self.rate = limit / 60.0
        self.max_keys = max_keys
        self._buckets: Dict[str, List[float]] = dict()  # キー -> [残り, 最終更新時刻]

    def _bucket(self, key: str, now: float) -> List[float]:
        b = self._buckets.get(key)
        if b is None:
            if len(self._buckets) >= self.max_keys:
                self._prune(now)
            b = self._buckets[key] = [float(self.limit), now]
        else:
            b[0] = min(float(self.limit), b[0] + (now - b[1]) * self.rate)
            b[1] = now
        return b

    def _prune(self, now: float) -> None:
        full = [k for k, (n, t) in self._buckets.items() if n + (now - t) * self.rate >= self.limit]
        for k in full:
            del self._buckets[k]

    def blocked(self, key: str, now: Optional[float] = None) -> float:
        """消費せずに、制限中なら再試行までの秒数 (制限されていなければ 0) を返す"""
        if self.limit <= 0:
            return 0.0
        b = self._bucket(key, now if now is not None else time.monotonic())
        return 0.0 if b[0] >= 1.0 else (1.0 - b[0]) / self.rate

    def hit(self, key: str, now: Optional[float] = None) -> float:
        """1回分を消費する。上限を超えていたら消費せず、再試行までの秒数を返す (通れば 0)"""
        if self.limit <= 0:
            return 0.0
        b = self._bucket(key, now if now is not None else time.monotonic())
        if b[0] >= 1.0:
            b[0] -= 1.0
            return 0.0
        return (1.0 - b[0]) / self.rate


def client_ip(scope, proxy_hops: int = 1) -> str:
    """クライアントの IP アドレス

    X-Forwarded-For はクライアントが偽の値を前に足せるため、信頼できるプロキシ (Google のフロントエンドや
    ロードバランサー) が付けた値を後ろから proxy_hops 番目で取る。ヘッダーがなければ接続元を使う。
    """
    for k, v in scope.get("headers", []):
        if k.lower() == b"x-forwarded-for" and proxy_hops > 0:
            ips = [x.strip() for x in v.decode("latin-1").split(",") if x.strip()]
            if ips:
                return ips[-min(proxy_hops, len(ips))]
    client = scope.get("client")
    return client[0] if client else "unknown"


class AuthMiddleware:
    """API キー・OAuth のアクセストークンを検証し、回数を制限する ASGI ミドルウェア

    API キーは ``Authorization: Bearer <key>`` か ``X-API-Key: <key>`` で受け付ける
    (Cloud Run の IAM 認証を併用すると Authorization には ID トークンが入るため、X-API-Key も確認する)。
    OAuth を使う場合は、``/.well-known/oauth-protected-resource`` (とその下の ``/mcp``) で
    保護リソースメタデータを返し、未認証のリクエストには ``WWW-Authenticate`` でその URL を伝える。

    Args:
        app: 保護する ASGI アプリ
        api_keys: 受け付ける API キー
        verifier: OAuth のトークン検証器 (None なら OAuth を使わない)
        resource_url: このサーバーの公開 URL (OAuth 利用時は必須)
        required_scopes: OAuth のアクセストークンに必須のスコープ
        rate_limit: 呼び出し元ごとの1分あたりの最大リクエスト数 (0 で無効)
        auth_fail_limit: IP ごとの1分あたりの認証失敗の上限 (0 で無効)
        proxy_hops: クライアントの IP を X-Forwarded-For の後ろから何番目で取るか

    API キーも OAuth も指定しない場合は認証をせず、IP ごとの回数制限だけをかける。
    回数制限を超えたリクエストには 429 と ``Retry-After`` を返す。
    """

    def __init__(self, app: Callable, api_keys: Sequence[str] = (), verifier: Optional[OAuthTokenVerifier] = None,
                 resource_url: Optional[str] = None, required_scopes: Sequence[str] = (),
                 rate_limit: int = 0, auth_fail_limit: int = 0, proxy_hops: int = 1) -> None:
        if verifier is not None and not resource_url:
            raise ValueError("resource_url (MONAKA_MCP_RESOURCE_URL) is required when OAuth is enabled")
        self.app = app
        self.api_keys = [k.encode("utf-8") for k in api_keys]
        self.verifier = verifier
        self.resource_url = resource_url
        self.required_scopes = list(required_scopes)
        self.metadata_url = resource_metadata_url(resource_url) if verifier is not None else None
        self._cache: Dict[str, tuple] = dict()  # トークン -> (呼び出し元, 有効期限)
        self.require_auth = bool(self.api_keys) or verifier is not None
        self.rate_limiter = RateLimiter(rate_limit)
        self.auth_fail_limiter = RateLimiter(auth_fail_limit)
        self.proxy_hops = proxy_hops

    # ---- 保護リソースメタデータ ----
    def _metadata(self) -> Dict[str, Any]:
        out = {"resource": self.resource_url, "authorization_servers": [self.verifier.issuer],
               "bearer_methods_supported": ["header"], "resource_name": "Monaka"}
        if self.required_scopes:
            out["scopes_supported"] = self.required_scopes
        return out

    def _is_metadata_path(self, path: str) -> bool:
        from urllib.parse import urlsplit
        return self.verifier is not None and path in ("/.well-known/oauth-protected-resource",
                                                      urlsplit(self.metadata_url).path)

    # ---- 認証 ----
    @staticmethod
    def _headers(scope) -> Dict[str, str]:
        return {k.decode("latin-1").lower(): v.decode("latin-1") for k, v in scope.get("headers", [])}

    def _match_api_key(self, key: str) -> Optional[Principal]:
        import hashlib
        b = key.encode("utf-8")
        if any(hmac.compare_digest(b, k) for k in self.api_keys):
            return Principal(kind="apikey", subject="apikey:" + hashlib.sha256(b).hexdigest()[:12])
        return None

    async def _verify_oauth(self, token: str) -> Optional[Principal]:
        now = time.time()
        hit = self._cache.get(token)
        if hit is not None and hit[1] > now:
            return hit[0]
        principal = await anyio.to_thread.run_sync(self.verifier.verify, token)
        if principal is not None:
            if len(self._cache) > 10000:
                self._cache = {k: v for k, v in self._cache.items() if v[1] > now}
            self._cache[token] = (principal, min(float(principal.claims.get("exp", now)), now + 300))
        return principal

    async def _authenticate(self, scope) -> Optional[Principal]:
        headers = self._headers(scope)
        x_api_key = headers.get("x-api-key", "").strip()
        if x_api_key:
            p = self._match_api_key(x_api_key)
            if p is not None:
                return p
        auth = headers.get("authorization", "")
        if auth.lower().startswith("bearer "):
            token = auth[7:].strip()
            p = self._match_api_key(token)
            if p is not None:
                return p
            if self.verifier is not None and token.count(".") == 2:
                return await self._verify_oauth(token)
        return None

    async def _send_json(self, send, status: int, body: Dict[str, Any], extra_headers=()) -> None:
        data = json.dumps(body).encode("utf-8")
        await send({"type": "http.response.start", "status": status,
                    "headers": [(b"content-type", b"application/json"),
                                (b"content-length", str(len(data)).encode())] + list(extra_headers)})
        await send({"type": "http.response.body", "body": data})

    async def _too_many(self, send, wait: float, message: str) -> None:
        import math
        await self._send_json(send, 429, {"error": "too_many_requests", "error_description": message},
                              [(b"retry-after", str(max(1, math.ceil(wait))).encode())])

    def _challenge(self, error: Optional[str] = None) -> bytes:
        parts = list()
        if self.metadata_url:
            parts.append(f'resource_metadata="{self.metadata_url}"')
        if error:
            parts.append(f'error="{error}"')
        if error == "insufficient_scope" and self.required_scopes:
            parts.append(f'scope="{" ".join(self.required_scopes)}"')
        return ("Bearer " + ", ".join(parts)).strip().encode("latin-1")

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        if self._is_metadata_path(scope.get("path", "")):
            await self._send_json(send, 200, self._metadata(), [(b"cache-control", b"public, max-age=3600")])
            return
        ip = client_ip(scope, self.proxy_hops)
        principal = None
        if self.require_auth:
            # 認証の失敗が続いている IP は、キーの総当たりを防ぐため、認証を試す前に断る
            wait = self.auth_fail_limiter.blocked("ip:" + ip)
            if wait > 0:
                await self._too_many(send, wait, "too many failed authentication attempts")
                return
            principal = await self._authenticate(scope)
            if principal is None:
                self.auth_fail_limiter.hit("ip:" + ip)
                has_token = "authorization" in self._headers(scope) or "x-api-key" in self._headers(scope)
                await self._send_json(send, 401, {"error": "invalid_token" if has_token else "unauthorized"},
                                      [(b"www-authenticate", self._challenge("invalid_token" if has_token else None))])
                return
            if principal.kind == "oauth" and not set(self.required_scopes) <= set(principal.scopes):
                await self._send_json(send, 403, {"error": "insufficient_scope"},
                                      [(b"www-authenticate", self._challenge("insufficient_scope"))])
                return
        wait = self.rate_limiter.hit(principal.subject if principal is not None else "ip:" + ip)
        if wait > 0:
            await self._too_many(send, wait, "rate limit exceeded")
            return
        token = _PRINCIPAL.set(principal)
        try:
            await self.app(scope, receive, send)
        finally:
            _PRINCIPAL.reset(token)


#: 互換のための別名 (以前の API キー専用ミドルウェア)
APIKeyMiddleware = AuthMiddleware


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
    verifier = None
    if settings.oauth_issuer:
        if not settings.resource_url:
            raise ValueError("MONAKA_MCP_RESOURCE_URL is required when MONAKA_MCP_OAUTH_ISSUER is set")
        verifier = OAuthTokenVerifier(settings.oauth_issuer, settings.oauth_audience or settings.resource_url)
    if settings.api_keys or verifier is not None or settings.rate_limit > 0:
        app = AuthMiddleware(app, settings.api_keys, verifier, settings.resource_url, settings.oauth_scopes,
                             rate_limit=settings.rate_limit, auth_fail_limit=settings.auth_fail_limit,
                             proxy_hops=settings.proxy_hops)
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
