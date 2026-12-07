# -*- coding: utf-8 -*-
"""UD 形式 (CoNLL-U) への変換に使う cabocha2ud の準備

`cabocha2ud <https://github.com/udjapanese/cabocha2ud>`_ は PyPI で公開されていないため、
初めて使うときに GitHub のリポジトリから pip でインストールする (動作を確認したコミットに固定する)。

ただし、cabocha2ud は変換規則 (conf/) をカレントディレクトリからの相対パスで読み、conf/ は pip でインストールされる
パッケージに含まれない。また、固定したコミットの pyproject.toml はサブパッケージ (cabocha2ud.bd など) を
パッケージに含めていないため、pip でインストールしたものだけでは動かない。そこで、pip でのインストールは
依存パッケージのために行い、同じコミットのソース (cabocha2ud/ と conf/) を cabocha2ud 置き場
(:py:func:`get_cabocha2ud_dir`) に取得して、そこをカレントディレクトリにして実行する。

PyPI に公開するパッケージは依存関係に git の URL を書けないため、monaka の依存関係 (pyproject.toml) には含めていない。
"""

import importlib
import importlib.util
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
import urllib.request

from typing import Optional

CABOCHA2UD_REPO = "udjapanese/cabocha2ud"
CABOCHA2UD_URL = f"https://github.com/{CABOCHA2UD_REPO}"
#: 動作を確認した cabocha2ud のコミット
CABOCHA2UD_COMMIT = "77ad20bf26db8100dd1e857ab436b8eb474a699a"
#: pip でインストールする際の指定
CABOCHA2UD_PIP_SPEC = f"cabocha2ud @ git+{CABOCHA2UD_URL}.git@{CABOCHA2UD_COMMIT}"
CABOCHA2UD_DIR_ENV = "MONAKA_CABOCHA2UD_DIR" # cabocha2ud 置き場を指定する環境変数
CABOCHA2UD_DEFAULT_CONF = "bccwj" # 既定の変換規則 (conf/<名前>_<単位>_args.yaml)
UD_UNITS = ("suw", "luw") # UD 形式に変換するときの語の単位 (短単位・長単位)
_SOURCE_DIRS = ("cabocha2ud", "conf") # 取得するソースのフォルダ
_COMMIT_FILE = "COMMIT" # 取得したソースのコミットを記録するファイル


def _default_data_dir() -> str:
    # monaka.predictor.default_data_dir と同じ (torch を読み込まないようにここで定義する)
    cache = os.environ.get("XDG_CACHE_HOME") or os.path.join(os.path.expanduser("~"), ".cache")
    return os.path.join(cache, "monaka")


def get_cabocha2ud_dir(cabocha2ud_dir: Optional[str] = None) -> str:
    """cabocha2ud 置き場 (cabocha2ud のソースと conf/ を置くフォルダ) を返す

    優先順位: 引数 cabocha2ud_dir > 環境変数 MONAKA_CABOCHA2UD_DIR > ~/.cache/monaka/cabocha2ud
    clone した cabocha2ud のフォルダを指定すると、そのコードと conf/ を使う。
    """
    path = cabocha2ud_dir or os.environ.get(CABOCHA2UD_DIR_ENV) or os.path.join(_default_data_dir(), "cabocha2ud")
    return os.path.abspath(os.path.expanduser(path))


def is_cabocha2ud_installed() -> bool:
    """cabocha2ud (とその依存パッケージ) が pip でインストールされているかを返す"""
    importlib.invalidate_caches()
    return importlib.util.find_spec("cabocha2ud") is not None


def install_cabocha2ud() -> None:
    """cabocha2ud を GitHub のリポジトリから pip でインストールする (今の Python の環境に入る)

    Raises:
        RuntimeError: pip が失敗した場合 (git がない場合など)
    """
    print(f"Installing cabocha2ud from {CABOCHA2UD_URL} (commit {CABOCHA2UD_COMMIT[:7]}) with pip ...", file=sys.stderr)
    proc = subprocess.run([sys.executable, "-m", "pip", "install", CABOCHA2UD_PIP_SPEC],
                          capture_output=True, text=True, encoding="utf-8", errors="replace")
    if proc.returncode != 0:
        raise RuntimeError(
            f"failed to install cabocha2ud (pip needs git to install from {CABOCHA2UD_URL}). "
            f"Install it manually: pip install \"{CABOCHA2UD_PIP_SPEC}\"\n{proc.stderr[-2000:]}")


def download_cabocha2ud_source(cabocha2ud_dir: Optional[str] = None) -> str:
    """固定したコミットの cabocha2ud のソース (cabocha2ud/ と conf/) を cabocha2ud 置き場に取得する

    Returns:
        str: cabocha2ud 置き場
    """
    base = get_cabocha2ud_dir(cabocha2ud_dir)
    url = f"https://codeload.github.com/{CABOCHA2UD_REPO}/tar.gz/{CABOCHA2UD_COMMIT}"
    print(f"Downloading cabocha2ud (commit {CABOCHA2UD_COMMIT[:7]}) from {CABOCHA2UD_URL} ...", file=sys.stderr)
    os.makedirs(base, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=base) as tmp:
        tar_path = os.path.join(tmp, "cabocha2ud.tar.gz")
        urllib.request.urlretrieve(url, tar_path)
        src_tmp = os.path.join(tmp, "src")
        with tarfile.open(tar_path) as t:
            for m in t.getmembers():
                # <リポジトリ名>-<コミット>/(cabocha2ud|conf)/... の通常のファイルだけを取り出す
                parts = m.name.split("/")
                if len(parts) < 3 or parts[1] not in _SOURCE_DIRS or not m.isfile():
                    continue
                if any(p in ("", ".", "..") for p in parts[1:]):
                    raise RuntimeError(f"unsafe path in archive: {m.name}")
                dst_path = os.path.join(src_tmp, *parts[1:])
                os.makedirs(os.path.dirname(dst_path), exist_ok=True)
                src = t.extractfile(m)
                if src is None:
                    continue
                with src, open(dst_path, "wb") as dst:
                    shutil.copyfileobj(src, dst)
        for d in _SOURCE_DIRS:
            if not os.path.isdir(os.path.join(src_tmp, d)):
                raise RuntimeError(f"{d}/ is not found in {url}")
        for d in _SOURCE_DIRS:
            target = os.path.join(base, d)
            if os.path.exists(target):
                shutil.rmtree(target)
            shutil.move(os.path.join(src_tmp, d), target)
    with open(os.path.join(base, _COMMIT_FILE), "w", encoding="utf-8") as f:
        f.write(CABOCHA2UD_COMMIT + "\n")
    return base


def _source_commit(base: str) -> Optional[str]:
    path = os.path.join(base, _COMMIT_FILE)
    if not os.path.isfile(path):
        return None
    with open(path, encoding="utf-8") as f:
        return f.read().strip()


def _has_source(base: str) -> bool:
    return os.path.isfile(os.path.join(base, "cabocha2ud", "__main__.py")) and os.path.isdir(os.path.join(base, "conf"))


def ensure_cabocha2ud(cabocha2ud_dir: Optional[str] = None, auto_install: bool = True, force: bool = False) -> str:
    """cabocha2ud を使えるようにして、cabocha2ud 置き場 (実行時のカレントディレクトリにするフォルダ) を返す

    cabocha2ud がインストールされていなければ pip でインストールし (依存パッケージのため)、
    cabocha2ud 置き場にソースがなければ取得する。既定の置き場のソースは固定したコミットに合わせる。
    置き場を指定した場合 (clone したフォルダなど)、ソースがあればそのまま使う。

    Args:
        cabocha2ud_dir: cabocha2ud 置き場 (:py:func:`get_cabocha2ud_dir`)
        auto_install: インストールされていない場合に自動でインストール・取得する. Defaults to True.
        force: インストール済みでも、インストールとソースの取得をやり直す. Defaults to False.

    Returns:
        str: cabocha2ud 置き場
    """
    base = get_cabocha2ud_dir(cabocha2ud_dir)
    hint = f"Run `monaka_cli download cabocha2ud`, or install it with: pip install \"{CABOCHA2UD_PIP_SPEC}\""
    if force or not is_cabocha2ud_installed():
        if not auto_install:
            raise FileNotFoundError(f"cabocha2ud is not installed. {hint}")
        install_cabocha2ud()
    is_default = cabocha2ud_dir is None and os.environ.get(CABOCHA2UD_DIR_ENV) is None
    stale = is_default and _source_commit(base) != CABOCHA2UD_COMMIT
    if force or not _has_source(base) or stale:
        if not auto_install:
            raise FileNotFoundError(f"cabocha2ud is not found in {base}. {hint}")
        download_cabocha2ud_source(cabocha2ud_dir)
    return base


# ---------------------------------------------------------------------------
# 常駐ワーカー
# ---------------------------------------------------------------------------

class Cabocha2UDWorker:
    """cabocha2ud を常駐させて、変換を繰り返し行うワーカー

    cabocha2ud をコマンドとして実行すると、Python の起動と cabocha2ud の読み込みに毎回時間がかかる
    (サーバーなどで 1 文ずつ変換する場合は、変換そのものより長い)。このクラスは、cabocha2ud を読み込んだ
    別プロセス (``python -m monaka.ud_util``) を 1 つ起動しておき、変換のたびに要求を送る。
    cabocha2ud は変換規則 (conf/) をカレントディレクトリから読み、標準出力に書くこともあるので、
    同じプロセスの中ではなく、cabocha2ud 置き場をカレントディレクトリにした別プロセスで実行する。

    変換は 1 件ずつ順番に行う (スレッドセーフ)。ワーカーが終了していた場合は、次の変換のときに起動し直す。

    Args:
        cabocha2ud_dir: cabocha2ud 置き場 (:py:func:`get_cabocha2ud_dir`)
    """

    def __init__(self, cabocha2ud_dir: Optional[str] = None) -> None:
        import threading
        self.cabocha2ud_dir = get_cabocha2ud_dir(cabocha2ud_dir)
        self._lock = threading.Lock()
        self._proc: Optional[subprocess.Popen] = None

    def _start(self) -> subprocess.Popen:
        env = dict(os.environ, PYTHONUTF8="1")
        # monaka を読み込めるように、monaka のあるフォルダを PYTHONPATH の末尾に加える
        # (カレントディレクトリの cabocha2ud が優先される)
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        env["PYTHONPATH"] = os.pathsep.join(p for p in (env.get("PYTHONPATH"), root) if p)
        return subprocess.Popen([sys.executable, "-m", "monaka.ud_util"], cwd=self.cabocha2ud_dir, env=env,
                                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                                text=True, encoding="utf-8", bufsize=1)

    def _kill(self) -> None:
        if self._proc is not None:
            self._proc.kill()
            self._proc.wait()
            self._proc = None

    def convert(self, src: str, dst: str, conf: str, timeout: Optional[float] = None) -> None:
        """CaboCha 形式のファイル src を UD 形式に変換して dst に書く

        Args:
            src: 入力 (長単位の情報付きの CaboCha 形式) のパス
            dst: 出力 (CoNLL-U) のパス
            conf: cabocha2ud の設定ファイル (configargparse) のパス
            timeout: 待つ秒数 (超えたらワーカーを止めて RuntimeError)

        Raises:
            RuntimeError: 変換に失敗した場合
        """
        import json
        import selectors
        with self._lock:
            if self._proc is None or self._proc.poll() is not None:
                self._proc = self._start()
            proc = self._proc
            assert proc.stdin is not None and proc.stdout is not None
            try:
                proc.stdin.write(json.dumps({"src": src, "dst": dst, "conf": conf}) + "\n")
                proc.stdin.flush()
                with selectors.DefaultSelector() as sel:
                    sel.register(proc.stdout, selectors.EVENT_READ)
                    if not sel.select(timeout):
                        self._kill()
                        raise RuntimeError(f"cabocha2ud did not respond in {timeout:g} sec")
                line = proc.stdout.readline()
            except (BrokenPipeError, OSError) as e:
                self._kill()
                raise RuntimeError(f"cabocha2ud worker failed: {e}")
            if not line:
                self._kill()
                raise RuntimeError("cabocha2ud worker exited unexpectedly")
            res = json.loads(line)
            if not res.get("ok"):
                raise RuntimeError(f"cabocha2ud failed: {res.get('error', '')}")

    def close(self) -> None:
        """ワーカーを終了する"""
        with self._lock:
            if self._proc is not None:
                try:
                    assert self._proc.stdin is not None
                    self._proc.stdin.close()
                    self._proc.wait(timeout=5)
                except Exception:
                    pass
                self._kill()


def _worker_main() -> None:
    """:py:class:`Cabocha2UDWorker` のワーカーの本体 (cabocha2ud 置き場をカレントディレクトリにして実行する)

    標準入力から 1 行 1 件の要求 ``{"src", "dst", "conf"}`` を読み、cabocha2ud のコマンドと同じ処理
    (``cabocha2ud <src> -c <conf> -w <dst>``) で変換して、 ``{"ok": true}`` か
    ``{"ok": false, "error": ...}`` を 1 行で返す。cabocha2ud が標準出力に書いた内容は標準エラー出力に回す。
    """
    import json
    import traceback
    out = sys.stdout
    sys.stdout = sys.stderr
    from cabocha2ud.__main__ import main as cabocha2ud_main
    for line in sys.stdin:
        if not line.strip():
            continue
        try:
            req = json.loads(line)
            sys.argv = ["cabocha2ud", req["src"], "-c", req["conf"], "-w", req["dst"]]
            cabocha2ud_main()
            res = {"ok": True}
        except (Exception, SystemExit) as e:
            traceback.print_exc()
            res = {"ok": False, "error": f"{type(e).__name__}: {e}"[-500:]}
        out.write(json.dumps(res) + "\n")
        out.flush()


if __name__ == "__main__":
    _worker_main()
