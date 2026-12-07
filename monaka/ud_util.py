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
