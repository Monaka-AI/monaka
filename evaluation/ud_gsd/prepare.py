# -*- coding: utf-8 -*-
"""UD_Japanese-GSD の評価に使うデータと評価スクリプトを取得する

使い方:
    python evaluation/ud_gsd/prepare.py [--data-dir evaluation/ud_gsd/data]

取得するもの (評価結果を出したときと同じ版に固定する):
    - UD_Japanese-GSD (短単位) と UD_Japanese-GSDLUW (長単位) のリポジトリ (git clone)
    - CoNLL 2018 shared task の評価スクリプト conll18_ud_eval.py (SHA-256 を確かめる)

UD のデータは CC BY-SA 4.0、評価スクリプトは MPL 2.0 のため、リポジトリには含めず、ここで取得する。
"""

import argparse
import hashlib
import os
import subprocess
import sys
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))

TREEBANKS = {
    "UD_Japanese-GSD": "c662dc96ed5ee5ac0fc8b5e44261557e431f50e6",
    "UD_Japanese-GSDLUW": "175a417196f1e01735d747b589aa3e75d96ad652",
}
EVAL_SCRIPT_URL = "https://universaldependencies.org/conll18/conll18_ud_eval.py"
EVAL_SCRIPT_SHA256 = "1072e02af00b1a56205b5e8216d51dee9b8944a104d80744afaccc78859fcb16"


def git(*args, cwd=None):
    subprocess.run(["git", *args], cwd=cwd, check=True)


def fetch_treebank(name: str, commit: str, data_dir: str) -> None:
    path = os.path.join(data_dir, name)
    if not os.path.isdir(os.path.join(path, ".git")):
        git("clone", "--quiet", f"https://github.com/UniversalDependencies/{name}.git", path)
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=path, check=True,
                          capture_output=True, text=True).stdout.strip()
    if head != commit:
        git("fetch", "--quiet", "origin", commit, cwd=path)
        git("checkout", "--quiet", commit, cwd=path)
    print(f"{name}: {commit[:7]} ({path})", file=sys.stderr)


def fetch_eval_script(data_dir: str) -> None:
    path = os.path.join(data_dir, "conll18_ud_eval.py")
    if not os.path.isfile(path):
        urllib.request.urlretrieve(EVAL_SCRIPT_URL, path)
    with open(path, "rb") as f:
        digest = hashlib.sha256(f.read()).hexdigest()
    if digest != EVAL_SCRIPT_SHA256:
        os.remove(path)
        raise RuntimeError(f"SHA-256 of {EVAL_SCRIPT_URL} differs from the expected one: {digest}")
    print(f"conll18_ud_eval.py: {path}", file=sys.stderr)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", default=os.path.join(HERE, "data"), help="取得先のフォルダ")
    args = parser.parse_args()
    os.makedirs(args.data_dir, exist_ok=True)
    for name, commit in TREEBANKS.items():
        fetch_treebank(name, commit, args.data_dir)
    fetch_eval_script(args.data_dir)


if __name__ == "__main__":
    main()
