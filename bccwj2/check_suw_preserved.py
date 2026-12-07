#!/usr/bin/env python3
"""predict-bccwj の入力の短単位 (列) が出力でも保持されているかを確かめる

    python bccwj2/check_suw_preserved.py INPUT.tsv OUTPUT.tsv

* 入力と出力を 1 行ずつ対応させ、同じ名前の列の値を比べる。比べる列は既定では
  入力の短単位の列 (名前が "(S)" で終わる列) のうち、出力にもある列。
* 先頭行が見出し行 (列名の行) であれば自動で読み飛ばし、その列名で列を探す (入出力とも)。
  見出し行がなければ、列の数から predict-bccwj の入力形式 (suw / suw2 / bcpexport) と
  出力形式 (bccwj / bcpexport) を判定し、その列の並びとみなす。
* 空セル ""・"*"・"NULL" は同じ意味として、すべて空セルにそろえてから比べる。
* 入力は predict-bccwj と同じく csv モジュール (タブ区切り) で読み、
  出力は predict-bccwj が引用符なしでタブをつないで書くため、タブで分割して読む。
* 空行は読み飛ばす。

すべて保持されていれば終了コード 0、違いがあれば 1、入力の誤りは 2 を返す。

列の並びは monaka/cli.py と monaka/predictor.py から読み取る (monaka を import しないので
torch などがなくても動く)。
"""
from __future__ import annotations

import argparse
import ast
import csv
import difflib
import sys
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent
CLI_PY = REPO_ROOT / "monaka" / "cli.py"
PREDICTOR_PY = REPO_ROOT / "monaka" / "predictor.py"

# 同じ意味として空セルにそろえる値
EMPTY_VALUES = {"", "*", "NULL"}


# ---------------------------------------------------------------------------
# 列の並び (monaka のソースから読み取る)
# ---------------------------------------------------------------------------

def _str_list(node: ast.AST) -> Optional[List[str]]:
    if isinstance(node, ast.List) and all(isinstance(e, ast.Constant) and isinstance(e.value, str)
                                          for e in node.elts):
        return [e.value for e in node.elts]
    return None


def _module_lists(path: Path) -> Dict[str, List[str]]:
    """モジュール直下の NAME = [...] (文字列のリスト) を集める"""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    out = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            v = _str_list(node.value)
            if v is not None:
                out[node.targets[0].id] = v
    return out


def _encoder_fields(path: Path) -> Dict[str, List[str]]:
    """@Encoder.register("名前") の付いたクラスの FIELDS を集める"""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    out = {}
    for node in tree.body:
        if not isinstance(node, ast.ClassDef):
            continue
        name = None
        for d in node.decorator_list:
            if (isinstance(d, ast.Call) and isinstance(d.func, ast.Attribute) and d.func.attr == "register"
                    and d.args and isinstance(d.args[0], ast.Constant)):
                name = d.args[0].value
        if name is None:
            continue
        for stmt in node.body:
            if (isinstance(stmt, ast.Assign) and len(stmt.targets) == 1
                    and isinstance(stmt.targets[0], ast.Name) and stmt.targets[0].id == "FIELDS"):
                v = _str_list(stmt.value)
                if v is not None:
                    out[name] = v
    return out


def load_formats() -> Tuple[Dict[str, List[str]], Dict[str, List[str]]]:
    lists = _module_lists(CLI_PY)
    input_formats = {
        "suw": lists["SUW_LIST"],
        "suw2": lists["SUW2_LIST"],
        "bcpexport": lists["BCPEXPORT_LIST"],
    }
    output_formats = _encoder_fields(PREDICTOR_PY)
    return input_formats, output_formats


# ---------------------------------------------------------------------------
# 読み込み
# ---------------------------------------------------------------------------

def read_input_rows(path: Path) -> List[Tuple[int, List[str]]]:
    """(行番号, セル) のリスト。predict-bccwj と同じく csv モジュールで読む"""
    rows = []
    with open(path, encoding="utf-8", newline="") as f:
        reader = csv.reader(f, delimiter="\t")
        for row in reader:
            if not row or all(c.strip() == "" for c in row):
                continue
            rows.append((reader.line_num, row))
    return rows


def read_output_rows(path: Path) -> List[Tuple[int, List[str]]]:
    """(行番号, セル) のリスト。predict-bccwj の出力は引用符なしなのでタブで分ける"""
    rows = []
    with open(path, encoding="utf-8", newline="") as f:
        for i, line in enumerate(f, 1):
            line = line.rstrip("\r\n")
            if line.strip() == "":
                continue
            rows.append((i, line.split("\t")))
    return rows


def is_header(row: Sequence[str], known: set) -> bool:
    """列名の行か。空でないセルの半分以上が既知の列名 (かつ 2 つ以上) なら見出し行とみなす"""
    cells = [c.strip() for c in row if c.strip()]
    hits = sum(1 for c in cells if c in known)
    return hits >= 2 and hits * 2 >= len(cells)


def resolve_columns(rows: List[Tuple[int, List[str]]], formats: Dict[str, List[str]], fmt: str,
                    known: set, side: str) -> Tuple[List[str], List[Tuple[int, List[str]]], str]:
    """列名・データ行・説明を返す。見出し行があれば読み飛ばす"""
    if not rows:
        return [], rows, "(空)"
    if is_header(rows[0][1], known):
        header = [c.strip() for c in rows[0][1]]
        return header, rows[1:], f"見出し行あり ({rows[0][0]} 行目を読み飛ばし)"
    if fmt != "auto":
        return formats[fmt], rows, f"見出し行なし、形式 {fmt}"
    width = Counter(len(r) for _, r in rows).most_common(1)[0][0]
    cands = [name for name, cols in formats.items() if len(cols) == width]
    if not cands:
        raise SystemExit(f"error: {side}の列の数 ({width}) から形式を判定できません。"
                         f"--{side_opt(side)}-format で指定してください "
                         f"({', '.join(f'{k}={len(v)}列' for k, v in formats.items())})")
    return formats[cands[0]], rows, f"見出し行なし、列の数 {width} から形式 {cands[0]} と判定"


def side_opt(side: str) -> str:
    return "input" if side == "入力" else "output"


def normalize(v: str) -> str:
    return "" if v in EMPTY_VALUES else v


# ---------------------------------------------------------------------------
# 比較
# ---------------------------------------------------------------------------

def main(argv: Optional[Sequence[str]] = None) -> int:
    input_formats, output_formats = load_formats()

    ap = argparse.ArgumentParser(description="predict-bccwj の入力の短単位が出力でも保持されているかを確かめる")
    ap.add_argument("input", type=Path, help="predict-bccwj に与えた入力ファイル (TSV)")
    ap.add_argument("output", type=Path, help="predict-bccwj の出力ファイル (TSV)")
    ap.add_argument("--input-format", choices=["auto", *input_formats], default="auto",
                    help="見出し行がないときの入力の列の並び (既定: 列の数から判定)")
    ap.add_argument("--output-format", choices=["auto", *output_formats], default="auto",
                    help="見出し行がないときの出力の列の並び (既定: 列の数から判定)")
    ap.add_argument("--columns", nargs="+", metavar="COL",
                    help="比べる列 (既定: 入力の \"(S)\" で終わる列のうち出力にもある列)")
    ap.add_argument("--max-show", type=int, default=20, help="表示する違いの数の上限 (既定 20、0 で全部)")
    ap.add_argument("--report", type=Path, help="違いをすべて TSV に書き出すファイル")
    args = ap.parse_args(argv)

    known = {c for cols in [*input_formats.values(), *output_formats.values()] for c in cols}

    in_rows = read_input_rows(args.input)
    out_rows = read_output_rows(args.output)
    in_cols, in_rows, in_desc = resolve_columns(in_rows, input_formats, args.input_format, known, "入力")
    out_cols, out_rows, out_desc = resolve_columns(out_rows, output_formats, args.output_format, known, "出力")

    print(f"入力: {args.input} ({len(in_rows)} 行, {in_desc})")
    print(f"出力: {args.output} ({len(out_rows)} 行, {out_desc})")

    if args.columns:
        missing = [c for c in args.columns if c not in in_cols or c not in out_cols]
        if missing:
            print(f"error: 入力か出力にない列があります: {', '.join(missing)}", file=sys.stderr)
            return 2
        cols = list(args.columns)
    else:
        suw_cols = [c for c in in_cols if c.endswith("(S)")]
        cols = [c for c in suw_cols if c in out_cols]
        dropped = [c for c in suw_cols if c not in out_cols]
        if dropped:
            print(f"注意: 出力の形式にないため比べない入力の列: {', '.join(dropped)}")
    if not cols:
        print("error: 比べる列がありません", file=sys.stderr)
        return 2
    print(f"比べる列 ({len(cols)}): {', '.join(cols)}")
    print("空セル \"\"・\"*\"・\"NULL\" は同じとみなす")
    print()

    in_idx = [in_cols.index(c) for c in cols]
    out_idx = [out_cols.index(c) for c in cols]

    def key(row: List[str], idx: List[int]) -> Tuple[str, ...]:
        return tuple(normalize(row[i]) if i < len(row) else "" for i in idx)

    in_keys = [key(r, in_idx) for _, r in in_rows]
    out_keys = [key(r, out_idx) for _, r in out_rows]

    # 列の数が足りない行
    short_rows = [(n, "入力", len(r)) for n, r in in_rows if len(r) < max(in_idx) + 1]
    short_rows += [(n, "出力", len(r)) for n, r in out_rows if len(r) < max(out_idx) + 1]

    # diff の記録: (種類, 入力行番号, 出力行番号, 列, 入力の値, 出力の値)
    diffs: List[Tuple[str, str, str, str, str, str]] = []
    col_counter: Counter = Counter()
    mismatch_rows = 0
    missing_rows = 0
    extra_rows = 0

    def compare_pair(i: int, j: int) -> None:
        nonlocal mismatch_rows
        a, b = in_keys[i], out_keys[j]
        if a == b:
            return
        mismatch_rows += 1
        for c, x, y in zip(cols, a, b):
            if x != y:
                col_counter[c] += 1
                diffs.append(("値の違い", str(in_rows[i][0]), str(out_rows[j][0]), c, x, y))

    if len(in_keys) == len(out_keys):
        for i in range(len(in_keys)):
            compare_pair(i, i)
    else:
        # 行の数が違うときは、行の抜けや増えを見つけるために対応をとる
        sm = difflib.SequenceMatcher(None, in_keys, out_keys, autojunk=False)
        for tag, i1, i2, j1, j2 in sm.get_opcodes():
            if tag == "equal":
                continue
            if tag == "replace" and (i2 - i1) == (j2 - j1):
                for k in range(i2 - i1):
                    compare_pair(i1 + k, j1 + k)
                continue
            for i in range(i1, i2):
                missing_rows += 1
                diffs.append(("出力にない行", str(in_rows[i][0]), "", "", " ".join(in_keys[i]).strip(), ""))
            for j in range(j1, j2):
                extra_rows += 1
                diffs.append(("入力にない行", "", str(out_rows[j][0]), "", "", " ".join(out_keys[j]).strip()))

    ok = not diffs and not short_rows

    # 結果
    print(f"行数: 入力 {len(in_keys)} / 出力 {len(out_keys)}"
          + ("" if len(in_keys) == len(out_keys) else "  ← 一致しません"))
    if short_rows:
        print(f"列の数が足りない行: {len(short_rows)}")
        for n, side, w in short_rows[:args.max_show or None]:
            print(f"  {side} {n} 行目: {w} 列")
    if missing_rows or extra_rows:
        print(f"出力にない入力の行: {missing_rows} / 入力にない出力の行: {extra_rows}")
    print(f"値の違う行: {mismatch_rows}")
    if col_counter:
        print("列ごとの違いの数:")
        for c in cols:
            if col_counter[c]:
                print(f"  {c}\t{col_counter[c]}")

    if diffs:
        shown = diffs if args.max_show == 0 else diffs[:args.max_show]
        print()
        print(f"違い ({len(shown)}/{len(diffs)} 件を表示):")
        for kind, ln_in, ln_out, c, x, y in shown:
            if kind == "値の違い":
                print(f"  入力 {ln_in} 行目 / 出力 {ln_out} 行目  {c}: {x!r} → {y!r}")
            elif kind == "出力にない行":
                print(f"  出力にない行: 入力 {ln_in} 行目  {x}")
            else:
                print(f"  入力にない行: 出力 {ln_out} 行目  {y}")

    if args.report:
        with open(args.report, "w", encoding="utf-8", newline="") as f:
            w = csv.writer(f, delimiter="\t", lineterminator="\n")
            w.writerow(["kind", "input_line", "output_line", "column", "input_value", "output_value"])
            w.writerows(diffs)
        print(f"\n違いを {args.report} に書き出しました")

    print()
    print("結果: " + ("OK (入力の短単位はすべて出力に保持されています)" if ok else "NG (違いがあります)"))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
