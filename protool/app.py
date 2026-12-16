"""短単位ファイルの長単位解析 UI (Streamlit)

    streamlit run protool/app.py
"""
import hashlib
import os
import sys

import pandas as pd
import streamlit as st

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import luw_runner as R  # noqa: E402

PREVIEW_ROWS = 1000
MAIN_COLUMNS = {
    "bccwj": ["boundary(S)", "orthToken(S)", "pos(S)", "BOB", "LUW", "l_orthToken", "l_reading",
              "l_pos", "l_cType", "l_cForm"],
    "bcpexport": ["boundary(S)", "orthToken(S)", "pos(S)", "bunsetsu1(L)", "luw(L)", "l_orthToken(L)",
                  "l_reading(L)", "l_pos(L)", "l_cType(L)", "l_cForm(L)"],
}

MIMES = {"csv": "text/csv", "tsv": "text/tab-separated-values",
         "xlsx": "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"}

st.set_page_config(page_title="Monaka 長単位解析", layout="wide")

# モデル置き場は画面ではなく設定ファイル (protool/config.toml か PROTOOL_CONFIG) で指定する
try:
    config = R.load_config()
    model_dir_root = R.config_model_dir(config)
    pa_conf = R.postanalysis_config(config)  # luw_postanalysis の置き場所 ([postanalysis])
except Exception as e:  # noqa: BLE001
    st.error(f"設定ファイルを読み込めません: {e}")
    st.stop()


@st.cache_resource(show_spinner="モデルを読み込んでいます…")
def get_predictor(model_dirs: tuple, device: str):
    return R.load_predictor(model_dirs, device)


def to_frame(rows, columns) -> pd.DataFrame:
    width = max([len(columns)] + [len(r) for r in rows])
    cols = list(columns) + [f"col{i + 1}" for i in range(len(columns), width)]
    return pd.DataFrame([r + [""] * (width - len(r)) for r in rows], columns=cols)


# ------------------------------------------------------------ sidebar: options
with st.sidebar:
    st.header("解析の設定")
    installed = R.list_models(model_dir_root)
    OTHER = "(モデル名・フォルダを入力)"
    default = installed.index("bccwj_core_bigbird") if "bccwj_core_bigbird" in installed else 0
    choice = st.selectbox("モデル", installed + [OTHER], index=default if installed else 0,
                          help="bccwj_core_bigbird は 3 つの CV モデルのアンサンブル (predict-bccwj の MODEL_DIRS)")
    if choice == OTHER:
        model = st.text_input("モデル名 / モデルフォルダ (カンマ区切りで複数可)", value="bccwj_core_bigbird")
    else:
        model = choice
    auto_download = st.checkbox("未インストールのモデルをダウンロードする", value=False)

    output_format = st.selectbox("出力形式 (--output-format)", R.OUTPUT_FORMATS,
                                 help="bccwj: 短単位の列 + 文節・長単位の列 / bcpexport: BCCWJ2 開発用の列")
    devices = R.available_devices()
    device = st.selectbox("デバイス (--device)", devices, help="cpu / mps (Apple Silicon) / GPU 番号")
    batch = st.number_input("バッチサイズ (--batch)", min_value=1, max_value=256, value=8)
    use_predicted_pos = st.checkbox("1 短単位の長単位でモデルが推定した品詞を使う (--use-predicted-pos)", value=False)

    st.header("長単位表の設定")
    st.caption("解析結果から luw_postanalysis (`python3 -m luw.postanalysis`) で、語彙素などを組み上げた長単位表を作ります。")
    pa_problems = pa_conf.problems()
    if output_format != "bccwj":
        pa_problems = ["出力形式 (--output-format) が bccwj のときだけ作れます。"] + pa_problems
    make_table = st.checkbox("解析のあとに長単位表も作る", value=not pa_problems, disabled=bool(pa_problems))
    corpus_name = st.text_input("コーパス名 (--corpus-name)", value="", disabled=bool(pa_problems),
                                help="長単位表の corpusName 列に入れる値")
    use_complex = st.checkbox("複合辞・連語リストを使う", value=True, disabled=bool(pa_problems),
                              help="オフにすると --no-complex")
    func_split = st.checkbox("リストにない助詞・助動詞の長単位を短単位に戻す", value=True,
                             disabled=bool(pa_problems), help="オフにすると --no-func-split")
    if pa_problems:
        st.warning("長単位表は作れません。\n\n" + "\n".join(f"- {p}" for p in pa_problems)
                   + "\n\n置き場所は設定ファイルの [postanalysis] で指定します。")

# ------------------------------------------------------------ main: input
st.title("Monaka 長単位解析")
st.write("短単位情報の入ったファイル (CSV / TSV / Excel) をアップロードすると、"
         "`monaka_cli predict-bccwj` と同じ処理で文節境界と長単位 (境界・書字形・読み・品詞・活用) を付与します。")

uploaded = st.file_uploader("入力ファイル", type=["csv", "tsv", "txt", "xlsx"])
if uploaded is None:
    with st.expander("入力ファイルの形式"):
        st.markdown(
            "- 1 行が 1 短単位。`boundary(S)` 列が `B` の行から新しい文が始まります。\n"
            f"- 必要な列: {', '.join(f'`{c}`' for c in R.REQUIRED_COLUMNS)}\n"
            "- 先頭行に列名があればその名前で列を探します。列名がなければ predict-bccwj と同じ列の並び "
            "(入力形式 suw: 25 列 / bcpexport: 68 列) とみなします。\n"
            "- CSV / TSV の文字コードは UTF-8 か Shift_JIS (cp932)。.txt は TSV として読みます。\n"
            "- サンプル: `protool/samples/` の sample.csv / sample.tsv / sample.xlsx")
    st.stop()

data = uploaded.getvalue()
file_key = hashlib.sha1(data).hexdigest()

sheet = None
try:
    table = R.read_table(data, uploaded.name)
    if table.kind == "xlsx" and len(table.sheet_names) > 1:
        sheet = st.selectbox("シート", table.sheet_names)
        table = R.read_table(data, uploaded.name, sheet=sheet)
except Exception as e:  # noqa: BLE001
    st.error(f"ファイルを読み込めません: {e}")
    st.stop()

if not table.rows:
    st.error("ファイルにデータがありません。")
    st.stop()

c1, c2, c3 = st.columns(3)
header = c1.checkbox("先頭行は列名", value=R.has_header(table))
fmts = list(R.INPUT_FORMATS)
input_format = c2.selectbox("入力形式 (--input-format)", fmts,
                            index=fmts.index(R.guess_input_format(table, header)),
                            help="列名がない場合の列の並び。suw: 25 列 (SUW_LIST) / bcpexport: 68 列 (BCPEXPORT_LIST)")
c3.markdown(f"**ファイル**: {R.FILE_KINDS[table.kind]}"
            + (f" ({table.encoding})" if table.encoding else "")
            + f"  \n**行数**: {len(table.rows) - (1 if header else 0):,} / **列数**: {table.n_cols}")

names = R.column_names(table, header, input_format)
if not header and table.n_cols != len(R.INPUT_FORMATS[input_format]):
    st.warning(f"列数 ({table.n_cols}) が入力形式 {input_format} の列数 "
               f"({len(R.INPUT_FORMATS[input_format])}) と一致しません。列の並びを確認してください。")

st.subheader("入力プレビュー")
body = table.rows[1:] if header else table.rows
st.dataframe(to_frame(body[:PREVIEW_ROWS], names), hide_index=True, height=260)

missing = R.missing_columns(names)
if missing:
    st.error("必要な列がありません: " + ", ".join(missing))
    st.stop()

records = R.to_records(table, header, input_format)
sentences = R.to_sentences(records)
if not any(r.get("boundary(S)") == "B" for r in records):
    st.warning("boundary(S) が B の行がないため、全体を 1 文として解析します。")
st.caption(f"{len(sentences):,} 文 / {len(records):,} 短単位")

# ------------------------------------------------------------ run
run_key = (file_key, sheet, header, input_format, model, model_dir_root, output_format, device,
           int(batch), use_predicted_pos)
if st.button("解析を実行", type="primary"):
    try:
        model_dirs = R.resolve_models(model, model_dir_root, auto_download=auto_download)
    except Exception as e:  # noqa: BLE001
        st.error(f"モデルを見つけられません: {e}")
        st.stop()
    try:
        predictor = get_predictor(tuple(model_dirs), device)
        bar = st.progress(0.0, text="解析しています…")
        rows = R.predict(predictor, sentences, output_format, batch=int(batch),
                         use_predicted_pos=use_predicted_pos,
                         progress=lambda done, total: bar.progress(done / total, text=f"解析しています… {done:,} / {total:,} 文"))
        bar.empty()
    except Exception as e:  # noqa: BLE001
        st.exception(e)
        st.stop()
    st.session_state["result"] = {"key": run_key, "rows": rows, "models": model_dirs}
    st.session_state.pop("post", None)
    run_post = make_table
else:
    run_post = False

result = st.session_state.get("result")
if not result or result["key"] != run_key:
    st.stop()

# ------------------------------------------------------------ result
rows = result["rows"]
columns = R.output_columns(output_format)
st.success(f"解析が終わりました ({len(rows):,} 行, モデル: {', '.join(R.model_label(m, model_dir_root) for m in result['models'])})")

st.subheader("結果プレビュー")
df = to_frame(rows[:PREVIEW_ROWS], columns)
only_main = st.toggle("主な列だけ表示", value=True)
if only_main:
    df = df[[c for c in MAIN_COLUMNS[output_format] if c in df.columns]]
st.dataframe(df, hide_index=True, height=420)
if len(rows) > PREVIEW_ROWS:
    st.caption(f"先頭 {PREVIEW_ROWS:,} 行を表示しています。")

st.subheader("ダウンロード")
d1, d2 = st.columns(2)
kinds = list(R.FILE_KINDS)
out_kind = d1.selectbox("ファイル形式", kinds, index=kinds.index(table.kind),
                        format_func=lambda k: R.FILE_KINDS[k] + (" (入力と同じ)" if k == table.kind else ""))
out_header = d2.checkbox("先頭行に列名を入れる", value=header,
                         help="入力に列名がない場合は predict-bccwj の出力と同じく列名なしが既定")
out_bytes = R.write_table(rows, columns, out_kind, include_header=out_header, encoding=table.encoding)
st.download_button("結果をダウンロード", data=out_bytes, file_name=R.output_filename(uploaded.name, out_kind),
                   mime=MIMES[out_kind], type="primary")

# ------------------------------------------------------------ post-analysis (luw_postanalysis)
st.divider()
st.subheader("長単位表 (語彙素などの組み上げ)")
if pa_problems:
    st.info("長単位表は作れません (左の「長単位表の設定」を参照)。")
    st.stop()
st.caption("luw_postanalysis の `python3 -m luw.postanalysis -i monaka.out -o luw.tsv"
           + (f" --corpus-name {corpus_name}" if corpus_name else "")
           + ("" if use_complex else " --no-complex") + ("" if func_split else " --no-func-split")
           + "` と同じ処理です。")
pa_key = (run_key, corpus_name, use_complex, func_split, pa_conf.home, pa_conf.lex_db_path)
cur = st.session_state.get("post")
if not (cur and cur["key"] == pa_key) and not run_post:
    if cur:
        st.write("長単位表の設定が変わりました。")
    run_post = st.button("長単位表を作る", type="primary")
if run_post:
    try:
        with st.spinner("長単位表を作っています…"):
            post = R.postanalyze(rows, pa_conf, corpus_name=corpus_name, use_complex=use_complex,
                                 func_split=func_split)
    except R.PostanalysisError as e:
        st.error("長単位表を作れませんでした。")
        st.code(str(e), language=None)
        st.stop()
    st.session_state["post"] = {"key": pa_key, "result": post}

post = st.session_state.get("post")
if not post or post["key"] != pa_key:
    st.stop()
post = post["result"]
st.success(f"長単位表を作りました ({len(post.rows):,} 長単位, 確認用の一覧 {len(post.report_rows):,} 件)")
with st.expander("集計 (luw.postanalysis の出力)"):
    st.code(post.log, language=None)
t1, t2 = st.tabs(["長単位表", "確認用の一覧"])
t1.dataframe(to_frame(post.rows[:PREVIEW_ROWS], post.columns), hide_index=True, height=420)
t2.dataframe(to_frame(post.report_rows[:PREVIEW_ROWS], post.report_columns), hide_index=True, height=300)

e1, e2 = st.columns(2)
pa_kind = e1.selectbox("ファイル形式", kinds, index=kinds.index(table.kind), key="pa_kind",
                       format_func=lambda k: R.FILE_KINDS[k] + (" (入力と同じ)" if k == table.kind else ""))
pa_header = e2.checkbox("先頭行に列名を入れる", value=True, key="pa_header",
                        help="luw.postanalysis の既定 (列名あり)。オフにすると --no-header と同じ")
b1, b2 = st.columns(2)
b1.download_button("長単位表をダウンロード",
                   data=R.write_table(post.rows, post.columns, pa_kind, include_header=pa_header,
                                      encoding=table.encoding),
                   file_name=R.output_filename(uploaded.name, pa_kind, "_luw_tbl"),
                   mime=MIMES[pa_kind], type="primary")
b2.download_button("確認用の一覧をダウンロード",
                   data=R.write_table(post.report_rows, post.report_columns, pa_kind, include_header=True,
                                      encoding=table.encoding),
                   file_name=R.output_filename(uploaded.name, pa_kind, "_luw_tbl.report"),
                   mime=MIMES[pa_kind])
