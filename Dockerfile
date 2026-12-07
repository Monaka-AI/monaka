# Monaka MCP サーバー (CPU / ONNX int8)
#
# モデル (ONNX int8) ・現代語 UniDic・Hugging Face のトークナイザ・cabocha2ud (UD 形式への変換) は
# ビルド時に取得してイメージに含める。
# 実行時は外部にアクセスしない (コールドスタートを短くするため)。

FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    MONAKA_MODEL_DIR=/opt/monaka \
    MONAKA_DIC_DIR=/opt/monaka \
    HF_HOME=/opt/monaka/hf \
    MONAKA_CABOCHA2UD_DIR=/opt/monaka/cabocha2ud

WORKDIR /app

# CPU 版 torch (CUDA 版より 2GB 以上小さい)。ONNX モデルでも前処理などで torch を読み込む
RUN pip install --index-url https://download.pytorch.org/whl/cpu "torch>=2.13.0"

COPY pyproject.toml README.md LICENSE ./
COPY monaka ./monaka
RUN pip install ".[dep,mcp,mcp-firestore]"

# cabocha2ud (PyPI にないため GitHub から pip で入れる。git はそのときだけ使う)。
# 実行のたびにソースをコンパイルしないよう、.pyc を作っておく
RUN apt-get update \
 && apt-get install -y --no-install-recommends git \
 && monaka_cli download cabocha2ud \
 && python -m compileall -q "$MONAKA_CABOCHA2UD_DIR/cabocha2ud" \
 && apt-get purge -y --auto-remove git \
 && rm -rf /var/lib/apt/lists/*

# 辞書・モデルの取得と、トークナイザのキャッシュ (1回解析して Hugging Face から取得させる)。
# UD 形式への変換も1回試す
RUN monaka_cli download gendai \
 && monaka_cli download bccwj_core_bigbird_onnx_int8 \
 && monaka_cli download dep_bccwj_bert_attn_onnx_int8 \
 && MONAKA_MCP_DICTIONARIES=gendai python -c "import anyio; from monaka import mcpserver as m; print(anyio.run(m.parse, '今日はいい天気ですね。')); print(anyio.run(m.parse, '今日はいい天気ですね。', 'gendai', 'conllu'))" \
 && chmod -R a+rX /opt/monaka

ENV HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1 \
    MONAKA_MCP_DICTIONARIES=gendai \
    MONAKA_ONNX_THREADS=2 \
    PORT=8080

RUN useradd --create-home --uid 1000 monaka
USER monaka

EXPOSE 8080
CMD ["monaka_mcp", "--transport", "streamable-http", "--host", "0.0.0.0", "--preload"]
