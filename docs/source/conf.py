# Configuration file for the Sphinx documentation builder.
#
# For the full list of built-in configuration values, see the documentation:
# https://www.sphinx-doc.org/en/master/usage/configuration.html

# -- Project information -----------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#project-information
import os
import sys
# リポジトリのルート (docs/source から2つ上) を import パスに追加して monaka パッケージを読み込む
sys.path.insert(0, os.path.abspath('../..'))

project = 'Monaka'
copyright = '2026, Hiroaki Ozaki (Monaka.AI)'
author = 'Hiroaki Ozaki (Monaka.AI)'
release = '1.0'

# -- General configuration ---------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#general-configuration

extensions = [
    'sphinx.ext.autodoc',
    'sphinx.ext.napoleon',
]

# autodoc 用: 重い/ネイティブ依存のパッケージはインストールせずにモックする
# (ドキュメントのビルドに torch などを必要としないため)
autodoc_mock_imports = [
    "torch",
    "transformers",
    "fugashi",
    "ipadic",
    "ufal",
    "stanza",
    "mcp",
    "anyio",
    "uvicorn",
    "onnx",
    "onnxruntime",
]
autodoc_member_order = "bysource"

templates_path = ['_templates']
exclude_patterns = []

language = 'ja'

# -- Options for HTML output -------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#options-for-html-output

html_theme = 'pydata_sphinx_theme'
html_title = 'Monaka'

html_theme_options = {
    "icon_links": [
         {
             "name": "GitHub",
             "url": "https://github.com/Monaka-AI/monaka/",  # required
             "icon": "fab fa-github",
             "type": "fontawesome",  # Default is fontawesome
         },
         {
             "name": "X",
             "url": "https://x.com/MonakaAI123",
             "icon": "fab fa-twitter",
         },
     ],
}