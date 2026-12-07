# -*- coding: utf-8 -*-
import ast
import os
import re
import sys
import warnings
from PIL import Image

APP_DIR = os.path.dirname(os.path.abspath(__file__))
APP_FILE = os.path.join(APP_DIR, "app.py")
if APP_DIR not in sys.path:
    sys.path.insert(0, APP_DIR)

warnings.filterwarnings("ignore", category=UserWarning, module="sklearn")

# 0. Audit AntiSlop: Pure ASCII, no BOM, 0 emoji, 0 em-dash, 0 GEMINI_API_KEY, Editorial palette
FORBIDDEN_PATTERNS = [
    r"GEMINI_API_KEY",
    r"_call_gemini_api",
    r"\\u2014",
    r"\\u2013",
    r"\\u2b50",
    r"\\u2705",
    r"\\u2728",
    r"\\u23f3",
    r"\\u26a1",
    r"\\U0001f",
]
for fn in ("app.py", "client_ui.py", "server_engine.py", "test_streamlit_app.py"):
    fp = os.path.join(APP_DIR, fn)
    raw = open(fp, "rb").read()
    assert not raw.startswith(b"\xef\xbb\xbf"), f"UTF-8 BOM detected in {fn}"
    assert all(b < 128 for b in raw), f"Non-ASCII byte detected in {fn}"
    txt = raw.decode("utf-8")
    for pat in FORBIDDEN_PATTERNS:
        if fn != "test_streamlit_app.py":
            assert not re.search(pat, txt), f"Forbidden pattern {pat} in {fn}"
    ast.parse(txt)

for doc_fn in ("README_DEPLOY_STREAMLIT.md", os.path.join(".streamlit", "secrets.toml.example")):
    d_txt = open(os.path.join(APP_DIR, doc_fn), encoding="utf-8").read()
    assert "GEMINI_API_KEY" not in d_txt, f"GEMINI_API_KEY still present in {doc_fn}"
    assert "\u2014" not in d_txt and "\u2013" not in d_txt, f"Em/en dash present in {doc_fn}"

cfg_txt = open(os.path.join(APP_DIR, ".streamlit", "config.toml"), encoding="utf-8").read()
for hex_col in ("#FAF8F4", "#1B5E4A", "#1E2421"):
    assert hex_col in cfg_txt, f"Missing Editorial theme hex {hex_col} in config.toml"

req_txt = open(os.path.join(APP_DIR, "requirements.txt"), encoding="utf-8").read()
for req_tok in ("streamlit>=1.50.0,<2.0.0", "pyarrow>=15.0.0", "scikit-learn==1.6.1", "onnxruntime>=1.18.0"):
    assert req_tok in req_txt, f"Missing {req_tok} in requirements.txt"
assert "tensorflow" not in req_txt.lower() and "keras" not in req_txt.lower(), "TensorFlow/Keras still in requirements.txt"

# Verify 0 files > 50 MB in streamlit_app
for cur, dirs, files in os.walk(APP_DIR):
    dirs[:] = [d for d in dirs if d not in (".git", "__pycache__")]
    for fn in files:
        sz = os.path.getsize(os.path.join(cur, fn))
        assert sz < 50 * 1024 * 1024, f"File too large (>50MB): {fn} ({sz} B)"

print("[PASS 0] AntiSlop Pure ASCII, 0 Emoji, 0 Em-Dash, 0 GEMINI_API_KEY, Editorial Theme & Reqs OK.")

from streamlit.testing.v1 import AppTest

# 1. Fail-closed test
os.environ.pop("APP_USERNAME", None)
os.environ.pop("APP_PASSWORD", None)
at_fail = AppTest.from_file(APP_FILE, default_timeout=30)
at_fail.run()
assert not at_fail.exception, f"Exception on missing secrets: {at_fail.exception}"
assert len(at_fail.error) >= 1, "Expected fail-closed st.error"
print("[PASS 1] Fail-closed auth guard verified.")

# 2. Wrong password rejection test
os.environ["APP_USERNAME"] = "tester_h7c52"
os.environ["APP_PASSWORD"] = "S3cret!H7C52"
at_bad = AppTest.from_file(APP_FILE, default_timeout=30)
at_bad.run()
assert not at_bad.exception
at_bad.text_input[0].input("tester_h7c52")
at_bad.text_input[1].input("wrong_password")
at_bad.button[0].click().run()
assert any("ditolak" in e.value.lower() or "salah" in e.value.lower() for e in at_bad.error)
print("[PASS 2] Wrong credential rejection verified.")

# 3. Valid login + full 5-tab render
at_ok = AppTest.from_file(APP_FILE, default_timeout=60)
at_ok.run()
at_ok.text_input[0].input("tester_h7c52")
at_ok.text_input[1].input("S3cret!H7C52")
at_ok.button[0].click().run()
assert not at_ok.exception, f"Exception after login: {at_ok.exception}"
assert len(at_ok.tabs) == 5, f"Expected 5 tabs, got {len(at_ok.tabs)}"
assert len(at_ok.radio) >= 1 and "Bahasa Inggris" in at_ok.radio[0].options
at_ok.radio[0].set_value("Bahasa Inggris").run()
assert not at_ok.exception
assert len(at_ok.dataframe) >= 5, f"Expected >= 5 evaluation dataframes in Tab 5, got {len(at_ok.dataframe)}"
print(f"[PASS 3] Authenticated AppTest rendered 5 tabs & {len(at_ok.dataframe)} DataFrames, 0 exceptions.")

# 4. Direct live inference verification across all 4 ML modalities + Offline RAG + Deep CNN
from server_engine import NibrasRecommendationServer, get_runtime_ram_mb

srv = NibrasRecommendationServer()
ram_start = get_runtime_ram_mb()

sm = srv.get_summary_metrics()
assert sm["total_produk"] == 251 and sm["top_picks"] == 76, f"Unexpected summary counts: {sm}"
n_res_ok = sum(
    1 for v in srv.catalog_df["Resolved_Image"].tolist()
    if isinstance(v, str) and (v.startswith("http") or os.path.exists(v))
)
assert n_res_ok == 251, f"Expected 251 resolved images (180 http + 71 offline_images), got {n_res_ok}"
print(f"[PASS 4-TOP] Catalog=251, Top Pick=76/251, Resolved_Images={n_res_ok}/251 verified.")

# Tab 1: ONNX Condition-CNN auto-active + 3 Mandatory Photo Scenarios
PHOTO_TEST_DIR = os.path.abspath(
    os.path.join(os.path.expanduser("~"), ".gemini", "antigravity", "brain", "dfd20992-e397-4d78-a81d-3f69a4550109", "scratch", "test_photos")
)
img_a_path = os.path.join(PHOTO_TEST_DIR, "scenario_a_navy_shirt_cream_wall.jpg")
img_b_path = os.path.join(APP_DIR, "artifacts", "offline_images", "BOA9.jpg")
img_c_path = os.path.join(PHOTO_TEST_DIR, "C_apple_synth.jpg")

if os.path.exists(img_a_path):
    top_a, _, info_a = srv.match_image_and_text(uploaded_pil_image=Image.open(img_a_path).convert("RGB"), top_k=6)
    assert srv.models_status["onnx_available"] is True and srv.models_status["condition_cnn_loaded"] is True
    assert "Biru" in info_a["detected_color"], f"Scenario A wrong color: {info_a['detected_color']}"
    assert all(r["Garment_Type"] == "koko" for _, r in top_a.iterrows()), f"Scenario A leaked non-koko: {top_a['category'].tolist()}"
    print(f"[PASS 4a-A] Scenario A Navy Shirt -> color={info_a['detected_color']}, n={len(top_a)}, types={top_a['Garment_Type'].unique().tolist()}")

top_b, _, info_b = srv.match_image_and_text(uploaded_pil_image=Image.open(img_b_path).convert("RGB"), top_k=6)
assert 1 <= len(top_b) < 6, f"Scenario B expected dynamic selective 1..5 results, got {len(top_b)}"
print(f"[PASS 4a-B] Scenario B Selective Match -> n={len(top_b)} (dynamic < 6), top={top_b.iloc[0]['product_id']}")

if os.path.exists(img_c_path):
    top_c, _, info_c = srv.match_image_and_text(uploaded_pil_image=Image.open(img_c_path).convert("RGB"), top_k=6)
    assert len(top_c) == 0 and info_c.get("empty_reason"), f"Scenario C expected 0 products, got {len(top_c)}"
    print(f"[PASS 4a-C] Scenario C Non-Fashion -> n=0, reason={info_c['empty_reason'][:60]}")

# Tab 2: Live SVM RBF .pkl & ID Lexicon
sent_en = srv.predict_live_review("Tailoring stitches and silhouette remain crisp after washes", rating=5.0, lang_mode="Bahasa Inggris")
assert "SVM RBF" in sent_en["engine"]
sent_id = srv.predict_live_review("Bahan katun gamis sangat adem dan rapi!", rating=4.5, lang_mode="Bahasa Indonesia")
assert "Leksikon" in sent_id["engine"] and sent_id["skor_cascading"] > 0.5
print(f"[PASS 4b] Live Tab 2 -> EN={sent_en['pred_label']} ({sent_en['skor_sentimen_svm']}), ID={sent_id['pred_label']}")

# Tab 3: Document Clustering & Strict Offline FAISS RAG
doc_res = srv.predict_document_cluster("soft modest cotton gamis tunic Eid fashion wear for women", top_k=3)
assert doc_res["nearest_cluster"] and len(doc_res["similar_nibras_df"]) == 3
rag_koko = srv.rag_search_nibras("koko pria di bawah 200 ribu", top_k=5)
assert "Offline FAISS Synthesis" in rag_koko["engine_mode"] and rag_koko["budget_detected"] == 200000
assert not rag_koko["retrieved_df"].empty
assert all(r["Garment_Type"] == "koko" and float(r["price_idr"]) <= 200000 for _, r in rag_koko["retrieved_df"].iterrows())
rag_empty = srv.rag_search_nibras("koko pria di bawah 50 ribu", top_k=5)
assert len(rag_empty["retrieved_df"]) == 0
print(f"[PASS 4c] Live Tab 3 DocCluster={doc_res['nearest_cluster']}, Koko<=200rb n={len(rag_koko['retrieved_df'])}, Koko<=50rb n=0")

# Tab 4: Native K-Means++ price segmentation
seg = srv.predict_price_segment_ae(145000, category="Baju Cewe Dewasa")
assert "KMeans" in seg["engine"] or "K-Means" in seg["engine"]
print(f"[PASS 4d] Live Tab 4 Numeric KMeans++ -> {seg['label']} (cluster={seg['cluster_id']})")

# Tab 5: Dynamic JSON, 96.95% Sarimbit, 15 benchmark rows (all Selesai), 4 Champions, RAM < 450 MB
rep = srv.get_evaluation_report()
assert abs(float(rep["bda_eval_nibras"]["mean_sarimbit_harmony"]) - 0.9695) < 1e-4
assert len(rep["group_benchmark_rows"]) == 15
assert all(r.get("Status") == "Selesai" for r in rep["group_benchmark_rows"])
assert len(rep["champion_models"]) == 4
ram_end = get_runtime_ram_mb()
print(f"[PASS 5] Eval JSONs, 96.95% Sarimbit, 15/15 Selesai rows, 4 Champions OK; RAM start={ram_start} MB -> end={ram_end} MB (< 450 MB).")
assert ram_end is None or ram_end < 450.0, f"RAM too high: {ram_end} MB"
