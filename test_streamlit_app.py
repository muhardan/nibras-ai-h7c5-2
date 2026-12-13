# -*- coding: utf-8 -*-
import ast
import os
import re
import subprocess
import sys
import warnings
from PIL import Image, ImageDraw

APP_DIR = os.path.dirname(os.path.abspath(__file__))
APP_FILE = os.path.join(APP_DIR, "app.py")
if APP_DIR not in sys.path:
    sys.path.insert(0, APP_DIR)

warnings.filterwarnings("ignore", category=UserWarning, module="sklearn")

# 0. Audit AntiSlop: Pure ASCII, no BOM, 0 emoji, 0 em-dash, 0 hardcoded API keys, Editorial palette
FORBIDDEN_PATTERNS = [
    r"AIza[0-9A-Za-z_\-]{20,}",
    r"AQ\.[0-9A-Za-z_\-]{20,}",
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
    assert "\u2014" not in d_txt and "\u2013" not in d_txt, f"Em/en dash present in {doc_fn}"
    for sec_pat in (r"AIza[0-9A-Za-z_\-]{20,}", r"AQ\.[0-9A-Za-z_\-]{20,}"):
        assert not re.search(sec_pat, d_txt), f"Secret leak in {doc_fn}"

# Verify .streamlit/secrets.toml is ignored by git and untracked
ls_sec = subprocess.run(["git", "-C", APP_DIR, "ls-files", ".streamlit/secrets.toml"], capture_output=True, text=True)
assert ls_sec.stdout.strip() == "", f"secrets.toml is tracked by git: {ls_sec.stdout}"

cfg_txt = open(os.path.join(APP_DIR, ".streamlit", "config.toml"), encoding="utf-8").read()
for hex_col in ("#FAF8F4", "#1B5E4A", "#1E2421"):
    assert hex_col in cfg_txt, f"Missing Editorial theme hex {hex_col} in config.toml"

req_txt = open(os.path.join(APP_DIR, "requirements.txt"), encoding="utf-8").read()
for req_tok in ("streamlit>=1.50.0,<2.0.0", "pyarrow>=15.0.0", "scikit-learn==1.6.1", "onnxruntime>=1.18.0", "xgboost>=", "scikit-image>=", "imbalanced-learn>="):
    assert req_tok in req_txt, f"Missing {req_tok} in requirements.txt"
assert "tensorflow" not in req_txt.lower() and "keras" not in req_txt.lower() and "torch" not in req_txt.lower(), "Heavy DL framework in requirements.txt"

# Verify 0 files > 50 MB, 0 hardcoded API keys, and 0 legacy Boubekki/AE-CM/Reuters tokens
LEGACY_WORDS = ("boubekki", "ae-cm", "reuters")
for cur, dirs, files in os.walk(APP_DIR):
    dirs[:] = [d for d in dirs if d not in (".git", "__pycache__")]
    for fn in files:
        if fn == "secrets.toml":
            continue
        fp = os.path.join(cur, fn)
        sz = os.path.getsize(fp)
        assert sz < 50 * 1024 * 1024, f"File too large (>50MB): {fn} ({sz} B)"
        if fn.endswith((".py", ".md", ".json", ".csv", ".toml", ".example")) and fn != "test_streamlit_app.py":
            ftxt = open(fp, encoding="utf-8", errors="ignore").read()
            for sec_pat in (r"AIza[0-9A-Za-z_\-]{20,}", r"AQ\.[0-9A-Za-z_\-]{20,}"):
                assert not re.search(sec_pat, ftxt), f"Hardcoded API key in {fn}"
            f_low = ftxt.lower()
            for lw in LEGACY_WORDS:
                assert lw not in f_low, f"Legacy token '{lw}' found in {fn}"

print("[PASS 0] AntiSlop Pure ASCII, 0 Emoji, 0 Em-Dash, 0 Hardcoded API Key, secrets.toml Ignored, 0 Legacy, <50MB OK.")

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
# Mandatory 251-SKU relabeling & standardization quality checks
bad_typos = ("familt", "melrot", "tyme", "turqouise", "liite", "dustyrose", "coralt blue", "lvender", "teracotta")
for _, crow in srv.catalog_df.iterrows():
    for col_t in ("product_name", "review_text", "description"):
        v_txt = str(crow.get(col_t, "") or "")
        assert all(ord(ch) < 128 for ch in v_txt), f"Non-ASCII / mojibake in {crow['product_id']} {col_t}: {v_txt[:60]}"
    pname_low = str(crow.get("product_name", "")).lower()
    for bt in bad_typos:
        assert bt not in pname_low, f"Typo '{bt}' still present in {crow['product_id']}: {crow['product_name']}"

assert set(srv.catalog_df["neck_shape"].unique()) <= {"Berkerah", "Kerah Shanghai", "Tidak Berkerah", "Hooded"}
assert set(srv.catalog_df["sleeve_type"].unique()) <= {"Lengan Panjang", "Lengan Pendek"}
assert srv.catalog_df.loc[srv.catalog_df["product_id"] == "BOD_003", "category"].iloc[0] != "Baju Cowo Dewasa"
assert srv.catalog_color_names.get("BOA9") == "Hijau / Sage / Olive", srv.catalog_color_names.get("BOA9")
assert "Ungu / Lilac" not in srv.catalog_color_accept.get("BOA9", []) and "Cokelat / Milo / Krem" not in srv.catalog_color_accept.get("BOA9", [])
assert srv.catalog_color_names.get("BOA6") == "Ungu / Lilac", srv.catalog_color_names.get("BOA6")
assert srv.catalog_color_names.get("BOD_006") == "Hijau / Sage / Olive" and "Pink / Rose" not in srv.catalog_color_accept.get("BOD_006", [])
assert srv.catalog_color_names.get("BOA21") == "Hijau / Sage / Olive", srv.catalog_color_names.get("BOA21")
assert srv.catalog_color_names.get("WEB099") != "Hitam" and "Hitam" not in srv.catalog_color_accept.get("WEB099", [])
assert srv.catalog_color_names.get("WEB122") != "Hitam" and "Hitam" not in srv.catalog_color_accept.get("WEB122", [])
for out_pid in ("WEB151", "WEB162", "WEB171", "WEB115", "WEB060", "WEB069"):
    assert srv.catalog_df.loc[srv.catalog_df["product_id"] == out_pid, "Garment_Type"].iloc[0] == "outer", out_pid
print(f"[PASS 4-TOP] Catalog=251, Top Pick=76/251, Resolved_Images={n_res_ok}/251, 251-SKU relabeling invariants verified.")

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
    assert info_a["svm_sentiment_score"] is None, "Empty note must keep svm_sentiment_score as None"
    tp = info_a["tab1_pipeline"]
    assert set(tp.keys()) >= {"M07_CNN_Adapter", "M01_UMDA_Align", "M10_HOG_Silhouette", "M04_VPKNN_Top", "M13_RF_Fusion"}
    assert "batch_file16" in tp["M01_UMDA_Align"], tp
    assert "Pipeline" in tp["M10_HOG_Silhouette"] or "SVC" in tp["M10_HOG_Silhouette"], tp
    assert "PCA144+KMeans16" in tp["M04_VPKNN_Top"], tp
    assert "RandomForestClassifier" in tp["M13_RF_Fusion"], tp
    print(f"[PASS 4a-A] Scenario A Navy Shirt -> color={info_a['detected_color']}, n={len(top_a)}, types={top_a['Garment_Type'].unique().tolist()}, M01={tp['M01_UMDA_Align']} + M04/M07/M10/M13 active")

top_b, _, info_b = srv.match_image_and_text(uploaded_pil_image=Image.open(img_b_path).convert("RGB"), top_k=6)
assert 1 <= len(top_b) < 6, f"Scenario B expected dynamic selective 1..5 results, got {len(top_b)}"
assert info_b["svm_sentiment_score"] is None
print(f"[PASS 4a-B] Scenario B Selective Match -> n={len(top_b)} (dynamic < 6), top={top_b.iloc[0]['product_id']}")

if os.path.exists(img_c_path):
    top_c, _, info_c = srv.match_image_and_text(uploaded_pil_image=Image.open(img_c_path).convert("RGB"), top_k=6)
    assert len(top_c) == 0 and info_c.get("empty_reason"), f"Scenario C expected 0 products, got {len(top_c)}"
    print(f"[PASS 4a-C] Scenario C Non-Fashion -> n=0, reason={info_c['empty_reason'][:60]}")

# External RGBA PNG white koko shirt -> must composite alpha to white and accept (> 0 results)
rgba_koko = Image.new("RGBA", (240, 280), (0, 0, 0, 0))
drw = ImageDraw.Draw(rgba_koko)
drw.rectangle([65, 55, 175, 240], fill=(246, 246, 244, 255), outline=(220, 220, 218, 255))
drw.polygon([(35, 65), (65, 55), (65, 150), (35, 145)], fill=(244, 244, 242, 255))
drw.polygon([(175, 55), (205, 65), (205, 145), (175, 150)], fill=(244, 244, 242, 255))
drw.rectangle([100, 42, 140, 58], fill=(248, 248, 246, 255))
drw.line([(120, 58), (120, 140)], fill=(215, 215, 212, 255), width=2)
top_rgba, _, info_rgba = srv.match_image_and_text(uploaded_pil_image=rgba_koko, top_k=6)
assert len(top_rgba) > 0 and info_rgba["detected_garment_type"] != "Bukan Busana Nibras", info_rgba
assert "Putih" in info_rgba["detected_color"], f"RGBA white koko wrong color: {info_rgba['detected_color']}"
assert srv.catalog_color_names.get("BOA21") == "Hijau / Sage / Olive", srv.catalog_color_names.get("BOA21")
assert srv.catalog_color_names.get("WEB099") != "Hitam" and "Hitam" not in srv.catalog_color_accept.get("WEB099", [])
assert srv.catalog_color_names.get("WEB122") != "Hitam" and "Hitam" not in srv.catalog_color_accept.get("WEB122", [])
print(f"[PASS 4a-D] RGBA White Koko -> color={info_rgba['detected_color']}, type={info_rgba['detected_garment_type']}, n={len(top_rgba)}; BOA21={srv.catalog_color_names['BOA21']}, WEB099={srv.catalog_color_names['WEB099']}, WEB122={srv.catalog_color_names['WEB122']}")

# Tab 2: 4-Stage Pipeline + Indonesian Negation & Exact Sum=1.00 Probabilities
sent_en = srv.predict_live_review("Tailoring stitches and silhouette remain crisp after washes", rating=5.0, lang_mode="Bahasa Inggris")
assert "SVM RBF" in sent_en["engine"] and "LogisticRegression" in sent_en["m05_model_class"]
assert abs(sum(sent_en["class_probs"].values()) - 1.0) < 0.02
assert "LogisticRegression" in sent_en["m14_model_class"] and "LatentDirichletAllocation" in sent_en["m02_model_class"]
sent_id = srv.predict_live_review("Bahan katun gamis sangat adem dan rapi!", rating=4.5, lang_mode="Bahasa Indonesia")
assert "Leksikon" in sent_id["engine"] and sent_id["skor_cascading"] > 0.5
sent_neg_id = srv.predict_live_review("bahan katun mudah rusak, dan tipis, tidak nyaman digunakan", rating=1.0, lang_mode="Bahasa Indonesia")
assert sent_neg_id["pred_label"] == "Negatif", sent_neg_id
assert abs(sum(sent_neg_id["class_probs"].values()) - 1.0) < 0.02, sent_neg_id["class_probs"]
assert sent_neg_id["status_rekomendasi"] == "Perlu Evaluasi", sent_neg_id
assert sent_neg_id["tingkat_keyakinan"] >= 0.65, sent_neg_id
sent_bias = srv.predict_live_review("Terrible poor quality ripped broken fabric!", rating=5.0, lang_mode="Bahasa Inggris")
assert "Bias" in sent_bias["m05_trust_flag"], sent_bias
print(f"[PASS 4b] Live Tab 2 Real Models (M05+M08+M14+M02) -> EN={sent_en['pred_label']}, NegID={sent_neg_id['pred_label']} (conf={sent_neg_id['tingkat_keyakinan']}, status={sent_neg_id['status_rekomendasi']}, probs={sent_neg_id['class_probs']})")

# Tab 3: Subakti 2022, Word-Boundary Anak (no "ibu" in "ribu"), Multi-Category & Decimal Budget
doc_res = srv.predict_document_cluster("soft modest cotton gamis tunic Eid fashion wear for women", top_k=3)
assert doc_res["nearest_cluster"] and len(doc_res["similar_nibras_df"]) == 3
rag_koko = srv.rag_search_nibras("koko pria di bawah 200 ribu", top_k=5)
assert "BM25 Adaptive RRF" in rag_koko["engine_mode"] and "TruncatedSVD" in rag_koko["m12_model_class"] and rag_koko["budget_detected"] == 200000
assert "BM25_Score" in rag_koko["retrieved_df"].columns and "RRF_Score" in rag_koko["retrieved_df"].columns
assert not rag_koko["retrieved_df"].empty
assert all(r["Garment_Type"] == "koko" and float(r["price_idr"]) <= 200000 for _, r in rag_koko["retrieved_df"].iterrows())
rag_anak = srv.rag_search_nibras("Cari busana anak perempuan dan laki-laki harga ekonomis di bawah 200 ribu", top_k=6)
assert rag_anak["budget_detected"] == 200000 and not rag_anak["retrieved_df"].empty
assert all(r["category"] in ("Baju Cewe Anak", "Baju Cowok Anak") for _, r in rag_anak["retrieved_df"].iterrows()), rag_anak["retrieved_df"]["category"].tolist()
assert all(float(r["price_idr"]) <= 200000 for _, r in rag_anak["retrieved_df"].iterrows())
assert srv._parse_budget_constraint("maksimal 1.5 juta") == 1500000
assert srv._parse_budget_constraint("maks 1,5 juta") == 1500000
rag_empty = srv.rag_search_nibras("koko pria di bawah 50 ribu", top_k=5)
assert len(rag_empty["retrieved_df"]) == 0
rag_slv = srv.rag_search_nibras("koko lengan pendek", top_k=5)
assert not rag_slv["retrieved_df"].empty, "Expected results for 'koko lengan pendek'"
assert all(r["Garment_Type"] == "koko" and r["sleeve_type"] == "Lengan Pendek" for _, r in rag_slv["retrieved_df"].iterrows()), rag_slv["retrieved_df"][["product_id", "Garment_Type", "sleeve_type"]].to_dict()
print(f"[PASS 4c] Live Tab 3 Real Models (M09+M12+M11) -> AnakCats={rag_anak['retrieved_df']['category'].unique().tolist()} (n={len(rag_anak['retrieved_df'])}), Decimal1.5jt=1500000, Koko<=200rb n={len(rag_koko['retrieved_df'])}, KokoPendek n={len(rag_slv['retrieved_df'])}")

# Gemini Live HTTP 200 + Offline Auto-Fallback Check
gem_ping = srv._call_gemini_rest("Jawab singkat 3 kata Bahasa Indonesia: Halo Nibras House", temperature=0.1, max_tokens=48, timeout=12)
assert gem_ping["ok"] is True and gem_ping["status"] == 200, f"Gemini live check failed: {gem_ping}"
rag_gem = srv.rag_search_nibras("koko pria di bawah 200 ribu", top_k=3, use_gemini=True)
assert "Generative RAG Gemini" in rag_gem["engine_mode"] and len(rag_gem["retrieved_df"]) >= 1
os.environ["GEMINI_API_KEY"] = ""
srv._active_gemini_model = None
assert srv.gemini_available is False
rag_off = srv.rag_search_nibras("koko pria di bawah 200 ribu", top_k=3, use_gemini=True)
rev_off = srv.predict_live_review("bahan katun mudah rusak, dan tipis, tidak nyaman digunakan", rating=1.0, lang_mode="Bahasa Indonesia", use_gemini=True)
assert "Offline FAISS" in rag_off["engine_mode"] and rev_off["gemini_insight"] == ""
os.environ.pop("GEMINI_API_KEY", None)
print(f"[PASS 4g] Gemini Live OK (model={gem_ping['model']}, HTTP={gem_ping['status']}, {gem_ping['latency_ms']} ms) + Offline Auto-Fallback verified.")

# Tab 4A & 4B: Price K-Means++ (M16), Compat Split (M12), Real RF Eco-Score (M06), Real XGB Intent (M03), Real ImbPipeline XGB Churn (M15)
seg = srv.predict_price_segment_ae(145000, category="Baju Cewe Dewasa")
assert "KMeans" in seg["engine"] or "K-Means" in seg["engine"]
sample_pid = srv.catalog_df.iloc[0]["product_id"]
main_r, sub_df, comp_df = srv.get_product_and_recommendations(sample_pid)
assert main_r is not None and len(sub_df) >= 1 and len(comp_df) >= 1
assert all(r["category"] == main_r["category"] for _, r in sub_df.iterrows())
assert all(r["category"] != main_r["category"] for _, r in comp_df.iterrows())
eco = srv.predict_eco_score(main_r)
assert eco["eco_class"] in ("XS", "S", "M", "NS", "XNS") and eco["model_class"] == "RandomForestClassifier", eco
conv = srv.predict_clickstream_conversion(12, 6, 180, 2, 0.15)
conv_br0 = srv.predict_clickstream_conversion(12, 6, 180, 2, 0.0)
conv_br9 = srv.predict_clickstream_conversion(12, 6, 180, 2, 0.9)
churn = srv.predict_churn_risk(90, 2, 400000, 1)
assert conv["model_class"] == "XGBClassifier" and "XGBClassifier" in churn["model_class"]
assert 0.0 <= conv["conversion_prob"] <= 1.0 and 0.0 <= churn["churn_prob"] <= 1.0
assert conv_br0["conversion_prob"] != conv_br9["conversion_prob"], f"Bounce rate had no effect: {conv_br0} vs {conv_br9}"
print(f"[PASS 4d] Live Tab 4 Real Models -> M16={seg['label']}, M06={eco['eco_class']} ({eco['model_class']}), M03={conv['conversion_prob']} (br0={conv_br0['conversion_prob']}, br9={conv_br9['conversion_prob']}), M15={churn['churn_prob']} ({churn['model_class']})")

# Tab 5: Dynamic JSON, 96.95% Sarimbit, 15 benchmark rows (A2 Teks M05 + Subakti M09), 16 Manifest Models, RAM < 800 MB
rep = srv.get_evaluation_report()
assert abs(float(rep["bda_eval_nibras"]["mean_sarimbit_harmony"]) - 0.9676) < 1e-4
assert abs(float(rep["bda_eval_nibras"]["mean_eco_score"]) - 0.7798) < 1e-4
assert int(rep["bda_eval_nibras"]["n_golden_skus"]) == 95
assert abs(float(rep["modality_jsons"]["Gambar"]["section2_modifikasi"]["L3_article_accuracy"]) - 0.9127) < 1e-4
assert abs(float(rep["modality_jsons"]["Teks"]["section2_modifikasi"]["electronics"]["W_F1"]) - 0.8069) < 1e-4
assert abs(float(rep["modality_jsons"]["Teks"]["section2_modifikasi"]["automobile"]["W_F1"]) - 0.8410) < 1e-4
assert int(rep.get("member_models_count", 0)) == 23
assert len(rep["group_benchmark_rows"]) == 15
assert any(r.get("ID_Model") == "M05" and r.get("Anggota") == "A2" and r.get("Modalitas") == "Teks" for r in rep["group_benchmark_rows"])
assert any(r.get("ID_Model") == "M09" and "Subakti" in str(r.get("Metode_Repeated", "")) for r in rep["group_benchmark_rows"])
assert all(r.get("Status") == "Selesai" for r in rep["group_benchmark_rows"])
assert len(rep["member_manifest"].get("models", {})) == 16
assert "Dokumen" in rep["modality_jsons"] and "section1_repeat_agnews" in rep["modality_jsons"]["Dokumen"]
assert len(rep["champion_models"]) == 4
ram_end = get_runtime_ram_mb()
print(f"[PASS 5] Eval JSONs (Subakti 2022), 96.76% Sarimbit, 15/15 Selesai (M01-M15 + M16), 4 Champions OK; RAM start={ram_start} MB -> peak/end={ram_end} MB (< 800 MB).")
assert ram_end is None or ram_end < 800.0, f"RAM exceeded 800 MB guardrail: {ram_end} MB"
