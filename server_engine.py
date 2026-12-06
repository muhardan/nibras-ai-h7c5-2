# -*- coding: utf-8 -*-
import gc
import json
import os
import pickle
import re
import tempfile
import time
import xml.etree.ElementTree as ET
import zipfile

import numpy as np
import pandas as pd
from PIL import Image, ImageOps

try:
    import joblib
    JOBLIB_AVAILABLE = True
except Exception:
    JOBLIB_AVAILABLE = False

try:
    import psutil
    PSUTIL_AVAILABLE = True
except Exception:
    PSUTIL_AVAILABLE = False

try:
    from sklearn.decomposition import TruncatedSVD
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity
    from sklearn.preprocessing import normalize
    SKLEARN_AVAILABLE = True
except Exception:
    SKLEARN_AVAILABLE = False

try:
    import faiss
    FAISS_AVAILABLE = True
except Exception:
    FAISS_AVAILABLE = False


def get_runtime_ram_mb():
    """Mengukur penggunaan RSS memori proses Python saat ini dalam MB (anti-OOM < 1024 MB)."""
    if PSUTIL_AVAILABLE:
        try:
            proc = psutil.Process(os.getpid())
            return round(proc.memory_info().rss / (1024.0 * 1024.0), 1)
        except Exception:
            pass
    if os.path.exists("/proc/self/status"):
        try:
            with open("/proc/self/status", "r", encoding="utf-8") as f:
                for line in f:
                    if line.startswith("VmRSS:"):
                        kb = float(line.split()[1])
                        return round(kb / 1024.0, 1)
        except Exception:
            pass
    return None


def _safe_load_pkl(path):
    if JOBLIB_AVAILABLE:
        try:
            return joblib.load(path)
        except Exception:
            pass
    with open(path, "rb") as fp:
        return pickle.load(fp)


class NibrasRecommendationServer:
    """
    Unified Lazy-Loading Inference & Offline FAISS RAG Server - Kelompok 2 H7C.5-2 (UINSA)
    Dirancang untuk Streamlit Community Cloud Private App (< 1 GB RAM) melalui:
      1. Zero impor TensorFlow saat startup modul.
      2. Lazy loading artefak per tab disertai gc.collect().
      3. Pembacaan metrik dinamis dari Analytical_Store/ & artifacts/ (zero hardcode).
    """

    SARIMBIT_PARTNERS = {
        "Baju Cewe Dewasa": ["Baju Cowo Dewasa", "Baju Cewe Anak"],
        "Baju Cowo Dewasa": ["Baju Cewe Dewasa", "Baju Cowok Anak"],
        "Baju Cewe Anak": ["Baju Cewe Dewasa", "Baju Cowok Anak"],
        "Baju Cowok Anak": ["Baju Cowo Dewasa", "Baju Cewe Anak"],
    }

    def __init__(self, drive_root="/content/drive/MyDrive"):
        self.drive_root = drive_root
        self.here = os.path.dirname(os.path.abspath(__file__))
        self.parent_dir = os.path.abspath(os.path.join(self.here, ".."))
        self.extracted_img_dir = os.path.join(tempfile.gettempdir(), "nibras_extracted_imgs_h7c52")
        os.makedirs(self.extracted_img_dir, exist_ok=True)

        self.artifact_dirs = self._resolve_artifact_dirs()
        self.artifact_dir = self.artifact_dirs[0] if self.artifact_dirs else self.here

        self.models_status = {
            "condition_cnn_file": bool(self._find_artifact("model_id10_condition_cnn_modified.keras")),
            "condition_cnn_loaded": False,
            "svm_rbf": bool(self._find_artifact("model_id11_svm_rbf.pkl")),
            "doc_aecm": bool(self._find_artifact("model_id12_doc_tfidf_faiss.pkl")),
            "nibras_price_kmeans": bool(self._find_artifact("nibras_price_kmeans.pkl")),
            "faiss_rag": False,
            "tf_available": None,
        }

        self._svm_bundle = None
        self._nibras_price_bundle = None
        self._doc_aecm_bundle = None
        self._cond_hierarchy = None
        self._vgg_classes = ["Accessories", "Apparel", "Footwear", "Personal Care"]
        self._cond_cnn_model = None
        self._cond_cnn_dual_model = None
        self._vis_embeddings = None
        self._amazon_cluster_counts = None

        self.rag_corpus = []
        self.rag_vectorizer = None
        self.rag_svd = None
        self.rag_embeddings = None
        self.rag_faiss_index = None
        self.rag_backend_name = "Belum Dimuat (Lazy)"

        # Muat hanya JSON evaluasi ringan & katalog produk utama saat startup
        self.bda_eval_nibras = self._load_json_artifact("bda_eval_nibras.json")
        self.unified_group_metrics = self._load_json_artifact("unified_group_metrics.json")
        self.group_benchmark_rows = self._load_group_benchmark_rows()
        self.champion_models = self._load_champion_models()
        self.modality_jsons = self._scan_modality_jsons()

        self.pid_to_image_path, self.name_to_image_path = self._load_bundled_offline_images()
        if len(self.pid_to_image_path) < 71:
            ex_pids, ex_names = self._extract_images_from_excel(
                self._find_artifact("dataset offline (1).xlsx") or self._find_artifact("dataset_offline.xlsx")
            )
            for k, v in ex_pids.items():
                self.pid_to_image_path.setdefault(k, v)
            for k, v in ex_names.items():
                self.name_to_image_path.setdefault(k, v)

        self.catalog_df = self._load_catalog()
        self.catalog_color_names = {}
        self.catalog_color_vecs = {}
        self._load_precomputed_hsv()
        gc.collect()

    @staticmethod
    def _norm_key(val):
        return re.sub(r"[^a-z0-9]", "", str(val or "").lower())

    def _resolve_artifact_dirs(self):
        candidates = [
            os.path.join(self.here, "artifacts"),
            os.path.join(self.parent_dir, "Analytical_Store"),
            os.path.join(self.here, "Analytical_Store"),
            os.path.join(self.drive_root, "BDA_FINAL", "16_Integrasi_RAG_PySpark_Streamlit", "streamlit_app", "artifacts"),
            os.path.join(self.drive_root, "BDA_FINAL", "16_Integrasi_RAG_PySpark_Streamlit", "Analytical_Store"),
            self.here,
        ]
        return [d for d in candidates if os.path.isdir(d)]

    def _find_artifact(self, filename):
        for d in self.artifact_dirs:
            cand = os.path.join(d, filename)
            if os.path.exists(cand):
                return cand
        return None

    def _load_json_artifact(self, filename):
        p = self._find_artifact(filename)
        if not p:
            return None
        try:
            with open(p, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return None

    def _load_group_benchmark_rows(self):
        rows = []
        if isinstance(self.unified_group_metrics, dict):
            raw_rows = self.unified_group_metrics.get("df_group_benchmark")
            if isinstance(raw_rows, list):
                rows = [dict(r) for r in raw_rows if isinstance(r, dict)]
        if not rows:
            csv_p = self._find_artifact("group_benchmark_summary.csv")
            if csv_p:
                try:
                    df_b = pd.read_csv(csv_p, dtype={"NIM": str})
                    rows = df_b.fillna("-").to_dict(orient="records")
                except Exception:
                    rows = []
        for r in rows:
            if "NIM" in r and r["NIM"] not in (None, "", "-"):
                s_nim = re.sub(r"\D", "", str(r["NIM"]))
                if s_nim:
                    r["NIM"] = s_nim.zfill(11)
        return rows

    def _load_champion_models(self):
        if isinstance(self.unified_group_metrics, dict):
            cm = self.unified_group_metrics.get("champion_models")
            if isinstance(cm, dict) and cm:
                return cm
        return {}

    def _scan_modality_jsons(self):
        out = {}
        mod_specs = [
            ("Teks", ("eval_teks_rintyarna2019.json",)),
            ("Gambar", ("eval_gambar_kolisnik2021.json",)),
            ("Dokumen", ("eval_dokumen_boubekki2021.json",)),
        ]
        uni_a3 = {}
        if isinstance(self.unified_group_metrics, dict):
            uni_a3 = self.unified_group_metrics.get("a3_evaluated_modalities") or {}
        for mod, fnames in mod_specs:
            d = None
            for fn in fnames:
                d = self._load_json_artifact(fn)
                if d:
                    break
                if fn in uni_a3 and isinstance(uni_a3[fn], dict):
                    d = uni_a3[fn]
                    break
                cand = os.path.join(self.drive_root, "BDA_FINAL", "Muhammad Ramadhan", mod, "1_Hasil_Notebook", fn)
                if os.path.exists(cand):
                    try:
                        with open(cand, "r", encoding="utf-8") as f:
                            d = json.load(f)
                        break
                    except Exception:
                        d = None
            if d:
                out[mod] = d
        return out

    def _load_bundled_offline_images(self):
        pid_map, name_map = {}, {}
        search_dirs = [os.path.join(d, "offline_images") for d in self.artifact_dirs] + [
            os.path.join(self.parent_dir, "..", "Muhammad_Ramadhan", "Gambar", "3_Data_Crawling", "images")
        ]
        for sdir in search_dirs:
            if not os.path.isdir(sdir):
                continue
            for fn in sorted(os.listdir(sdir)):
                if not fn.lower().endswith((".jpg", ".jpeg", ".png", ".webp")):
                    continue
                fp = os.path.join(sdir, fn)
                stem = os.path.splitext(fn)[0]
                nk = self._norm_key(stem)
                if nk:
                    pid_map.setdefault(nk, fp)
                    name_map.setdefault(nk, fp)
        return pid_map, name_map

    def _extract_images_from_excel(self, xlsx_path):
        pid_map, name_map = {}, {}
        if not xlsx_path or not os.path.exists(xlsx_path):
            return pid_map, name_map
        try:
            with zipfile.ZipFile(xlsx_path, "r") as zf:
                names = set(zf.namelist())
                media = sorted(n for n in names if n.startswith("xl/media/"))
                if not media:
                    return pid_map, name_map
                for m in media:
                    out_p = os.path.join(self.extracted_img_dir, os.path.basename(m))
                    if not os.path.exists(out_p):
                        with open(out_p, "wb") as fp:
                            fp.write(zf.read(m))
                rels_xml = next((n for n in names if n.startswith("xl/drawings/_rels/") and n.endswith(".rels")), None)
                draw_xml = next((n for n in names if n.startswith("xl/drawings/drawing") and n.endswith(".xml")), None)
                sheet_xml = "xl/worksheets/sheet1.xml"
                if rels_xml and draw_xml and sheet_xml in names:
                    rid_target = {}
                    rt_rels = ET.fromstring(zf.read(rels_xml))
                    for rel in rt_rels:
                        rid = rel.attrib.get("Id", "")
                        tgt = os.path.basename(rel.attrib.get("Target", ""))
                        if rid and tgt:
                            rid_target[rid] = os.path.join(self.extracted_img_dir, tgt)
                    row_to_file = {}
                    rt_draw = ET.fromstring(zf.read(draw_xml))
                    for anc in rt_draw:
                        fr = anc.find("{http://schemas.openxmlformats.org/drawingml/2006/spreadsheetDrawing}from")
                        pic = anc.find(".//{http://schemas.openxmlformats.org/drawingml/2006/main}blip")
                        if fr is not None and pic is not None:
                            r_el = fr.find("{http://schemas.openxmlformats.org/drawingml/2006/spreadsheetDrawing}row")
                            rid = pic.attrib.get("{http://schemas.openxmlformats.org/officeDocument/2006/relationships}embed", "")
                            if r_el is not None and rid in rid_target:
                                row_to_file[int(r_el.text) + 1] = rid_target[rid]
                    ns_m = {"m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
                    sst = []
                    if "xl/sharedStrings.xml" in names:
                        rt_ss = ET.fromstring(zf.read("xl/sharedStrings.xml"))
                        for si in rt_ss.findall("m:si", ns_m):
                            sst.append("".join(t.text or "" for t in si.findall(".//m:t", ns_m)))
                    rt_sh = ET.fromstring(zf.read(sheet_xml))
                    for row_el in rt_sh.findall(".//m:sheetData/m:row", ns_m):
                        r_num = int(row_el.attrib.get("r", 0))
                        if r_num not in row_to_file:
                            continue
                        vals = {}
                        for c_el in row_el.findall("m:c", ns_m):
                            ref = c_el.attrib.get("r", "")
                            col = re.sub(r"\d+", "", ref)
                            tp = c_el.attrib.get("t", "")
                            v_el = c_el.find("m:v", ns_m)
                            if v_el is not None and v_el.text is not None:
                                vals[col] = sst[int(v_el.text)] if tp == "s" and int(v_el.text) < len(sst) else v_el.text
                        pid = self._norm_key(vals.get("A", ""))
                        pnm = self._norm_key(vals.get("B", ""))
                        if pid:
                            pid_map[pid] = row_to_file[r_num]
                        if pnm:
                            name_map[pnm] = row_to_file[r_num]
        except Exception:
            pass
        return pid_map, name_map

    def _load_catalog(self):
        pq_path = self._find_artifact("nibras_unified.parquet")
        csv_path = self._find_artifact("nibras_recommendations_output.csv")
        if csv_path:
            df = pd.read_csv(csv_path)
        elif pq_path:
            df = pd.read_parquet(pq_path)
        else:
            raise FileNotFoundError("Katalog Nibras (nibras_recommendations_output.csv / nibras_unified.parquet) tidak ditemukan.")

        for col, default in [
            ("product_id", ""), ("product_name", "Produk Nibras"), ("category", "Baju Cewe Dewasa"),
            ("neck_shape", "-"), ("sleeve_type", "-"), ("review_text", "-"), ("description", ""),
            ("image_url", ""), ("source_url", ""), ("Pred_Visual_Class", "Apparel"),
            ("Pred_Visual_L1", "Apparel"), ("Pred_Visual_L2", "Topwear"), ("Pred_Visual_L3", "Kurtas"),
            ("Status_Rekomendasi", "Rekomendasi Standar"), ("Segmen_Harga_Nibras", "Standar"),
            ("Similar_Product_Recommendation", ""), ("Mix_and_Match_Recommendation", ""),
        ]:
            if col not in df.columns:
                df[col] = default

        for num_col, default in [
            ("price_idr", 0.0), ("rating", 4.7), ("Skor_Sentimen_SVM", 0.75),
            ("Skor_Cascading", 0.75), ("Skor_Multimodal", 0.75),
            ("Cosine_Similarity_Score", 0.70), ("Harmony_Score_Sarimbit", 0.75),
        ]:
            df[num_col] = pd.to_numeric(df.get(num_col, default), errors="coerce").fillna(default)

        if "Sumber_Katalog" not in df.columns:
            src_col = df.get("source_type", pd.Series(["Nibras House"] * len(df)))
            df["Sumber_Katalog"] = np.where(
                src_col.astype(str).str.lower().str.contains("online"),
                "Online Crawling (Nibras Official)",
                "Gerai Offline (Nibras House Surabaya)",
            )

        def fmt_harga(v):
            if pd.isna(v) or float(v) <= 0 or int(v) == 99999:
                return "Cek Harga di Katalog Web"
            return f"Rp {int(v):,}".replace(",", ".")

        df["Harga_Display"] = df["price_idr"].apply(fmt_harga)
        df["Segmen_Harga_AE_Live"] = df.apply(
            lambda r: self.predict_price_segment_ae(r["price_idr"], r.get("category"))["label"], axis=1
        )
        df["Resolved_Image"] = df.apply(self._find_best_image_for_row, axis=1)
        return df.reset_index(drop=True)

    def _find_best_image_for_row(self, row):
        npid = self._norm_key(row.get("product_id", ""))
        nnm = self._norm_key(row.get("product_name", ""))
        fstem = self._norm_key(os.path.splitext(os.path.basename(str(row.get("image_file", "") or "")))[0])
        for k in (npid, fstem, nnm):
            if k and k in self.pid_to_image_path and os.path.exists(self.pid_to_image_path[k]):
                return self.pid_to_image_path[k]
        if nnm and nnm in self.name_to_image_path and os.path.exists(self.name_to_image_path[nnm]):
            return self.name_to_image_path[nnm]
        url = str(row.get("image_url", "")).strip()
        if url.startswith("http://") or url.startswith("https://"):
            return url
        return None

    def resolve_product_image(self, row):
        v = row.get("Resolved_Image")
        if isinstance(v, str) and v.strip() and v.strip().lower() != "nan":
            return v
        return self._find_best_image_for_row(row)

    @staticmethod
    def _hsv_vec_to_color_name(vec):
        h, s, v = float(vec[0]), float(vec[1]), float(vec[2])
        if s < 0.14:
            if v > 0.82:
                return "Putih / Broken White"
            if v > 0.35:
                return "Abu-abu Netral"
            return "Hitam / Gelap"
        deg = (h % 1.0) * 360.0
        if deg < 18 or deg >= 340:
            return "Merah / Maroon"
        if deg < 42:
            return "Terracotta / Cokelat Hangat"
        if deg < 70:
            return "Krem / Gold / Kuning"
        if deg < 165:
            return "Hijau / Sage / Olive"
        if deg < 255:
            return "Biru / Navy / Denim"
        return "Ungu / Lavender / Plum"

    def _load_precomputed_hsv(self):
        p = self._find_artifact("curated_nibras_hsv_dom.npy")
        if not p:
            return
        try:
            hsv = np.load(p)
            if len(hsv) == len(self.catalog_df):
                for idx, row in self.catalog_df.iterrows():
                    pid = row["product_id"]
                    v = np.asarray(hsv[idx], dtype=np.float32)
                    nrm = float(np.linalg.norm(v))
                    self.catalog_color_vecs[pid] = (v / nrm) if nrm > 1e-8 else v
                    self.catalog_color_names[pid] = self._hsv_vec_to_color_name(v)
        except Exception:
            pass

    @staticmethod
    def extract_foreground_color_features(pil_img):
        img = ImageOps.exif_transpose(pil_img).convert("RGB")
        w, h = img.size
        crop = img.crop((int(w * 0.18), int(h * 0.18), int(w * 0.82), int(h * 0.88))).resize((64, 64))
        hsv_img = np.asarray(crop.convert("HSV"), dtype=np.float32) / 255.0
        med_hsv = np.median(hsv_img.reshape(-1, 3), axis=0).astype(np.float32)
        nrm = float(np.linalg.norm(med_hsv))
        vec = (med_hsv / nrm) if nrm > 1e-8 else med_hsv
        cname = NibrasRecommendationServer._hsv_vec_to_color_name(med_hsv)
        return vec, cname, cname.lower().split("/")

    # ------------------------------------------------------------------
    # LAZY LOADERS PER TAB + gc.collect()
    # ------------------------------------------------------------------
    def _get_svm_bundle(self):
        if self._svm_bundle is None:
            p = self._find_artifact("model_id11_svm_rbf.pkl")
            if p:
                self._svm_bundle = _safe_load_pkl(p)
                gc.collect()
        return self._svm_bundle

    def _get_nibras_price_bundle(self):
        if self._nibras_price_bundle is None:
            p = self._find_artifact("nibras_price_kmeans.pkl")
            if p:
                self._nibras_price_bundle = _safe_load_pkl(p)
                gc.collect()
        return self._nibras_price_bundle

    def _get_doc_aecm_bundle(self):
        if self._doc_aecm_bundle is None:
            p = self._find_artifact("model_id12_doc_tfidf_faiss.pkl")
            if p:
                self._doc_aecm_bundle = _safe_load_pkl(p)
                gc.collect()
        return self._doc_aecm_bundle

    def _get_vis_embeddings(self):
        if self._vis_embeddings is None:
            p = self._find_artifact("curated_nibras_vis_emb.npy")
            if p:
                arr = np.load(p).astype(np.float32)
                norms = np.linalg.norm(arr, axis=1, keepdims=True)
                self._vis_embeddings = arr / np.clip(norms, 1e-8, None)
                gc.collect()
        return self._vis_embeddings

    def _get_hierarchy_meta(self):
        if self._cond_hierarchy is None:
            p = self._find_artifact("model_id10_hierarchy.pkl")
            if p:
                try:
                    self._cond_hierarchy = _safe_load_pkl(p)
                except Exception:
                    self._cond_hierarchy = {}
            else:
                self._cond_hierarchy = {}
        return self._cond_hierarchy

    def _lazy_load_condition_cnn(self):
        if self._cond_cnn_model is not None:
            return self._cond_cnn_model
        ram_now = get_runtime_ram_mb()
        if ram_now is not None and ram_now > 620.0:
            self.models_status["tf_available"] = False
            return None
        cond_path = self._find_artifact("model_id10_condition_cnn_modified.keras")
        if not cond_path:
            return None
        try:
            import tensorflow as tf

            self.models_status["tf_available"] = True

            class CPWMLayer(tf.keras.layers.Layer):
                def __init__(self, n_parent, n_child, norm_mode="softmax", **kwargs):
                    super().__init__(**kwargs)
                    self.n_parent = int(n_parent)
                    self.n_child = int(n_child)
                    self.norm_mode = str(norm_mode)

                def build(self, input_shape):
                    self.raw_cpwm = self.add_weight(
                        name="raw_cpwm", shape=(self.n_parent, self.n_child),
                        initializer="zeros", trainable=True, dtype=tf.float32,
                    )

                def call(self, inputs):
                    parent_dist, child_logits = inputs
                    if self.norm_mode == "l2":
                        cpwm_prob = tf.math.l2_normalize(tf.nn.softplus(self.raw_cpwm), axis=-1)
                    else:
                        cpwm_prob = tf.nn.softmax(self.raw_cpwm, axis=-1)
                    p_hat = tf.matmul(tf.cast(parent_dist, tf.float32), cpwm_prob)
                    return tf.nn.softmax(tf.cast(child_logits, tf.float32) + p_hat, axis=-1)

                def get_config(self):
                    cfg = super().get_config()
                    cfg.update({"n_parent": self.n_parent, "n_child": self.n_child, "norm_mode": self.norm_mode})
                    return cfg

            self._cond_cnn_model = tf.keras.models.load_model(
                cond_path,
                custom_objects={"CPWMLayer": CPWMLayer, "A3ConditionCNN>CPWMLayer": CPWMLayer},
                compile=False,
            )
            layer_names = {ly.name for ly in self._cond_cnn_model.layers}
            if "shared_gap_1280" in layer_names:
                gap_out = self._cond_cnn_model.get_layer("shared_gap_1280").output
                emb_src = "shared_gap_1280"
            elif "vis_shared_map" in layer_names:
                gap_out = tf.keras.layers.GlobalAveragePooling2D()(self._cond_cnn_model.get_layer("vis_shared_map").output)
                emb_src = "vis_shared_map+GAP"
            elif "m1_sep" in layer_names:
                gap_out = tf.keras.layers.GlobalAveragePooling2D()(self._cond_cnn_model.get_layer("m1_sep").input)
                emb_src = "efficientnetb0(m1_sep.input)+GAP"
            elif "efficientnetb0" in layer_names:
                bb_ly = self._cond_cnn_model.get_layer("efficientnetb0")
                map_out = bb_ly.get_output_at(-1) if hasattr(bb_ly, "get_output_at") else bb_ly(self._cond_cnn_model.input)
                gap_out = tf.keras.layers.GlobalAveragePooling2D()(map_out)
                emb_src = "efficientnetb0+GAP"
            elif "m3_gap" in layer_names:
                gap_out = self._cond_cnn_model.get_layer("m3_gap").output
                emb_src = "m3_gap"
            else:
                gap_out = self._cond_cnn_model.outputs[2]
                emb_src = "outputs[2]"

            self._cond_cnn_dual_model = tf.keras.Model(
                self._cond_cnn_model.input,
                [self._cond_cnn_model.outputs[0], self._cond_cnn_model.outputs[1], self._cond_cnn_model.outputs[2], gap_out],
            )
            self.models_status["condition_cnn_loaded"] = True
            self.models_status["condition_cnn_emb_layer"] = emb_src
            self.models_status["condition_cnn_error"] = None
            gc.collect()
            return self._cond_cnn_model
        except Exception as exc:
            self.models_status["tf_available"] = False
            self.models_status["condition_cnn_error"] = f"{type(exc).__name__}: {exc}"
            self._cond_cnn_model = None
            return None

    def _ensure_rag_index(self):
        if self.rag_embeddings is not None:
            return
        self.rag_corpus = [
            (
                f"ID: {r['product_id']} | Nama: {r['product_name']} | Kategori: {r['category']} | "
                f"Harga: {r['Harga_Display']} ({int(r['price_idr'])} IDR) | Segmen: {r['Segmen_Harga_AE_Live']} | "
                f"Rating: {r['rating']:.1f}/5 | Kerah: {r['neck_shape']} | Lengan: {r['sleeve_type']} | "
                f"Warna: {self.catalog_color_names.get(r['product_id'], 'Netral')} | "
                f"Sumber: {r['Sumber_Katalog']} | Deskripsi: {r.get('description', '')} | "
                f"Ulasan: {r.get('review_text', '')} | Sarimbit: {r.get('Mix_and_Match_Recommendation', '')}"
            )
            for _, r in self.catalog_df.iterrows()
        ]
        idx_p = self._find_artifact("nibras_rag_faiss.index")
        vec_p = self._find_artifact("nibras_rag_vectorizer.pkl")
        svd_p = self._find_artifact("nibras_rag_svd.pkl")
        emb_p = self._find_artifact("nibras_rag_embeddings.npy")
        if FAISS_AVAILABLE and idx_p and vec_p and svd_p and emb_p:
            try:
                emb = np.load(emb_p).astype(np.float32)
                if len(emb) == len(self.catalog_df):
                    self.rag_vectorizer = _safe_load_pkl(vec_p)
                    self.rag_svd = _safe_load_pkl(svd_p)
                    self.rag_embeddings = emb
                    self.rag_faiss_index = faiss.read_index(idx_p)
                    self.models_status["faiss_rag"] = True
                    self.rag_backend_name = "FAISS IndexFlatIP (Analytical Store)"
                    gc.collect()
                    return
            except Exception:
                pass
        if SKLEARN_AVAILABLE and self.rag_corpus:
            self.rag_vectorizer = TfidfVectorizer(max_features=2000, ngram_range=(1, 2), sublinear_tf=True)
            X_sp = self.rag_vectorizer.fit_transform(self.rag_corpus)
            n_dim = min(64, max(8, min(X_sp.shape) - 1))
            self.rag_svd = TruncatedSVD(n_components=n_dim, random_state=42)
            emb = normalize(self.rag_svd.fit_transform(X_sp), norm="l2").astype(np.float32)
            self.rag_embeddings = emb
            if FAISS_AVAILABLE:
                idx = faiss.IndexFlatIP(emb.shape[1])
                idx.add(emb)
                self.rag_faiss_index = idx
                self.rag_backend_name = "FAISS IndexFlatIP (Live Runtime)"
                self.models_status["faiss_rag"] = True
            else:
                self.rag_backend_name = "NumPy Cosine Fallback (TF-IDF + SVD)"
        gc.collect()

    # ------------------------------------------------------------------
    # TAB 1: LIVE IMAGE 3-LEVEL & VISUAL SEARCH
    # ------------------------------------------------------------------
    def match_image_and_text(
        self,
        uploaded_pil_image=None,
        user_text="",
        category_filter="Semua",
        max_price=0,
        top_k=6,
        w_visual=0.55,
        w_text=0.30,
        w_quality=0.15,
        use_deep_cnn=False,
    ):
        df = self.catalog_df.copy()
        if category_filter and category_filter != "Semua":
            df = df[df["category"] == category_filter]
        if max_price and int(max_price) > 0:
            known_ok = (df["price_idr"] > 0) & (df["price_idr"] != 99999) & (df["price_idr"] <= float(max_price))
            df = df[known_ok]
        if df.empty:
            return df, pd.DataFrame(), {
                "detected_color": "-", "l1_pred": "-", "l2_pred": "-", "l3_pred": "-",
                "cnn_conf": 0.0, "visual_engine": "-", "svm_sentiment_score": 0.0, "svm_engine": "-",
            }

        q_cvec, q_cname, q_ckws = (None, "Netral", [])
        l1_pred, l2_pred, l3_pred, cnn_conf = "Apparel", "Topwear", "Kurtas", 0.0
        visual_engine = "Foreground HSV + Condition-CNN Visual Embedding Cosine"
        q_vis_vec = None

        if uploaded_pil_image is not None:
            q_cvec, q_cname, q_ckws = self.extract_foreground_color_features(uploaded_pil_image)
            if use_deep_cnn:
                model = self._lazy_load_condition_cnn()
                if model is not None and self._cond_cnn_dual_model is not None:
                    try:
                        img_r = ImageOps.exif_transpose(uploaded_pil_image).convert("RGB").resize((224, 224))
                        arr = np.expand_dims(np.asarray(img_r, dtype=np.float32), axis=0)
                        p1, p2, p3, gvec = self._cond_cnn_dual_model.predict(arr, verbose=0)
                        meta = self._get_hierarchy_meta()
                        c1 = meta.get("l1_classes", self._vgg_classes)
                        c2 = meta.get("l2_classes", [])
                        c3 = meta.get("l3_classes", [])
                        i1, i2, i3 = int(np.argmax(p1[0])), int(np.argmax(p2[0])), int(np.argmax(p3[0]))
                        l1_pred = c1[i1] if i1 < len(c1) else "Apparel"
                        l2_pred = c2[i2] if i2 < len(c2) else "Topwear"
                        l3_pred = c3[i3] if i3 < len(c3) else "Kurtas"
                        cnn_conf = round(float(p3[0][i3]), 4)
                        v = np.asarray(gvec, dtype=np.float32).flatten()
                        nrm = float(np.linalg.norm(v))
                        q_vis_vec = (v / nrm) if nrm > 1e-8 else v
                        visual_engine = "Modified Condition-CNN (.keras Live Inference)"
                    except Exception:
                        q_vis_vec = None

        vis_embs = self._get_vis_embeddings()
        vis_scores = []
        hsv_sims = {}
        for idx in df.index:
            pid = df.at[idx, "product_id"]
            if q_vis_vec is not None and vis_embs is not None and idx < len(vis_embs) and len(q_vis_vec) == vis_embs.shape[1]:
                s_v = float(np.clip(np.dot(q_vis_vec, vis_embs[idx]), 0.0, 1.0))
            elif q_cvec is not None and pid in self.catalog_color_vecs:
                s_v = float(np.clip(np.dot(q_cvec, self.catalog_color_vecs[pid]), 0.0, 1.0))
                hsv_sims[idx] = s_v
            else:
                s_v = 0.5
            vis_scores.append(s_v)

        if uploaded_pil_image is not None and q_vis_vec is None and len(hsv_sims) > 0:
            best_i = max(hsv_sims, key=hsv_sims.get)
            l1_pred = str(df.at[best_i, "Pred_Visual_L1"] or "Apparel")
            l2_pred = str(df.at[best_i, "Pred_Visual_L2"] or "Topwear")
            l3_pred = str(df.at[best_i, "Pred_Visual_L3"] or "Kurtas")
            cnn_conf = round(float(hsv_sims[best_i]), 4)

        q_text = f"{user_text or ''} {' '.join(q_ckws)}".strip().lower()
        sent_info = self.predict_live_review(user_text or "busana muslim nyaman")
        if SKLEARN_AVAILABLE and q_text:
            vec_q = TfidfVectorizer(ngram_range=(1, 2), min_df=1)
            docs = (
                df["product_name"].astype(str) + " " + df["category"].astype(str) + " "
                + df["description"].astype(str) + " " + df["review_text"].astype(str)
            ).str.lower().tolist()
            mat = vec_q.fit_transform(docs + [q_text])
            txt_scores = cosine_similarity(mat[:-1], mat[-1:]).flatten().tolist()
        else:
            txt_scores = [0.5] * len(df)

        qual_scores = df["Skor_Cascading"].astype(float).clip(0.0, 1.0).tolist()
        df["Match_Visual"] = np.round(vis_scores, 4)
        df["Match_Teks"] = np.round(txt_scores, 4)
        df["Match_Score"] = np.round(
            w_visual * df["Match_Visual"] + w_text * df["Match_Teks"] + w_quality * pd.Series(qual_scores, index=df.index),
            4,
        )
        top_df = df.sort_values("Match_Score", ascending=False).head(int(top_k)).copy()

        mix_df = pd.DataFrame()
        if not top_df.empty:
            best = top_df.iloc[0]
            partners = self.SARIMBIT_PARTNERS.get(best["category"], [])
            if partners:
                mix_df = self.catalog_df[self.catalog_df["category"].isin(partners)].sort_values(
                    "Skor_Cascading", ascending=False
                ).head(3).copy()

        gc.collect()
        return top_df, mix_df, {
            "detected_color": q_cname,
            "l1_pred": l1_pred,
            "l2_pred": l2_pred,
            "l3_pred": l3_pred,
            "cnn_conf": cnn_conf,
            "visual_engine": visual_engine,
            "svm_sentiment_score": sent_info["skor_sentimen_svm"],
            "svm_engine": sent_info["engine"],
        }

    # ------------------------------------------------------------------
    # TAB 2: LIVE TEXT SENTIMENT (HYBRID SVM RBF)
    # ------------------------------------------------------------------
    def predict_live_review(self, review_text, rating=5.0, lang_mode="Otomatis"):
        cleaned = re.sub(r"[^a-zA-Z0-9\s]", " ", str(review_text or "").lower())
        cleaned = re.sub(r"\s+", " ", cleaned).strip()
        tokens = set(cleaned.split())

        id_markers = {
            "yg", "yang", "dan", "di", "ke", "dari", "ini", "itu", "untuk", "dengan",
            "tidak", "gak", "kurang", "banget", "sangat", "sekali", "bahan", "adem",
            "nyaman", "gamis", "koko", "baju", "warna", "bagus", "rapi", "lembut",
            "panas", "dipakai", "puas", "cocok", "jahitan", "ukuran", "pas",
            "pengiriman", "cepat", "lambat", "tipis", "tebal", "murah", "mahal",
            "sesuai", "produk", "kain", "katun", "halus", "kasar", "kecewa",
            "mantap", "suka", "beli", "toko", "penjual",
        }
        en_markers = {
            "good", "great", "bad", "poor", "quality", "fabric", "soft",
            "comfortable", "shirt", "dress", "love", "hate", "not", "very",
            "nice", "perfect", "worst",
        }
        mode_low = str(lang_mode or "Otomatis").strip().lower()
        if mode_low.startswith("inggris") or mode_low.startswith("en"):
            use_svm_en = True
        elif mode_low.startswith("indonesia") or mode_low.startswith("id"):
            use_svm_en = False
        else:
            use_svm_en = (
                (len(tokens & id_markers) == 0 and len(tokens) > 0)
                or (len(tokens & en_markers) > len(tokens & id_markers))
            )

        svm_bundle = self._get_svm_bundle() if use_svm_en else None
        class_probs = {}
        pred_label = "Positif"
        sentiment_prob = 0.72
        method_used = "Leksikon Busana Indonesia (Domain ID)"

        if svm_bundle is not None and isinstance(svm_bundle, dict) and svm_bundle.get("pipeline") is not None:
            try:
                pipe = svm_bundle["pipeline"]
                probs = pipe.predict_proba([cleaned])[0]
                cls_arr = list(getattr(pipe, "classes_", [0, 1, 2]))
                name_map = {0: "Negatif", 1: "Netral", 2: "Positif"}
                for c, p in zip(cls_arr, probs):
                    class_probs[name_map.get(int(c), str(c))] = round(float(p), 4)
                best_i = int(np.argmax(probs))
                pred_label = name_map.get(int(cls_arr[best_i]), str(cls_arr[best_i]))
                if len(probs) == 3 and 2 in cls_arr and 1 in cls_arr:
                    sentiment_prob = float(probs[cls_arr.index(2)] + 0.5 * probs[cls_arr.index(1)])
                else:
                    sentiment_prob = float(probs[-1])
                method_used = f"Hybrid TF-IDF(1,2) + L2-SLF/DSF SVM RBF ({len(probs)}-Class Live .pkl)"
            except Exception:
                pass
        else:
            pos_w = {"bagus", "adem", "lembut", "nyaman", "cepat", "ori", "amanah", "puas", "cantik", "pas", "recommended", "halus", "rapi", "elegan", "mewah", "keren", "suka"}
            neg_w = {"jelek", "panas", "tipis", "lama", "kecewa", "rusak", "kasar", "salah", "kecil", "kebesaran", "kusut", "robek", "luntur"}
            ph = sum(1 for w in tokens if w in pos_w)
            nh = sum(1 for w in tokens if w in neg_w)
            sentiment_prob = float(np.clip((ph + 1.5) / (ph + nh + 2.2), 0.08, 0.96))
            if sentiment_prob >= 0.62:
                pred_label = "Positif"
            elif sentiment_prob >= 0.42:
                pred_label = "Netral"
            else:
                pred_label = "Negatif"
            class_probs = {
                "Positif": round(sentiment_prob, 4),
                "Netral": round(max(0.05, 1.0 - abs(sentiment_prob - 0.5) * 1.6), 4),
                "Negatif": round(max(0.02, 1.0 - sentiment_prob), 4),
            }

        rating_norm = float(np.clip((float(rating) - 1.0) / 4.0, 0.0, 1.0))
        fusion_score = float(0.55 * rating_norm + 0.45 * sentiment_prob)
        status = "Top Pick" if fusion_score >= 0.75 else "Standar"
        return {
            "skor_sentimen_svm": round(sentiment_prob, 4),
            "pred_label": pred_label,
            "class_probs": class_probs,
            "skor_cascading": round(fusion_score, 4),
            "status_rekomendasi": status,
            "engine": method_used,
        }

    # ------------------------------------------------------------------
    # TAB 3: LIVE DOCUMENT CLUSTERING (SPHERICAL AE-CM) & OFFLINE FAISS RAG
    # ------------------------------------------------------------------
    def _resolve_amazon_catalog_meta(self, bundle):
        if not isinstance(bundle, dict):
            return {}
        if isinstance(bundle.get("amazon_catalog"), dict):
            return bundle["amazon_catalog"]
        metrics = bundle.get("metrics") if isinstance(bundle.get("metrics"), dict) else {}
        return {
            "vectorizer": bundle.get("vectorizer"),
            "categories": bundle.get("categories") or metrics.get("categories") or [],
            "W_enc": bundle.get("W_enc"),
            "b_enc": bundle.get("b_enc"),
            "n_docs": bundle.get("n_docs") or metrics.get("n_docs") or 0,
            "metrics": metrics,
        }

    def _get_amazon_cluster_counts(self):
        if self._amazon_cluster_counts is not None:
            return self._amazon_cluster_counts
        bundle = self._get_doc_aecm_bundle()
        emb_p = self._find_artifact("curated_id9_doc_embeddings.npy")
        counts = {}
        ac = self._resolve_amazon_catalog_meta(bundle)
        if ac and emb_p:
            cats = ac.get("categories", [])
            W_enc = ac.get("W_enc")
            b_enc = ac.get("b_enc")
            if W_enc is not None and b_enc is not None:
                try:
                    Z = np.load(emb_p, mmap_mode="r")
                    logits = np.asarray(Z, dtype=np.float32) @ np.asarray(W_enc, dtype=np.float32) + np.asarray(b_enc, dtype=np.float32)
                    cids = np.argmax(logits, axis=1)
                    uniq, cnts = np.unique(cids, return_counts=True)
                    for cid, cnt in zip(uniq, cnts):
                        cname = cats[int(cid)] if int(cid) < len(cats) else f"Cluster {int(cid)}"
                        counts[cname] = int(cnt)
                    del Z, logits
                    gc.collect()
                except Exception:
                    counts = {}
        self._amazon_cluster_counts = counts
        return self._amazon_cluster_counts

    def predict_document_cluster(self, doc_text, top_k=5):
        bundle = self._get_doc_aecm_bundle()
        self._ensure_rag_index()
        text_clean = str(doc_text or "").strip()
        if not text_clean:
            return None
        matched_terms = []
        nearest_cluster = "Clothing, Shoes & Jewelry"
        cluster_scores = {}
        amazon_cluster_counts = self._get_amazon_cluster_counts()
        ac = self._resolve_amazon_catalog_meta(bundle)
        amazon_n_docs = int(ac.get("n_docs") or sum(amazon_cluster_counts.values()) or 0)
        backend_lbl = "Spherical AE-CM (W_enc + TF-IDF Cosine) & FAISS IndexFlatIP"

        if ac:
            vec = ac.get("vectorizer")
            cats = ac.get("categories") or [
                "Clothing, Shoes & Jewelry", "Home & Kitchen", "Baby Products",
                "Sports & Outdoors", "Toys & Games", "Arts, Crafts & Sewing", "Office Products",
            ]
            cat_prototypes = {
                "Clothing, Shoes & Jewelry": "clothing dress shirt gamis koko shoe jacket cotton fabric hijab sarimbit fashion wear size women men shoes",
                "Home & Kitchen": "home kitchen pan mug lamp pillow towel coffee dining cookware furniture bedroom decor storage",
                "Baby Products": "baby infant stroller diaper toddler kids nursery bottle blanket pacifier",
                "Sports & Outdoors": "sports outdoor tent camping running gym cycling hiking yoga fitness",
                "Toys & Games": "toy game puzzle doll lego board play kids gift action figure",
                "Arts, Crafts & Sewing": "arts crafts sewing paint yarn canvas needle beads quilting glue",
                "Office Products": "office paper notebook pen desk organizer school printer supplies",
                "Other": "office books electronics accessories supplies general utility",
            }
            if vec is not None:
                try:
                    X_q = vec.transform([text_clean.lower()])
                    fnames = vec.get_feature_names_out()
                    nz = X_q.nonzero()[1]
                    matched_terms = sorted(
                        [(fnames[j], float(X_q[0, j])) for j in nz],
                        key=lambda x: x[1],
                        reverse=True,
                    )[:10]
                    if SKLEARN_AVAILABLE and cats:
                        proto_texts = [cat_prototypes.get(c, c.lower()) for c in cats]
                        X_proto = vec.transform(proto_texts)
                        sims = cosine_similarity(X_q, X_proto).flatten()
                        for c, sim_val in zip(cats, sims):
                            cluster_scores[c] = round(float(sim_val), 4)
                except Exception:
                    pass
            if not amazon_cluster_counts:
                backend_lbl = "Spherical AE-CM (TF-IDF Cosine Fallback) & FAISS IndexFlatIP"
            if cluster_scores:
                nearest_cluster = max(cluster_scores, key=cluster_scores.get)
        else:
            backend_lbl = "FAISS IndexFlatIP RAG (Fallback)"

        rag_hits = self.rag_search_nibras(text_clean, top_k=top_k)
        gc.collect()
        return {
            "nearest_cluster": nearest_cluster,
            "cluster_scores": dict(sorted(cluster_scores.items(), key=lambda x: x[1], reverse=True)),
            "matched_tfidf_terms": [t for t, _ in matched_terms],
            "amazon_cluster_counts": amazon_cluster_counts,
            "amazon_n_docs": amazon_n_docs,
            "similar_nibras_df": rag_hits["retrieved_df"],
            "backend": backend_lbl,
        }

    @staticmethod
    def _parse_budget_constraint(query_low):
        m = re.search(r"(?:di\s*bawah|maks(?:imal)?|kurang\s*dari|budget|<=?|under)\s*(?:rp\.?\s*)?(\d+(?:[.,]\d+)?)\s*(rb|ribu|k|jt|juta)?", query_low)
        if not m:
            return None
        val = float(m.group(1).replace(".", "").replace(",", "."))
        unit = (m.group(2) or "").lower()
        if unit in ("rb", "ribu", "k"):
            val *= 1000.0
        elif unit in ("jt", "juta"):
            val *= 1000000.0
        elif val < 1000:
            val *= 1000.0
        return int(val)

    def rag_search_nibras(self, query, top_k=5):
        t0 = time.perf_counter()
        self._ensure_rag_index()
        q_clean = str(query or "").strip() or "gamis ibu nyaman"
        budget = self._parse_budget_constraint(q_clean.lower())

        q_vec = None
        if self.rag_vectorizer is not None and self.rag_svd is not None:
            X_q = self.rag_vectorizer.transform([q_clean])
            q_vec = normalize(self.rag_svd.transform(X_q), norm="l2").astype(np.float32)

        n_total = len(self.catalog_df)
        if q_vec is not None and self.rag_faiss_index is not None:
            k_scan = min(n_total, max(top_k * 4, 25))
            sims, idxs = self.rag_faiss_index.search(q_vec, k_scan)
            cand_indices = list(idxs[0])
            cand_scores = list(sims[0])
        elif q_vec is not None and self.rag_embeddings is not None:
            all_sims = (self.rag_embeddings @ q_vec.T).flatten()
            order = np.argsort(-all_sims)[: min(n_total, max(top_k * 4, 25))]
            cand_indices = list(order)
            cand_scores = [float(all_sims[i]) for i in order]
        else:
            cand_indices = list(range(min(n_total, int(top_k))))
            cand_scores = [0.5] * len(cand_indices)

        cand_df = self.catalog_df.iloc[cand_indices].copy()
        cand_df["RAG_Similarity"] = np.round(cand_scores, 4)

        budget_relaxed = False
        if budget is not None:
            under = cand_df[(cand_df["price_idr"] > 0) & (cand_df["price_idr"] != 99999) & (cand_df["price_idr"] <= budget)]
            if not under.empty:
                cand_df = under
            else:
                budget_relaxed = True

        ret_df = cand_df.head(int(top_k)).copy()
        answer = self._offline_rag_synthesis(q_clean, ret_df, budget, budget_relaxed)
        engine_mode = f"Offline FAISS Synthesis ({self.rag_backend_name})"

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        return {
            "answer": answer,
            "retrieved_df": ret_df,
            "engine_mode": engine_mode,
            "latency_ms": latency_ms,
            "budget_detected": budget,
            "budget_relaxed": budget_relaxed,
        }

    @staticmethod
    def _offline_rag_synthesis(query, top_df, budget, budget_relaxed):
        if top_df.empty:
            return "Maaf, belum ditemukan produk Nibras yang cocok pada indeks katalog saat ini."
        lines = [f"**Ringkasan Rekomendasi RAG Nibras (Top-{len(top_df)})** untuk kueri: *\"{query}\"*:\n"]
        if budget and budget_relaxed:
            lines.append(f"> Catatan: Tidak ada produk persis <= Rp {budget:,}, menampilkan opsi terdekat yang tersedia.\n".replace(",", "."))
        for r_i, (_, r) in enumerate(top_df.iterrows(), 1):
            mix = str(r.get("Mix_and_Match_Recommendation", "") or "-")
            lines.append(
                f"{r_i}. **{r['product_name']}** (`{r['product_id']}`) - **{r['category']}** | "
                f"Harga: **{r['Harga_Display']}** | Rating `{r['rating']:.1f}/5` | "
                f"Segmen: `{r['Segmen_Harga_AE_Live']}` | Pasangan Sarimbit: `{mix}` (Skor FAISS: `{r.get('RAG_Similarity', 0):.3f}`)"
            )
        return "\n".join(lines)

    # ------------------------------------------------------------------
    # TAB 4: LIVE NUMERIC SEGMENTATION (K-MEANS++ HARGA) & SARIMBIT
    # ------------------------------------------------------------------
    def predict_price_segment_ae(self, price_idr, category=None):
        val = float(price_idr or 0.0)
        if val <= 0 or int(val) == 99999:
            return {"label": "Katalog Online", "cluster_id": -1, "dist": 0.0, "cat_median": 228000.0, "engine": "Harga Katalog Web"}
        bundle = self._get_nibras_price_bundle()
        if isinstance(bundle, dict) and "scaler" in bundle and "kmeans" in bundle:
            try:
                med_c = float((bundle.get("cat_medians") or {}).get(category, bundle.get("global_median", 228000.0)))
                x_raw = np.array([[np.log1p(val), val / max(1.0, med_c)]], dtype=np.float64)
                x_sc = bundle["scaler"].transform(x_raw)
                km = bundle["kmeans"]
                cid = int(km.predict(x_sc)[0])
                dist = float(np.linalg.norm(x_sc[0] - km.cluster_centers_[cid]))
                tier_map = bundle.get("cluster_to_tier", {})
                return {
                    "label": f"{tier_map.get(cid, f'Cluster {cid}')} (Nibras KMeans)",
                    "cluster_id": cid,
                    "dist": round(dist, 4),
                    "cat_median": round(med_c, 0),
                    "engine": "Native Nibras K-Means++ (File ke-16 PySpark)",
                }
            except Exception:
                pass
        if val < 150000:
            lbl = "Ekonomis (< Rp 150rb)"
        elif val <= 230000:
            lbl = "Standar (Rp 150rb - 230rb)"
        else:
            lbl = "Premium (> Rp 230rb)"
        return {"label": lbl, "cluster_id": -1, "dist": 0.0, "cat_median": 228000.0, "engine": "Threshold IDR"}

    def get_product_and_recommendations(self, product_id):
        m = self.catalog_df[self.catalog_df["product_id"] == product_id]
        if m.empty:
            return None, pd.DataFrame(), pd.DataFrame()
        row = m.iloc[0]
        sim_ids = re.findall(r"[A-Za-z0-9_-]{3,20}", str(row.get("Similar_Product_Recommendation", "")))
        mix_ids = re.findall(r"[A-Za-z0-9_-]{3,20}", str(row.get("Mix_and_Match_Recommendation", "")))
        sim_df = self.catalog_df[self.catalog_df["product_id"].isin(sim_ids)].head(3)
        if sim_df.empty:
            sim_df = self.catalog_df[
                (self.catalog_df["category"] == row["category"]) & (self.catalog_df["product_id"] != product_id)
            ].sort_values("Skor_Cascading", ascending=False).head(3)
        mix_df = self.catalog_df[self.catalog_df["product_id"].isin(mix_ids)].head(3)
        if mix_df.empty:
            partners = self.SARIMBIT_PARTNERS.get(row["category"], [])
            mix_df = self.catalog_df[self.catalog_df["category"].isin(partners)].sort_values(
                "Skor_Cascading", ascending=False
            ).head(3)
        return row, sim_df, mix_df

    def filter_catalog(self, category="Semua", source_filter="Semua", status_filter="Semua", price_segment="Semua", search_query="", sort_by="Skor Multimodal (Tertinggi)"):
        df = self.catalog_df.copy()
        if category != "Semua":
            df = df[df["category"] == category]
        if source_filter != "Semua":
            if "Online" in source_filter:
                df = df[df["Sumber_Katalog"].str.contains("Online", case=False, na=False)]
            else:
                df = df[~df["Sumber_Katalog"].str.contains("Online", case=False, na=False)]
        if status_filter != "Semua":
            df = df[df["Status_Rekomendasi"].astype(str).str.contains(status_filter, case=False, na=False)]
        if price_segment != "Semua":
            df = df[df["Segmen_Harga_AE_Live"].str.contains(price_segment, case=False, na=False)]
        if search_query and search_query.strip():
            q = search_query.strip().lower()
            mask = (
                df["product_id"].astype(str).str.lower().str.contains(q, na=False)
                | df["product_name"].astype(str).str.lower().str.contains(q, na=False)
                | df["category"].astype(str).str.lower().str.contains(q, na=False)
                | df["review_text"].astype(str).str.lower().str.contains(q, na=False)
            )
            df = df[mask]
        if sort_by == "Rating (Tertinggi)":
            df = df.sort_values(["rating", "Skor_Cascading"], ascending=[False, False])
        elif sort_by == "Harga (Termurah)":
            df["_p"] = np.where((df["price_idr"] > 0) & (df["price_idr"] != 99999), df["price_idr"], 9e9)
            df = df.sort_values("_p", ascending=True).drop(columns=["_p"])
        elif sort_by == "Harga (Termahal)":
            df["_p"] = np.where((df["price_idr"] > 0) & (df["price_idr"] != 99999), df["price_idr"], -1)
            df = df.sort_values("_p", ascending=False).drop(columns=["_p"])
        else:
            df = df.sort_values("Skor_Cascading", ascending=False)
        return df

    # ------------------------------------------------------------------
    # TAB 5: SUMMARY & ZERO-HARDCODE EVALUATION REPORT
    # ------------------------------------------------------------------
    def get_summary_metrics(self):
        n_total = len(self.catalog_df)
        n_online = int(self.catalog_df["Sumber_Katalog"].str.contains("Online", case=False, na=False).sum())
        n_offline = n_total - n_online
        return {
            "total_produk": n_total,
            "online_crawling": n_online,
            "offline_gerai": n_offline,
            "top_picks": int(self.catalog_df["Status_Rekomendasi"].astype(str).str.contains("Top Pick", case=False, na=False).sum()),
            "avg_rating": round(float(self.catalog_df["rating"].mean()), 2),
        }

    def get_evaluation_report(self):
        return {
            "models_status": self.models_status,
            "rag_backend": self.rag_backend_name,
            "bda_eval_nibras": self.bda_eval_nibras,
            "unified_group_metrics": self.unified_group_metrics,
            "group_benchmark_rows": self.group_benchmark_rows,
            "champion_models": self.champion_models,
            "modality_jsons": self.modality_jsons,
            "ram_mb": get_runtime_ram_mb(),
        }
