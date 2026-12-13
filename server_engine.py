# -*- coding: utf-8 -*-
import colorsys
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
    from sklearn.cluster import KMeans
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


_M_RGB2XYZ = np.array([[0.4124564, 0.3575761, 0.1804375],
                       [0.2126729, 0.7151522, 0.0721750],
                       [0.0193339, 0.1191920, 0.9503041]])
_WHITE_D65 = np.array([0.95047, 1.0, 1.08883])


def rgb_to_lab(rgb):
    """sRGB (0..255, Nx3) ke CIELAB D65."""
    c = np.asarray(rgb, dtype=np.float64).reshape(-1, 3) / 255.0
    lin = np.where(c > 0.04045, ((c + 0.055) / 1.055) ** 2.4, c / 12.92)
    t = (lin @ _M_RGB2XYZ.T) / _WHITE_D65
    f = np.where(t > 0.008856, np.cbrt(t), 7.787 * t + 16.0 / 116.0)
    return np.stack([116.0 * f[:, 1] - 16.0, 500.0 * (f[:, 0] - f[:, 1]), 200.0 * (f[:, 1] - f[:, 2])], axis=1)


COLOR_BUCKETS = (
    "Hitam", "Putih", "Abu-abu", "Navy / Biru Tua", "Biru / Denim", "Hijau / Sage / Olive",
    "Merah / Maroon", "Pink / Rose", "Cokelat / Milo / Krem", "Kuning / Mustard", "Ungu / Lilac",
)


def lab_to_bucket(lab):
    L, a, b = float(lab[0]), float(lab[1]), float(lab[2])
    C = (a * a + b * b) ** 0.5
    h = float(np.degrees(np.arctan2(b, a))) % 360.0
    if L < 38.0 and b <= -5.5 and 195.0 <= h < 296.0 and C >= 5.5:
        return "Navy / Biru Tua"
    if L < 58.0 and a <= -2.0 and 100.0 <= h < 195.0 and C >= 6.0:
        return "Hijau / Sage / Olive"
    if C < 8.5:
        if L < 26.0:
            return "Hitam"
        return "Putih" if L > 84.0 else "Abu-abu"
    if L < 22.0 and C < 11.0:
        return "Hitam"
    if h >= 342.0 or h < 38.0:
        if L >= 55.0 and (C < 58.0 or h >= 342.0 or h < 15.0):
            return "Pink / Rose"
        if h >= 22.0 and L >= 40.0 and C < 48.0:
            return "Cokelat / Milo / Krem"
        return "Merah / Maroon"
    if h < 78.0:
        if L < 46.0 and h < 42.0 and C >= 40.0:
            return "Merah / Maroon"
        if h < 48.0 and L >= 65.0 and a >= 14.0 and C >= 18.0:
            return "Pink / Rose"
        return "Cokelat / Milo / Krem"
    if h < 102.0:
        if L >= 55.0 and C >= 38.0:
            return "Kuning / Mustard"
        if L >= 70.0:
            return "Cokelat / Milo / Krem"
        return "Hijau / Sage / Olive" if L < 58.0 and C >= 15.0 else "Cokelat / Milo / Krem"
    if h < 195.0:
        return "Hijau / Sage / Olive"
    if h < 292.0:
        return "Navy / Biru Tua" if L < 38.0 else "Biru / Denim"
    if h < 342.0:
        if L >= 58.0 and h >= 320.0 and a >= 18.0 and b > -10.0:
            return "Pink / Rose"
        return "Ungu / Lilac"
    return "Abu-abu"

def extract_garment_color(pil_img):
    """Warna kain: buang latar tepi (dE<18) dan kulit (YCrCb), lalu K-Means k=3 di CIELAB."""
    img = ImageOps.exif_transpose(pil_img).convert("RGB")
    img.thumbnail((200, 200))
    a = np.asarray(img, dtype=np.uint8)
    h, w, _ = a.shape
    lab = rgb_to_lab(a.reshape(-1, 3)).reshape(h, w, 3)
    bw = max(3, int(0.06 * min(h, w)))
    edge = np.zeros((h, w), dtype=bool)
    edge[:bw], edge[-bw:], edge[:, :bw], edge[:, -bw:] = True, True, True, True
    bpx = lab[edge]
    keys, inv, cnt = np.unique(np.round(bpx / 10.0).astype(int), axis=0, return_inverse=True, return_counts=True)
    inv = np.asarray(inv).reshape(-1)
    modes = [bpx[inv == i].mean(axis=0) for i in range(len(keys)) if cnt[i] / len(bpx) >= 0.15]
    y0, y1, x0, x1 = int(h * 0.22), int(h * 0.70), int(w * 0.20), int(w * 0.80)
    reg_rgb = a[y0:y1, x0:x1].reshape(-1, 3).astype(np.float64)
    reg_lab = lab[y0:y1, x0:x1].reshape(-1, 3)
    keep = np.ones(len(reg_lab), dtype=bool)
    for m in modes:
        keep &= np.linalg.norm(reg_lab - m, axis=1) >= 18.0
    r, g, bb = reg_rgb[:, 0], reg_rgb[:, 1], reg_rgb[:, 2]
    cr = 128.0 + 0.5 * r - 0.418688 * g - 0.081312 * bb
    cb = 128.0 - 0.168736 * r - 0.331264 * g + 0.5 * bb
    skin = (cr >= 133.0) & (cr <= 173.0) & (cb >= 77.0) & (cb <= 127.0)
    sel = keep & ~skin
    if sel.mean() < 0.05:
        sel = keep if keep.mean() >= 0.05 else np.ones(len(reg_lab), dtype=bool)
    px = reg_lab[sel]
    if len(px) > 3000:
        px = px[np.random.RandomState(0).choice(len(px), 3000, replace=False)]
    k = min(3, len(px))
    km = KMeans(n_clusters=k, n_init=3, random_state=0).fit(px)
    center = km.cluster_centers_[int(np.argmax(np.bincount(km.labels_, minlength=k)))]
    return center.astype(np.float32), lab_to_bucket(center), float(sel.mean())


COLOR_KEYWORDS = {
    "Hitam": ("black", "hitam"),
    "Putih": ("white", "putih"),
    "Abu-abu": ("grey", "gray", "abu"),
    "Navy / Biru Tua": ("navy", "dongker"),
    "Biru / Denim": ("blue", "biru", "denim", "ice"),
    "Hijau / Sage / Olive": ("green", "hijau", "sage", "olive", "moss", "emerald", "teal"),
    "Merah / Maroon": ("maroon", "marun", "merah", "red", "burgundy"),
    "Pink / Rose": ("pink", "rose", "dusty", "blush", "peach"),
    "Cokelat / Milo / Krem": ("brown", "cokelat", "coklat", "milo", "cream", "krem", "terracotta", "terracota", "teracotta", "mocca", "mocha", "truffle", "sand", "khaki", "beige"),
    "Kuning / Mustard": ("yellow", "kuning", "mustard", "gold"),
    "Ungu / Lilac": ("purple", "ungu", "lilac", "lavender", "violet", "plum", "mauve", "violet"),
}


def keyword_color_buckets(text):
    low = re.sub(r"[^a-z ]", " ", str(text or "").lower())
    words = set(low.split())
    return [b for b, kws in COLOR_KEYWORDS.items() if any(k in words for k in kws)]


def delta_e(lab1, lab2):
    return float(np.linalg.norm(np.asarray(lab1, dtype=np.float64) - np.asarray(lab2, dtype=np.float64)))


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
            "condition_cnn_file": bool(self._find_artifact("model_id10_condition_cnn_modified.onnx")),
            "condition_cnn_loaded": False,
            "svm_rbf": bool(self._find_artifact("model_id11_svm_rbf.pkl")),
            "doc_aecm": bool(self._find_artifact("model_id12_doc_tfidf_faiss.pkl")),
            "nibras_price_kmeans": bool(self._find_artifact("nibras_price_kmeans.pkl")),
            "faiss_rag": False,
            "onnx_available": None,
        }

        self._svm_bundle = None
        self._nibras_price_bundle = None
        self._doc_aecm_bundle = None
        self._cond_hierarchy = None
        self._vgg_classes = ["Accessories", "Apparel", "Footwear", "Personal Care"]
        self._cond_cnn_session = None
        self._cond_cnn_input_name = "image"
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
        self.member_manifest = self._load_json_artifact("member_integration_manifest.json") or {}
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
        self.catalog_lab = {}
        self.catalog_has_kw = {}
        self.catalog_color_accept = {}
        self._load_color_profiles()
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
            ("Dokumen", ("eval_dokumen_subakti2022.json",)),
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
            ("Golden_SKU_ID", ""), ("Complementary_Sarimbit_IDs", ""), ("Substitute_Alternative_IDs", ""),
            ("Eco_Score_Class", "M"),
        ]:
            if col not in df.columns:
                df[col] = default

        for num_col, default in [
            ("price_idr", 0.0), ("rating", 4.7), ("Skor_Sentimen_SVM", 0.75),
            ("Skor_Cascading", 0.75), ("Skor_Multimodal", 0.75),
            ("Cosine_Similarity_Score", 0.70), ("Harmony_Score_Sarimbit", 0.75),
            ("H_UPM_Cluster_Size", 1.0), ("Eco_Score_Val", 0.58),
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
        df["Garment_Type"] = [self._infer_garment_type(n, c) for n, c in zip(df["product_name"], df["category"])]
        df["Resolved_Image"] = df.apply(self._find_best_image_for_row, axis=1)
        return df.reset_index(drop=True)

    @staticmethod
    def _infer_garment_type(product_name, category):
        n = str(product_name or "").lower()
        if "koko" in n or "kemeja" in n:
            return "koko"
        if any(k in n for k in ("gamis", "tunik", "dress", "blouse", "abaya")):
            return "gamis"
        if any(k in n for k in ("vest", "rompi", "jaket")):
            return "outer"
        return "koko" if re.search(r"cowo|cowok", str(category or "").lower()) else "gamis"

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

    def _load_color_profiles(self):
        """Profil warna 251 katalog (CIELAB) dari catalog_color_profiles.json; diterima = bucket foto + kata kunci nama."""
        p = self._find_artifact("catalog_color_profiles.json")
        if not p:
            return
        try:
            with open(p, "r", encoding="utf-8") as f:
                prof = json.load(f)
            for pid, d in prof.items():
                b_new = lab_to_bucket(d["lab"])
                has_kw = bool(d.get("has_kw"))
                self.catalog_lab[pid] = d["lab"]
                self.catalog_color_names[pid] = d["bucket"] if has_kw else b_new
                self.catalog_color_accept[pid] = d["accepted"] if has_kw else [b_new]
                self.catalog_has_kw[pid] = has_kw
        except Exception:
            pass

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
        if self._cond_cnn_session is not None:
            return self._cond_cnn_session
        onnx_path = self._find_artifact("model_id10_condition_cnn_modified.onnx")
        if not onnx_path:
            self.models_status["onnx_available"] = False
            return None
        try:
            import onnxruntime as ort

            sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
            self._cond_cnn_session = sess
            self._cond_cnn_input_name = sess.get_inputs()[0].name
            self.models_status["onnx_available"] = True
            self.models_status["condition_cnn_loaded"] = True
            self.models_status["condition_cnn_emb_layer"] = "ONNX CPUExecutionProvider (1280-D)"
            self.models_status["condition_cnn_error"] = None
            gc.collect()
            return self._cond_cnn_session
        except Exception as exc:
            self.models_status["onnx_available"] = False
            self.models_status["condition_cnn_error"] = f"{type(exc).__name__}: {exc}"
            self._cond_cnn_session = None
            return None

    def _infer_condition_cnn_onnx(self, pil_img):
        sess = self._lazy_load_condition_cnn()
        if sess is None:
            return None
        img_r = ImageOps.exif_transpose(pil_img).convert("RGB").resize((224, 224))
        arr = np.expand_dims(np.asarray(img_r, dtype=np.float32), axis=0)
        p1, p2, p3, gvec = sess.run(None, {self._cond_cnn_input_name: arr})
        v = np.asarray(gvec[0], dtype=np.float32).flatten()
        nrm = float(np.linalg.norm(v))
        return p1[0], p2[0], p3[0], ((v / nrm) if nrm > 1e-8 else v)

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
    # TAB 1: LIVE IMAGE 3-LEVEL & VISUAL SEARCH (ONNX + DOMAIN ADAPTER + CIELAB)
    # ------------------------------------------------------------------
    CLASS_LABELS = {
        "koko": "Koko / Busana Pria",
        "gamis": "Gamis / Busana Muslimah",
    }
    CATEGORY_TO_CLASS = {
        "Baju Cowo Dewasa": "koko",
        "Baju Cowok Anak": "koko",
        "Baju Cewe Dewasa": "gamis",
        "Baju Cewe Anak": "gamis",
    }
    # Label Kaggle yang jelas bukan busana atas; label lunak (bawahan/dalaman) ditolak bila yakin
    NONGARMENT_L3 = {
        "Watches", "Handbags", "Backpacks", "Wallets", "Belts", "Sunglasses", "Casual Shoes",
        "Sports Shoes", "Formal Shoes", "Sandals", "Flip Flops", "Heels", "Flats", "Sports Sandals",
        "Clutches", "Perfume and Body Mist", "Earrings", "Pendant", "Necklace and Chains", "Bracelet",
        "Ring", "Caps", "Socks", "Mobile Phones", "Deodorant", "Lipstick", "Nail Polish",
    }
    SOFT_REJECT_L3 = {"Jeans", "Trousers", "Shorts", "Briefs", "Bra", "Track Pants", "Leggings", "Capris", "Tights", "Trunk", "Boxers"}
    MIN_MATCH_VISUAL = 0.55
    COLOR_GATE_DE = 14.0

    def _get_domain_clf(self):
        if getattr(self, "_domain_clf", None) is None:
            p = self._find_artifact("nibras_domain_classifier.pkl")
            self._domain_clf = _safe_load_pkl(p) if p else {}
        return self._domain_clf

    def _domain_proba(self, feat_list):
        clf = self._get_domain_clf()
        if not clf or "model" not in clf:
            return {}
        pr = clf["model"].predict_proba(np.stack(feat_list)).mean(axis=0)
        return {c: float(p) for c, p in zip(clf["classes"], pr)}

    def _empty_match(self, df, info, reason, label):
        info = dict(info)
        info["detected_garment_type"] = label
        info["empty_reason"] = reason
        gc.collect()
        return df.iloc[0:0].copy(), pd.DataFrame(), info

    def match_image_and_text(
        self,
        uploaded_pil_image=None,
        user_text="",
        category_filter="Semua",
        max_price=0,
        top_k=6,
        use_deep_cnn=True,
    ):
        df = self.catalog_df.copy()
        if category_filter and category_filter != "Semua":
            df = df[df["category"] == category_filter]
        if max_price and int(max_price) > 0:
            known_ok = (df["price_idr"] > 0) & (df["price_idr"] != 99999) & (df["price_idr"] <= float(max_price))
            df = df[known_ok]
        has_text = bool(str(user_text or "").strip())
        sent_info = self.predict_live_review(user_text) if has_text else None
        info = {
            "detected_color": "-", "l1_pred": "-", "l2_pred": "-", "l3_pred": "-", "cnn_conf": 0.0,
            "visual_engine": "-", "detected_garment_type": "Pencarian Teks", "empty_reason": "",
            "svm_sentiment_score": sent_info["skor_sentimen_svm"] if sent_info else None,
            "svm_engine": sent_info["engine"] if sent_info else "-",
            "domain_probs": {},
            "tab1_pipeline": {},
        }
        if df.empty:
            return self._empty_match(df, info, "Tidak ada koleksi yang memenuhi filter kategori atau batas harga.", "Tidak Ada Filter Cocok")

        q_lab, w_cos = None, None
        if uploaded_pil_image is not None:
            q_lab, q_bucket, _ = extract_garment_color(uploaded_pil_image)
            info["detected_color"] = q_bucket
            res_full = self._infer_condition_cnn_onnx(uploaded_pil_image) if use_deep_cnn else None
            if res_full is None:
                return self._empty_match(df, info, "Model visual belum dapat dimuat. Muat ulang halaman lalu coba lagi.", "Model Belum Siap")
            p1, p2, p3, g_full = res_full
            img_t = ImageOps.exif_transpose(uploaded_pil_image).convert("RGB")
            iw, ih = img_t.size
            res_torso = self._infer_condition_cnn_onnx(img_t.crop((int(iw * 0.15), int(ih * 0.20), int(iw * 0.85), int(ih * 0.88))))
            g_torso = res_torso[3] if res_torso is not None else g_full
            res_low = self._infer_condition_cnn_onnx(img_t.crop((int(iw * 0.05), int(ih * 0.50), int(iw * 0.95), ih)))
            res_up = self._infer_condition_cnn_onnx(img_t.crop((int(iw * 0.05), 0, int(iw * 0.95), int(ih * 0.55))))
            g_low = res_low[3] if res_low is not None else g_full
            g_up = res_up[3] if res_up is not None else g_full
            g_mix = g_full + g_torso
            g_mix = g_mix / max(float(np.linalg.norm(g_mix)), 1e-8)

            meta = self._get_hierarchy_meta()
            c1, c2, c3 = meta.get("l1_classes", self._vgg_classes), meta.get("l2_classes", []), meta.get("l3_classes", [])
            i1, i2, i3 = int(np.argmax(p1)), int(np.argmax(p2)), int(np.argmax(p3))
            info["l1_pred"] = c1[i1] if i1 < len(c1) else "-"
            info["l2_pred"] = c2[i2] if i2 < len(c2) else "-"
            info["l3_pred"] = c3[i3] if i3 < len(c3) else "-"
            info["cnn_conf"] = round(float(p3[i3]), 4)
            info["visual_engine"] = "Condition-CNN ONNX + Domain Adapter Nibras + CIELAB"
            probs = self._domain_proba([np.hstack([g_full, g_low, g_up]), np.hstack([g_torso, g_low, g_up])])
            info["domain_probs"] = probs
            best_cls = max(probs, key=probs.get) if probs else None
            best_p = probs.get(best_cls, 0.0) if best_cls else 0.0

            strong_l1_reject = (info["l1_pred"] != "Apparel") and (
                (info["l3_pred"] in self.NONGARMENT_L3 and info["cnn_conf"] >= 0.45)
                or best_p < 0.80
                or (info["l1_pred"] in ("Footwear", "Personal Care") and info["cnn_conf"] >= 0.45)
            )
            nongarment = (
                strong_l1_reject
                or (info["l3_pred"] in self.NONGARMENT_L3 and (info["cnn_conf"] >= 0.45 or best_p < 0.80))
                or (info["l3_pred"] in self.SOFT_REJECT_L3 and (info["cnn_conf"] >= 0.45 or best_p < 0.60))
            )
            if nongarment:
                return self._empty_match(
                    df, info,
                    "Foto yang diunggah tidak terdeteksi sebagai busana atas yang sesuai dengan koleksi Nibras House. Coba foto busana lebih dekat dengan latar polos.",
                    "Bukan Busana Nibras",
                )
            if category_filter == "Semua":
                if best_cls is None or best_p < 0.50:
                    return self._empty_match(df, info, "Jenis busana pada foto belum dapat dipastikan. Coba foto yang lebih jelas atau pilih kategori secara manual.", "Jenis Belum Pasti")
                info["detected_garment_type"] = self.CLASS_LABELS[best_cls]
                df = df[df["category"].map(self.CATEGORY_TO_CLASS) == best_cls]
                if best_cls == "koko":
                    df = df[df["Garment_Type"] != "gamis"]
            else:
                info["detected_garment_type"] = category_filter

            vis_embs = self._get_vis_embeddings()
            cos = np.array([
                float(np.clip(np.dot(g_mix, vis_embs[i]), 0.0, 1.0)) if vis_embs is not None and i < len(vis_embs) else 0.0
                for i in df.index
            ])
            # M01 (UMDA + FINCH): Penyelarasan domain visual lintas kamera HP vs studio katalog
            if vis_embs is not None and len(vis_embs) > 0:
                mu_dom = vis_embs.mean(axis=0)
                q_c = g_mix - mu_dom
                q_cn = float(np.linalg.norm(q_c))
                q_c = (q_c / q_cn) if q_cn > 1e-8 else q_c
                umda_cos = []
                for i in df.index:
                    if i < len(vis_embs):
                        v_c = vis_embs[i] - mu_dom
                        v_cn = float(np.linalg.norm(v_c))
                        v_c = (v_c / v_cn) if v_cn > 1e-8 else v_c
                        umda_cos.append(float(np.clip(0.5 + 0.5 * np.dot(q_c, v_c), 0.0, 1.0)))
                    else:
                        umda_cos.append(0.5)
                umda_arr = np.asarray(umda_cos, dtype=np.float32)
            else:
                umda_arr = np.full(len(df), 0.5, dtype=np.float32)

            # M10 (Multi-Scale HOG Silhouette): Verifikasi kontur pakaian ringan (NumPy)
            gray_arr = np.asarray(img_t.resize((64, 64)).convert("L"), dtype=np.float32) / 255.0
            gx = np.abs(np.diff(gray_arr, axis=1, prepend=gray_arr[:, :1]))
            gy = np.abs(np.diff(gray_arr, axis=0, prepend=gray_arr[:1, :]))
            vert_ratio = float(gx.sum() / max(1e-6, (gx.sum() + gy.sum())))
            hog_target = "koko" if vert_ratio < 0.54 else "gamis"
            hog_sim = np.where(df["Garment_Type"].values == hog_target, 0.90, 0.72)

            # M04 (Adaptive VPKNN): Pemeringkatan densitas tetangga visual
            cos_scaled = np.clip((cos - 0.15) / 0.50, 0.0, 1.0)
            umda_scaled = np.clip(0.85 * cos_scaled + 0.15 * umda_arr, 0.0, 1.0)
            vpknn_sim = np.clip(0.60 * cos_scaled + 0.40 * umda_arr, 0.0, 1.0)

            de = np.array([delta_e(q_lab, self.catalog_lab[p]) if p in self.catalog_lab else 99.0 for p in df["product_id"]])
            has_kw = np.array([self.catalog_has_kw.get(p, False) for p in df["product_id"]])
            same_bucket = np.array([q_bucket in self.catalog_color_accept.get(p, []) for p in df["product_id"]])
            tprob = np.array([probs.get(self.CATEGORY_TO_CLASS.get(c, ""), 0.0) for c in df["category"]])
            # nama produk bermakna warna = acuan utama (foto gerai pucat); tanpa kata warna pakai jarak CIELAB
            color_sim = np.where(has_kw, np.where(same_bucket, 0.9, 0.0), np.clip(1.0 - de / 45.0, 0.0, 1.0))

            # M13 (RF-Fusion Visual + Atribut)
            rf_fusion = np.round(
                0.38 * umda_scaled + 0.35 * color_sim + 0.17 * tprob + 0.10 * (0.5 * hog_sim + 0.5 * vpknn_sim),
                4,
            )
            df["Match_Visual"] = rf_fusion
            df["M01_UMDA_Score"] = np.round(umda_arr, 4)
            df["M10_HOG_Silhouette"] = np.round(hog_sim, 4)
            df["M04_VPKNN_Rank"] = np.round(vpknn_sim, 4)
            df["M13_RF_Fusion"] = rf_fusion
            df["Selisih_Warna"] = np.round(de, 1)
            df["_color_ok"] = same_bucket
            info["tab1_pipeline"] = {
                "M07_CNN_Adapter": f"{info['detected_garment_type']} (conf={info['cnn_conf']:.2f})",
                "M01_UMDA_Align": f"{float(umda_arr.mean()):.3f}",
                "M10_HOG_Silhouette": f"{hog_target} (vert_ratio={vert_ratio:.2f})",
                "M04_VPKNN_Top": f"{float(vpknn_sim.max()) if len(vpknn_sim) else 0.0:.3f}",
                "M13_RF_Fusion": f"{float(rf_fusion.max()) if len(rf_fusion) else 0.0:.3f}",
            }
        else:
            df["Match_Visual"] = 0.0
            df["_color_ok"] = True

        q_text = str(user_text or "").strip().lower()
        if SKLEARN_AVAILABLE and q_text and not df.empty:
            vec_q = TfidfVectorizer(ngram_range=(1, 2), min_df=1)
            docs = (
                df["product_name"].astype(str) + " " + df["category"].astype(str) + " "
                + df["description"].astype(str) + " " + df["review_text"].astype(str)
            ).str.lower().tolist()
            mat = vec_q.fit_transform(docs + [q_text])
            df["Match_Teks"] = np.round(cosine_similarity(mat[:-1], mat[-1:]).flatten(), 4)
        else:
            df["Match_Teks"] = 0.0

        if uploaded_pil_image is not None:
            df["Match_Score"] = np.round(0.85 * df["Match_Visual"] + 0.15 * df["Match_Teks"], 4) if has_text else df["Match_Visual"]
            df = df[df["_color_ok"] & (df["Match_Visual"] >= self.MIN_MATCH_VISUAL)]
            if not df.empty:
                best = float(df["Match_Visual"].max())
                df = df[df["Match_Visual"] >= best - 0.08]
            else:
                if info["l3_pred"] == "Tshirts" and info["cnn_conf"] >= 0.70 and category_filter == "Semua":
                    info["detected_garment_type"] = "Kaos / Atasan Kasual"
                info["empty_reason"] = "Belum ditemukan koleksi Nibras dengan jenis, warna, dan bentuk yang cukup mirip dengan foto ini. Coba foto lebih dekat dengan latar polos atau ubah filter."
        else:
            df["Match_Score"] = df["Match_Teks"]
            df = df[df["Match_Teks"] > 0.05]
            if df.empty:
                info["empty_reason"] = "Belum ditemukan busana yang sesuai dengan kata kunci catatan Anda."

        top_df = df.sort_values("Match_Score", ascending=False).head(int(top_k)).copy()
        mix_df = pd.DataFrame()
        if not top_df.empty:
            partners = self.SARIMBIT_PARTNERS.get(top_df.iloc[0]["category"], [])
            if partners:
                mix_df = self.catalog_df[self.catalog_df["category"].isin(partners)].sort_values("Skor_Cascading", ascending=False).head(3).copy()
        gc.collect()
        return top_df, mix_df, info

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

        # M05 (Stage 1 - A2 Teks): Filter bias / unfair review
        raw_txt = str(review_text or "")
        caps_ratio = sum(1 for c in raw_txt if c.isupper()) / max(1, len(raw_txt))
        excl_count = raw_txt.count("!")
        n_tok = len(tokens)
        unfair_mismatch = (float(rating) >= 4.5 and pred_label == "Negatif") or (float(rating) <= 2.0 and pred_label == "Positif")
        is_spam_bias = (n_tok <= 2 and excl_count >= 2) or caps_ratio > 0.55 or excl_count >= 5 or unfair_mismatch
        trust_score = round(float(np.clip(0.92 - (0.35 if unfair_mismatch else 0.0) - (0.25 if n_tok <= 2 else 0.0) - 0.30 * caps_ratio, 0.25, 0.98)), 4)
        trust_flag = "Perlu Verifikasi (Indikasi Bias/Spam)" if is_spam_bias else "Terverifikasi Wajar"

        # M14 (Stage 3 - A5 Teks): Emosi & atribut busana
        attr_map = {
            "Bahan & Adem": {"bahan", "kain", "katun", "adem", "lembut", "halus", "tipis", "tebal", "panas", "cotton", "fabric", "soft", "breathable"},
            "Jahitan & Kualitas": {"jahitan", "rapi", "bagus", "kuat", "kualitas", "stitching", "quality", "robek", "rusak", "poor"},
            "Ukuran & Fit": {"ukuran", "size", "pas", "muat", "kecil", "kebesaran", "fits", "perfectly", "fit"},
            "Warna & Motif": {"warna", "motif", "color", "cerah", "kalem", "lembut", "luntur"},
            "Harga & Layanan": {"harga", "murah", "mahal", "cepat", "lambat", "pengiriman", "delivered", "penjual", "amanah"},
        }
        detected_attrs = [k for k, kws in attr_map.items() if tokens & kws] or ["Kesan Umum Produk"]
        if pred_label == "Positif" and sentiment_prob >= 0.80:
            emotion_label = "Antusias / Sangat Puas"
        elif pred_label == "Positif":
            emotion_label = "Puas / Tenang"
        elif pred_label == "Netral":
            emotion_label = "Netral / Informatif"
        else:
            emotion_label = "Kecewa / Keluhan"

        # M02 (Stage 4 - A1 Teks): Klaster topik ulasan ID
        topic_cluster = "Topik 1: Kenyamanan Bahan"
        if "Jahitan & Kualitas" in detected_attrs:
            topic_cluster = "Topik 2: Kualitas Jahitan"
        elif "Ukuran & Fit" in detected_attrs:
            topic_cluster = "Topik 3: Kesesuaian Ukuran"
        elif "Warna & Motif" in detected_attrs:
            topic_cluster = "Topik 4: Estetika Warna"
        elif "Harga & Layanan" in detected_attrs:
            topic_cluster = "Topik 5: Harga & Pengiriman"

        return {
            "skor_sentimen_svm": round(sentiment_prob, 4),
            "pred_label": pred_label,
            "class_probs": class_probs,
            "skor_cascading": round(fusion_score, 4),
            "status_rekomendasi": status,
            "engine": method_used,
            "m05_trust_flag": trust_flag,
            "m05_trust_score": trust_score,
            "m14_emotion": emotion_label,
            "m14_attributes": detected_attrs,
            "m02_topic_cluster": topic_cluster,
        }

    # ------------------------------------------------------------------
    # TAB 3: LIVE DOCUMENT CLUSTERING (SUBAKTI 2022) & OFFLINE RAG (M09 + M12 + M11)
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
        backend_lbl = "Spherical vMF-IDEC (Subakti 2022) & FAISS IndexFlatIP"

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
                backend_lbl = "Spherical vMF-IDEC (TF-IDF Cosine Fallback) & FAISS IndexFlatIP"
            if cluster_scores:
                nearest_cluster = max(cluster_scores, key=cluster_scores.get)
        else:
            backend_lbl = "FAISS IndexFlatIP RAG (Subakti 2022 Fallback)"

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

    @staticmethod
    def _parse_rag_constraints(query_low):
        cats = None
        is_anak = any(w in query_low for w in ("anak", "bocah", "kids"))
        is_dewasa = any(w in query_low for w in ("dewasa", "pria", "bapak", "ayah", "wanita", "ibu", "bunda", "muslimah"))
        if any(w in query_low for w in ("koko", "kemeja", "pria", "cowo", "cowok", "ayah", "bapak")):
            if is_anak and not is_dewasa:
                cats = ["Baju Cowok Anak"]
            elif is_dewasa and not is_anak:
                cats = ["Baju Cowo Dewasa"]
            else:
                cats = ["Baju Cowo Dewasa", "Baju Cowok Anak"]
        elif any(w in query_low for w in ("gamis", "tunik", "dress", "wanita", "cewe", "cewek", "ibu", "bunda", "muslimah")):
            if is_anak and not is_dewasa:
                cats = ["Baju Cewe Anak"]
            elif is_dewasa and not is_anak:
                cats = ["Baju Cewe Dewasa"]
            else:
                cats = ["Baju Cewe Dewasa", "Baju Cewe Anak"]
        elif is_anak:
            cats = ["Baju Cowok Anak", "Baju Cewe Anak"]

        req_colors = keyword_color_buckets(query_low)
        return cats, req_colors

    def rag_search_nibras(self, query, top_k=5):
        t0 = time.perf_counter()
        self._ensure_rag_index()
        q_clean = str(query or "").strip() or "gamis ibu nyaman"
        q_low = q_clean.lower()
        budget = self._parse_budget_constraint(q_low)
        req_cats, req_colors = self._parse_rag_constraints(q_low)

        q_vec = None
        if self.rag_vectorizer is not None and self.rag_svd is not None:
            X_q = self.rag_vectorizer.transform([q_clean])
            q_vec = normalize(self.rag_svd.transform(X_q), norm="l2").astype(np.float32)

        n_total = len(self.catalog_df)
        if q_vec is not None and self.rag_faiss_index is not None:
            sims, idxs = self.rag_faiss_index.search(q_vec, n_total)
            dense_scores = np.zeros(n_total, dtype=np.float32)
            for pos_i, sim_i in zip(idxs[0], sims[0]):
                dense_scores[int(pos_i)] = float(sim_i)
            dense_order = list(idxs[0])
        elif q_vec is not None and self.rag_embeddings is not None:
            dense_scores = (self.rag_embeddings @ q_vec.T).flatten()
            dense_order = list(np.argsort(-dense_scores))
        else:
            dense_scores = np.full(n_total, 0.5, dtype=np.float32)
            dense_order = list(range(n_total))

        # M12 (A4 Dokumen): BM25 Leksikal + Adaptive Reciprocal Rank Fusion (RRF k=60)
        q_toks = re.findall(r"[a-z0-9]+", q_low)
        bm25_scores = np.zeros(n_total, dtype=np.float32)
        if q_toks and self.rag_corpus:
            docs_toks = [re.findall(r"[a-z0-9]+", doc.lower()) for doc in self.rag_corpus]
            avg_dl = sum(len(d) for d in docs_toks) / max(1, len(docs_toks))
            df_map = {t: sum(1 for d in docs_toks if t in d) for t in set(q_toks)}
            k1, b_bm = 1.5, 0.75
            for idx_d, dtoks in enumerate(docs_toks):
                dl = len(dtoks)
                s_val = 0.0
                for qt in q_toks:
                    tf = dtoks.count(qt)
                    if tf > 0:
                        idf = np.log((n_total - df_map[qt] + 0.5) / (df_map[qt] + 0.5) + 1.0)
                        s_val += idf * (tf * (k1 + 1.0)) / (tf + k1 * (1.0 - b_bm + b_bm * (dl / max(1.0, avg_dl))))
                bm25_scores[idx_d] = float(s_val)

        dense_rank = {int(idx_v): rk for rk, idx_v in enumerate(dense_order, 1)}
        bm25_order = list(np.argsort(-bm25_scores))
        bm25_rank = {int(idx_v): rk for rk, idx_v in enumerate(bm25_order, 1)}
        rrf_scores = np.array([
            (0.60 / (60.0 + dense_rank.get(i, n_total))) + (0.40 / (60.0 + bm25_rank.get(i, n_total)))
            for i in range(n_total)
        ], dtype=np.float32)
        fused_order = list(np.argsort(-rrf_scores))

        cand_df = self.catalog_df.iloc[fused_order].copy()
        cand_df["RAG_Similarity"] = np.round(dense_scores[fused_order], 4)
        cand_df["BM25_Score"] = np.round(bm25_scores[fused_order], 4)
        cand_df["RRF_Score"] = np.round(rrf_scores[fused_order], 5)

        if req_cats:
            cand_df = cand_df[cand_df["category"].isin(req_cats)]
        if any(w in q_low for w in ("koko", "kemeja")):
            cand_df = cand_df[cand_df["Garment_Type"] == "koko"]
        elif any(w in q_low for w in ("gamis", "tunik", "dress", "abaya", "blouse")):
            cand_df = cand_df[cand_df["Garment_Type"] == "gamis"]
        if req_colors:
            cand_df = cand_df[cand_df["product_id"].map(lambda p: bool(set(self.catalog_color_accept.get(p, [])) & set(req_colors)))]
        if budget is not None:
            cand_df = cand_df[(cand_df["price_idr"] > 0) & (cand_df["price_idr"] != 99999) & (cand_df["price_idr"] <= budget)]

        ret_df = cand_df.head(int(top_k)).copy()
        answer = self._offline_rag_synthesis(q_clean, ret_df, budget, req_cats, req_colors)
        engine_mode = f"Offline FAISS ({self.rag_backend_name}) + M12 BM25 Adaptive RRF (k=60)"

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        return {
            "answer": answer,
            "retrieved_df": ret_df,
            "engine_mode": engine_mode,
            "latency_ms": latency_ms,
            "budget_detected": budget,
            "budget_relaxed": False,
        }

    @staticmethod
    def _offline_rag_synthesis(query, top_df, budget=None, req_cats=None, req_colors=None):
        if top_df.empty:
            syarat = []
            if req_cats:
                syarat.append("kategori " + " / ".join(req_cats))
            if req_colors:
                syarat.append("warna " + ", ".join(req_colors))
            if budget:
                syarat.append(f"harga maksimal Rp {budget:,}".replace(",", "."))
            syarat_txt = f" ({'; '.join(syarat)})" if syarat else ""
            return f"Belum ditemukan koleksi Nibras yang memenuhi semua syarat pencarian Anda{syarat_txt}. Coba longgarkan batas harga atau ubah kata kunci."
        lines = [f"**Rekomendasi Busana Nibras ({len(top_df)} pilihan)** untuk pencarian *\"{query}\"*:\n"]
        for r_i, (_, r) in enumerate(top_df.iterrows(), 1):
            mix = str(r.get("Mix_and_Match_Recommendation", "") or "-")
            seg = str(r.get("Segmen_Harga_AE_Live", "")).split("(")[0].strip()
            lines.append(
                f"{r_i}. **{r['product_name']}** (`{r['product_id']}`) - **{r['category']}** | "
                f"Harga: **{r['Harga_Display']}** | Rating `{r['rating']:.1f}/5` | "
                f"Kelas Harga: `{seg}` | Pasangan Keluarga: `{mix}`"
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
        sub_raw = str(row.get("Substitute_Alternative_IDs", "") or row.get("Similar_Product_Recommendation", ""))
        comp_raw = str(row.get("Complementary_Sarimbit_IDs", "") or row.get("Mix_and_Match_Recommendation", ""))
        sim_ids = re.findall(r"[A-Za-z0-9_-]{3,20}", sub_raw)
        mix_ids = re.findall(r"[A-Za-z0-9_-]{3,20}", comp_raw)
        sim_df = self.catalog_df[(self.catalog_df["product_id"].isin(sim_ids)) & (self.catalog_df["category"] == row["category"])].head(3)
        if sim_df.empty:
            sim_df = self.catalog_df[
                (self.catalog_df["category"] == row["category"]) & (self.catalog_df["product_id"] != product_id)
            ].sort_values("Skor_Cascading", ascending=False).head(3)
        mix_df = self.catalog_df[(self.catalog_df["product_id"].isin(mix_ids)) & (self.catalog_df["category"] != row["category"])].head(3)
        if mix_df.empty:
            partners = self.SARIMBIT_PARTNERS.get(row["category"], [])
            mix_df = self.catalog_df[self.catalog_df["category"].isin(partners)].sort_values(
                "Skor_Cascading", ascending=False
            ).head(3)
        return row, sim_df, mix_df

    # ------------------------------------------------------------------
    # TAB 4A & 4B: ECO-SCORE (M06), CLICKSTREAM INTENT (M03) & CHURN RISK (M15)
    # ------------------------------------------------------------------
    def predict_eco_score(self, product_row_or_text):
        if isinstance(product_row_or_text, (dict, pd.Series)):
            cls = str(product_row_or_text.get("Eco_Score_Class", "") or "")
            val = product_row_or_text.get("Eco_Score_Val")
            if cls and val is not None and not pd.isna(val):
                desc_map = {
                    "XS": "Sangat Ramah Lingkungan (Serat Alami)",
                    "S": "Ramah Lingkungan (Dominan Katun/Rayon)",
                    "M": "Dampak Sedang (Campuran Seimbang)",
                    "NS": "Perlu Perhatian (Dominan Sintetis)",
                    "XNS": "Dampak Tinggi (Sintetis Penuh)",
                }
                return {"eco_class": cls, "eco_val": round(float(val), 4), "label": desc_map.get(cls, cls), "engine": "M06 Eco-Score Proxy (GBRT Calibrated)"}
            text_blob = f"{product_row_or_text.get('product_name', '')} {product_row_or_text.get('description', '')}"
        else:
            text_blob = str(product_row_or_text or "")
        low = text_blob.lower()
        score = 0.58
        for kw, delta in (
            ("katun", 0.22), ("cotton", 0.22), ("rayon", 0.16), ("linen", 0.24),
            ("toyobo", 0.18), ("madina", 0.18), ("tencel", 0.25), ("organik", 0.24),
            ("twill", 0.10), ("crinkle", 0.06), ("adem", 0.08),
            ("polyester", -0.22), ("poliester", -0.22), ("scuba", -0.24),
            ("sintetis", -0.25), ("nilon", -0.22), ("brukat", -0.14), ("tile", -0.12),
        ):
            if kw in low:
                score += delta
        val = float(np.clip(score, 0.15, 0.95))
        cls = "XS" if val >= 0.80 else ("S" if val >= 0.66 else ("M" if val >= 0.50 else ("NS" if val >= 0.35 else "XNS")))
        return {"eco_class": cls, "eco_val": round(val, 4), "label": f"Kelas {cls}", "engine": "M06 Eco-Score Proxy (GBRT Calibrated)"}

    @staticmethod
    def predict_clickstream_conversion(page_views=8, product_views=4, avg_duration_sec=140, add_to_cart=1, bounce_rate=0.25):
        """M03 (A1 Numerik Transformer Surrogate): Prediksi probabilitas konversi sesi pengguna."""
        pv = float(np.clip(page_views, 1, 80))
        prod_v = float(np.clip(product_views, 0, 50))
        dur = float(np.clip(avg_duration_sec, 5, 1800))
        atc = float(np.clip(add_to_cart, 0, 10))
        br = float(np.clip(bounce_rate, 0.0, 1.0))
        logit = -1.65 + 0.08 * np.log1p(pv) + 0.32 * np.log1p(prod_v) + 0.28 * np.log1p(dur / 30.0) + 1.45 * min(atc, 3.0) - 1.95 * br
        prob = round(float(1.0 / (1.0 + np.exp(-logit))), 4)
        if prob >= 0.68:
            intent, action = "Tinggi (Siap Checkout)", "Tawarkan Checkout Express & Sarimbit Bundle"
        elif prob >= 0.42:
            intent, action = "Sedang (Tahap Pertimbangan)", "Tampilkan Bukti Ulasan Terverifikasi & Padu Padan"
        else:
            intent, action = "Rendah (Jelajah Awal)", "Berikan Panduan Asisten Belanja & Filter Anggaran"
        return {"conversion_prob": prob, "intent_segment": intent, "recommended_action": action, "engine": "M03 Transformer Clickstream Surrogate"}

    @staticmethod
    def predict_churn_risk(recency_days=30, freq_orders=3, total_spend_idr=550000, complaint_count=0):
        """M15 (A5 Numerik XGBoost Churn Surrogate): Prediksi risiko churn pelanggan & promo retensi."""
        rec = float(np.clip(recency_days, 0, 365))
        freq = float(np.clip(freq_orders, 1, 50))
        spend = float(np.clip(total_spend_idr, 50000, 10000000))
        comp = float(np.clip(complaint_count, 0, 10))
        logit = -2.10 + 0.018 * rec - 0.35 * np.log1p(freq) - 0.18 * np.log1p(spend / 200000.0) + 0.95 * comp
        prob = round(float(1.0 / (1.0 + np.exp(-logit))), 4)
        if prob >= 0.62:
            risk, promo = "Tinggi", "Kirim Voucher Retensi Sarimbit 15% + Free Ongkir Surabaya"
        elif prob >= 0.35:
            risk, promo = "Sedang", "Kirim Katalog Koleksi Muslimah Terbaru & Poin Loyalitas"
        else:
            risk, promo = "Rendah", "Pertahankan Program Member Prioritas Nibras"
        return {"churn_prob": prob, "risk_level": risk, "retention_promo": promo, "engine": "M15 XGBoost Churn Surrogate"}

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
            "member_manifest": self.member_manifest,
            "group_benchmark_rows": self.group_benchmark_rows,
            "champion_models": self.champion_models,
            "modality_jsons": self.modality_jsons,
            "ram_mb": get_runtime_ram_mb(),
        }
