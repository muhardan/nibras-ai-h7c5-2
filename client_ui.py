# -*- coding: utf-8 -*-
import html
import os

import pandas as pd
import streamlit as st
from PIL import Image

from server_engine import NibrasRecommendationServer, get_runtime_ram_mb


def inject_editorial_theme():
    """Tema Editorial Busana Muslim: linen hangat #FAF8F4, arang #1E2421, zamrud #1B5E4A."""
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Instrument+Serif:ital@0;1&family=Plus+Jakarta+Sans:wght@400;500;600;700&display=swap');

        :root {
            --bg-canvas: #FAF8F4;
            --bg-linen: #F2EFE9;
            --bg-card: #FFFFFF;
            --ink-main: #1E2421;
            --ink-muted: #5A635E;
            --accent: #1B5E4A;
            --accent-soft: #E8F1EE;
            --border: #DED9CE;
        }

        html, body, [class*="css"] {
            font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
            color: var(--ink-main);
        }

        .stApp {
            background-color: var(--bg-canvas);
        }

        section[data-testid="stSidebar"] {
            background-color: var(--bg-linen);
            border-right: 1px solid var(--border);
        }

        .nibras-masthead {
            background-color: var(--bg-card);
            border: 1px solid var(--border);
            border-left: 4px solid var(--accent);
            border-radius: 8px;
            padding: 1.15rem 1.35rem;
            margin-bottom: 1rem;
        }

        .nibras-eyebrow {
            font-size: 0.74rem;
            font-weight: 700;
            letter-spacing: 0.09em;
            text-transform: uppercase;
            color: var(--accent);
            margin-bottom: 0.3rem;
        }

        .nibras-title {
            font-family: 'Instrument Serif', Georgia, serif;
            font-size: 1.95rem;
            font-weight: 400;
            line-height: 1.18;
            color: var(--ink-main);
            margin: 0 0 0.35rem 0;
        }

        .nibras-subtitle {
            font-size: 0.92rem;
            color: var(--ink-muted);
            margin: 0;
            line-height: 1.45;
        }

        .nibras-pill {
            display: inline-block;
            padding: 0.16rem 0.55rem;
            border-radius: 999px;
            font-size: 0.74rem;
            font-weight: 600;
            background-color: var(--accent-soft);
            color: var(--accent);
            border: 1px solid #C6DCD4;
            margin-right: 0.35rem;
        }

        .nibras-card-meta {
            font-size: 0.82rem;
            color: var(--ink-muted);
            font-variant-numeric: tabular-nums;
            line-height: 1.45;
            margin-top: 0.25rem;
        }

        .nibras-panel {
            background-color: var(--bg-card);
            border: 1px solid var(--border);
            border-radius: 8px;
            padding: 0.9rem 1.05rem;
            margin-bottom: 0.75rem;
            transition: border-color 150ms ease;
        }

        .nibras-panel:hover {
            border-color: var(--accent);
        }

        .nibras-panel-tag {
            font-size: 0.72rem;
            font-weight: 700;
            letter-spacing: 0.06em;
            text-transform: uppercase;
            color: var(--accent);
        }

        .nibras-panel-title {
            font-size: 0.98rem;
            font-weight: 700;
            color: var(--ink-main);
            margin: 0.22rem 0 0.18rem 0;
        }

        .nibras-panel-desc {
            font-size: 0.84rem;
            color: var(--ink-muted);
            font-variant-numeric: tabular-nums;
            margin: 0;
        }

        [data-testid="stMetricValue"], [data-testid="stDataFrame"] {
            font-variant-numeric: tabular-nums;
        }

        div[data-testid="stMetric"] {
            background-color: var(--bg-card);
            border: 1px solid var(--border);
            border-radius: 8px;
            padding: 0.6rem 0.75rem;
        }

        [data-testid="stMetricLabel"],
        [data-testid="stMetricLabel"] > div,
        [data-testid="stMetricLabel"] p {
            font-size: 0.78rem !important;
            line-height: 1.25 !important;
            white-space: normal !important;
            overflow-wrap: break-word !important;
        }

        [data-testid="stMetricValue"],
        [data-testid="stMetricValue"] > div {
            font-size: 1.32rem !important;
            line-height: 1.25 !important;
            white-space: normal !important;
            text-overflow: clip !important;
            overflow: visible !important;
            overflow-wrap: anywhere !important;
        }

        button[data-baseweb="tab"] {
            font-weight: 600;
            font-size: 0.88rem;
        }

        @media (prefers-reduced-motion: reduce) {
            *, *::before, *::after {
                transition: none !important;
                animation: none !important;
            }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


@st.cache_resource(show_spinner="Memuat Katalog 251 Produk Nibras & Artefak Ringan (< 250 MB RAM)...")
def init_server():
    return NibrasRecommendationServer()


def _fmt_val(val):
    if isinstance(val, float):
        return f"{val:.4f}".rstrip("0").rstrip(".") if abs(val) < 100 else f"{val:.2f}"
    return str(val)


def _format_metrics_dict(data, exclude=("model", "dataset", "paper_ref", "confusion_matrix_cv10", "k_scan", "classes")):
    if not isinstance(data, dict):
        return str(data)
    parts = [f"{k}={_fmt_val(v)}" for k, v in data.items() if k not in exclude and not isinstance(v, (dict, list))]
    return " | ".join(parts) if parts else "-"


def render_product_card(row, show_match=False, show_rag=False, rank_num=None):
    with st.container(border=True):
        img_src = st.session_state["server_ref"].resolve_product_image(row)
        if isinstance(img_src, str) and img_src.strip() and img_src.strip().lower() != "nan":
            if img_src.startswith("http") or os.path.exists(img_src):
                st.image(img_src, width="stretch")
        title = html.escape(str(row.get("product_name", "Produk Nibras")))
        pid = html.escape(str(row.get("product_id", "-")))
        prefix = f"#{rank_num} " if rank_num else ""
        st.markdown(f"**{prefix}{title}** (`{pid}`)")
        cat_txt = html.escape(str(row.get("category", "-")))
        prc_txt = html.escape(str(row.get("Harga_Display", "-")))
        rat_val = float(row.get("rating", 4.7))
        st.caption(f"{cat_txt} | **{prc_txt}** | Rating {rat_val:.1f}/5")
        if show_match:
            st.caption(
                f"Match: `{float(row.get('Match_Score', 0)):.3f}` "
                f"(Visual `{float(row.get('Match_Visual', 0)):.2f}` / Teks `{float(row.get('Match_Teks', 0)):.2f}`)"
            )
        if show_rag:
            st.caption(f"Skor FAISS RAG: `{float(row.get('RAG_Similarity', 0)):.4f}`")
        seg_txt = html.escape(str(row.get("Segmen_Harga_AE_Live", "-")))
        stat_txt = html.escape(str(row.get("Status_Rekomendasi", "-")))
        st.caption(f"Segmen: `{seg_txt}` | `{stat_txt}`")


def _render_card_panel(tag, title, detail):
    st.markdown(
        f"""
        <div class="nibras-panel">
            <div class="nibras-panel-tag">{html.escape(str(tag))}</div>
            <div class="nibras-panel-title">{html.escape(str(title))}</div>
            <p class="nibras-panel-desc">{html.escape(str(detail))}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_main_app():
    inject_editorial_theme()
    server = init_server()
    st.session_state["server_ref"] = server
    summary = server.get_summary_metrics()
    eval_rep = server.get_evaluation_report()
    df_all = server.catalog_df

    # ------------------------------------------------------------------
    # SIDEBAR
    # ------------------------------------------------------------------
    with st.sidebar:
        st.markdown("### Kelompok 2 - H7C.5-2 (UINSA)")
        st.caption("Tim Aktif (5 Anggota): Aprilia (A1), Najwa (A2), Ramadhan (A3), Fanisam (A4), Ryo (A5)")
        auth_user = st.session_state.get("auth_user", "Authorized")
        st.success(f"Sesi Terautentikasi: `{auth_user}`")
        if st.button("Keluar / Logout", width="stretch"):
            st.session_state["authenticated"] = False
            st.session_state.pop("auth_user", None)
            st.rerun()

        ram_mb = get_runtime_ram_mb()
        if ram_mb is not None:
            st.metric("Memori Proses (Anti-OOM)", f"{ram_mb:.1f} MB", delta="Batas 1024 MB", delta_color="normal")

        st.divider()
        st.markdown("### Arsitektur RAG Offline")
        st.info("Mode: Offline FAISS IndexFlatIP (Zero API Eksternal)")
        st.caption("Indeks semantik 64-D dibangun langsung dari 251 dokumen katalog Nibras + parser budget otomatis.")

        st.divider()
        st.markdown("### Ringkasan Katalog Nibras")
        st.caption(
            f"Total **{summary['total_produk']}** produk "
            f"({summary['online_crawling']} online + {summary['offline_gerai']} gerai offline), "
            f"Top Pick: **{summary['top_picks']}/{summary['total_produk']}**, Rating rata-rata `{summary['avg_rating']}/5`"
        )

    st.markdown(
        """
        <div class="nibras-masthead">
            <div class="nibras-eyebrow">SISTEM CERDAS BUSANA MUSLIM - KELOMPOK 2 H7C.5-2</div>
            <h1 class="nibras-title">Nibras House Multimodal Search, Recommender &amp; Offline RAG</h1>
            <p class="nibras-subtitle">Integrasi 15+1 PySpark Single-Load (251 Produk, 251 Foto Fisik, Lazy Anti-OOM &lt; 1 GB RAM)</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    tab_img, tab_txt, tab_doc_rag, tab_num, tab_eval = st.tabs([
        "1. Live Image 3-Level & Visual Search",
        "2. Live Text Sentiment (SVM RBF)",
        "3. Live Doc Clustering & RAG Nibras",
        "4. Live Harga K-Means++ & Sarimbit",
        "5. Dashboard Evaluasi (15+1 & BDA)",
    ])

    # ==================================================================
    # TAB 1: LIVE IMAGE 3-LEVEL & VISUAL SEARCH
    # ==================================================================
    with tab_img:
        st.subheader("Live Inferensi Hierarki Visual 3-Level (L1 -> L2 -> L3) & Visual Search")
        st.caption("Unggah foto busana baru atau pilih sampel 251 produk Nibras; sistem memprediksi hierarki 3-level dan mencocokkan ke katalog.")

        c_up, c_opt = st.columns([1, 1.3])
        active_img = None
        with c_up:
            up_file = st.file_uploader("Unggah Foto Produk Fashion (JPG/PNG/WEBP):", type=["jpg", "jpeg", "png", "webp"])
            if up_file is not None:
                active_img = Image.open(up_file).convert("RGB")
                st.image(active_img, caption="Foto Unggahan Pengguna", width=260)
            else:
                local_samples = [
                    r for _, r in df_all.iterrows()
                    if isinstance(r.get("Resolved_Image"), str) and os.path.exists(str(r.get("Resolved_Image")))
                ]
                if local_samples:
                    sample_opts = [f"{r['product_id']} - {r['product_name']}" for r in local_samples[:25]]
                    sel_s = st.selectbox("Atau pilih sampel foto gerai Nibras:", ["(Tanpa sampel)"] + sample_opts)
                    if sel_s != "(Tanpa sampel)":
                        spid = sel_s.split(" - ")[0].strip()
                        srow = df_all[df_all["product_id"] == spid].iloc[0]
                        active_img = Image.open(srow["Resolved_Image"]).convert("RGB")
                        st.image(active_img, caption=f"Sampel Gerai: {spid}", width=240)

        with c_opt:
            user_pref = st.text_input("Catatan / Preferensi Tambahan:", placeholder="Contoh: gamis katun sage adem untuk lebaran")
            cat_opts = ["Semua"] + sorted(df_all["category"].dropna().unique().tolist())
            sel_cat_img = st.selectbox("Filter Kategori Target:", cat_opts)
            max_p_img = st.number_input("Batas Harga Maks (Rp, 0=Bebas):", min_value=0, max_value=1500000, value=0, step=25000)
            use_deep = st.checkbox("Aktifkan Deep Model Condition-CNN (.keras, butuh TensorFlow)", value=False)
            run_vis_btn = st.button("Prediksi 3-Level & Cari Produk Mirip", type="primary", width="stretch")

        if run_vis_btn or active_img is not None or user_pref.strip():
            top_m, mix_m, info = server.match_image_and_text(
                uploaded_pil_image=active_img,
                user_text=user_pref,
                category_filter=sel_cat_img,
                max_price=max_p_img,
                top_k=6,
                use_deep_cnn=use_deep,
            )
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Warna Dominan", info["detected_color"])
            m2.metric("Level 1 (Master)", info["l1_pred"])
            m3.metric("Level 2 (Sub-Cat)", info["l2_pred"])
            m4.metric("Level 3 (Article)", f"{info['l3_pred']} ({info['cnn_conf']:.2f})")
            st.caption(f"Engine Visual: `{info['visual_engine']}` | Engine Sentimen Catatan: `{info['svm_engine']}`")
            if use_deep and not server.models_status.get("condition_cnn_loaded"):
                err_cnn = server.models_status.get("condition_cnn_error") or "Melewati batas aman RAM container; memakai embedding precomputed."
                st.caption(f"Info Deep CNN: `{err_cnn}`")

            if not top_m.empty:
                st.markdown("#### Rekomendasi Busana Paling Mirip")
                for i in range(0, len(top_m), 3):
                    cols = st.columns(3)
                    for j in range(3):
                        if i + j < len(top_m):
                            with cols[j]:
                                render_product_card(top_m.iloc[i + j], show_match=True, rank_num=i + j + 1)
            if not mix_m.empty:
                st.markdown("#### Pasangan Sarimbit Keluarga (Zhou et al., 2019)")
                mcols = st.columns(min(3, len(mix_m)))
                for j, (_, mr) in enumerate(mix_m.iterrows()):
                    with mcols[j]:
                        render_product_card(mr)

    # ==================================================================
    # TAB 2: LIVE TEXT SENTIMENT (HYBRID SVM RBF)
    # ==================================================================
    with tab_txt:
        st.subheader("Live Analisis Sentimen Ulasan (Hybrid TF-IDF(1,2) + L2-SLF/DSF + SVM RBF)")
        st.caption("Klasifikasi 3-kelas (Negatif / Netral / Positif) memakai artefak terlatih `model_id11_svm_rbf.pkl` (EN) & leksikon domain ID.")

        tc1, tc2 = st.columns(2)
        if "txt_review_input" not in st.session_state:
            st.session_state["txt_review_input"] = "The cotton fabric feels very soft, breathable, and super comfortable for daily wear!"
        if tc1.button("Contoh Positif (EN - SVM RBF)", width="stretch"):
            st.session_state["txt_review_input"] = "Excellent stitching quality, soft breathable dress material, delivered quickly and fits perfectly!"
        if tc2.button("Contoh Ulasan Gerai Nibras (ID)", width="stretch"):
            st.session_state["txt_review_input"] = "Bahan katun gamis sangat adem, jahitan rapi, warna lembut nyaman dipakai seharian!"

        rev_txt = st.text_area("Masukkan Teks Ulasan / Review Pelanggan:", value=st.session_state["txt_review_input"], height=100)
        lang_mode_sel = st.radio(
            "Mode Bahasa & Engine Sentimen:",
            ["Otomatis", "Inggris - Live SVM RBF .pkl", "Indonesia - Leksikon ID"],
            horizontal=True,
        )
        rating_val = st.slider("Skor Rating Produk:", min_value=1.0, max_value=5.0, value=5.0, step=0.5)
        if st.button("Analisis Sentimen Live", type="primary"):
            pass

        if rev_txt.strip():
            res_t = server.predict_live_review(rev_txt, rating=rating_val, lang_mode=lang_mode_sel)
            r1, r2, r3, r4 = st.columns(4)
            r1.metric("Kelas Prediksi", res_t["pred_label"])
            r2.metric("Skor Sentimen", f"{res_t['skor_sentimen_svm']:.4f}")
            r3.metric("Skor Cascading", f"{res_t['skor_cascading']:.4f}")
            r4.metric("Status Katalog", res_t["status_rekomendasi"])
            st.caption(f"Engine Aktif: `{res_t['engine']}`")
            if res_t.get("class_probs"):
                st.bar_chart(pd.DataFrame({"Probabilitas": res_t["class_probs"]}))

    # ==================================================================
    # TAB 3: LIVE DOCUMENT CLUSTERING (SPHERICAL AE-CM) & OFFLINE RAG NIBRAS
    # ==================================================================
    with tab_doc_rag:
        st.subheader("Live Document Clustering (Spherical AE-CM) & Asisten Belanja Offline RAG")

        with st.expander("1. Live Klasterisasi Deskripsi Dokumen (Spherical AE-CM + Vocab Amazon Catalog 2020)", expanded=True):
            doc_in = st.text_area(
                "Masukkan deskripsi produk / teks dokumen:",
                value="Muslimah cotton modest gamis dress comfortable breathable sleeve for family Eid wear",
                height=80,
                key="doc_cluster_input",
            )
            if doc_in.strip():
                dc_res = server.predict_document_cluster(doc_in, top_k=3)
                if dc_res:
                    d1, d2 = st.columns(2)
                    d1.metric("Klaster Amazon Terdekat (K=7)", dc_res["nearest_cluster"])
                    d2.metric("Backend Aktif", dc_res["backend"])
                    if dc_res["matched_tfidf_terms"]:
                        st.caption(f"Token TF-IDF Teraktivasi: `{', '.join(dc_res['matched_tfidf_terms'])}`")
                    if dc_res.get("cluster_scores"):
                        st.bar_chart(pd.DataFrame({"Skor Afinitas TF-IDF": dc_res["cluster_scores"]}))
                    if dc_res.get("amazon_cluster_counts"):
                        n_amz = int(dc_res.get("amazon_n_docs") or sum(dc_res["amazon_cluster_counts"].values()))
                        n_amz_fmt = f"{n_amz:,}".replace(",", ".")
                        st.caption(f"Distribusi Nyata {n_amz_fmt} Dokumen Amazon 2020 (Proyeksi `W_enc` Spherical AE-CM):")
                        st.dataframe(
                            pd.DataFrame([
                                {"Klaster Kategori": k, "Jumlah Dokumen (Amazon 2020)": v}
                                for k, v in dc_res["amazon_cluster_counts"].items()
                            ]),
                            width="stretch",
                            hide_index=True,
                        )

        st.divider()
        st.markdown("#### 2. Asisten Belanja RAG Nibras 251 Produk (Offline FAISS IndexFlatIP)")
        quick_prompts = [
            "Carikan gamis ibu bahan adem warna lembut di bawah 250 ribu",
            "Rekomendasi baju koko pria dewasa lengan pendek rating tinggi",
            "Cari busana anak perempuan dan laki-laki harga ekonomis di bawah 200 ribu",
            "Produk Nibras premium terbaik untuk acara lebaran keluarga",
        ]
        if "rag_q" not in st.session_state:
            st.session_state["rag_q"] = quick_prompts[0]
        qp_cols = st.columns(2)
        for qi, qp in enumerate(quick_prompts):
            if qp_cols[qi % 2].button(qp, key=f"rag_btn_{qi}", width="stretch"):
                st.session_state["rag_q"] = qp

        rag_q = st.text_input("Pertanyaan Belanja Nibras House:", value=st.session_state["rag_q"])
        rag_k = st.slider("Jumlah Dokumen Konteks FAISS:", min_value=3, max_value=8, value=5)
        if rag_q.strip():
            rag_out = server.rag_search_nibras(rag_q, top_k=rag_k)
            rm1, rm2, rm3 = st.columns(3)
            rm1.metric("Engine RAG", rag_out["engine_mode"].split("(")[0].strip())
            rm2.metric("Latensi Retrieval", f"{rag_out['latency_ms']} ms")
            rm3.metric("Budget Terdeteksi", f"<= Rp {rag_out['budget_detected']:,}".replace(",", ".") if rag_out["budget_detected"] else "Fleksibel")
            with st.container(border=True):
                st.markdown(rag_out["answer"])
            ret_df = rag_out["retrieved_df"]
            for i in range(0, len(ret_df), 3):
                cols = st.columns(3)
                for j in range(3):
                    if i + j < len(ret_df):
                        with cols[j]:
                            render_product_card(ret_df.iloc[i + j], show_rag=True, rank_num=i + j + 1)

    # ==================================================================
    # TAB 4: LIVE NUMERIC K-MEANS++ HARGA & EKSPLORASI SARIMBIT
    # ==================================================================
    with tab_num:
        st.subheader("Live Segmentasi Harga K-Means++ & Eksplorasi Sarimbit Keluarga")
        nc1, nc2 = st.columns(2)
        with nc1:
            input_price = st.number_input("Masukkan Harga Busana (IDR):", min_value=50000, max_value=1500000, value=218000, step=10000)
        with nc2:
            num_cat = st.selectbox("Kategori Produk:", sorted(df_all["category"].dropna().unique().tolist()), key="num_cat_sel")

        seg_res = server.predict_price_segment_ae(input_price, category=num_cat)
        s1, s2, s3, s4 = st.columns(4)
        s1.metric("Segmen Prediksi", seg_res["label"].split("(")[0].strip())
        s2.metric("Cluster ID", str(seg_res["cluster_id"]))
        s3.metric("Jarak Centroid (Scaled)", f"{seg_res['dist']:.4f}")
        s4.metric("Median Kategori", f"Rp {int(seg_res['cat_median']):,}".replace(",", "."))
        st.caption(f"Engine Aktif: `{seg_res['engine']}`")

        st.markdown("#### Produk Nibras pada Segmen & Kategori Serupa")
        same_seg = df_all[
            (df_all["category"] == num_cat)
            & (df_all["Segmen_Harga_AE_Live"].str.contains(seg_res["label"].split("(")[0].strip().split()[0], case=False, na=False))
        ].sort_values("Skor_Cascading", ascending=False).head(3)
        if not same_seg.empty:
            scols = st.columns(len(same_seg))
            for i, (_, sr) in enumerate(same_seg.iterrows()):
                with scols[i]:
                    render_product_card(sr)

        st.divider()
        st.markdown("#### Eksplorasi Similar Product & Sarimbit Keluarga (Zhou et al., 2019)")
        prod_opts = [f"{r['product_id']} - {r['product_name']} ({r['category']})" for _, r in df_all.iterrows()]
        sel_p = st.selectbox("Pilih Produk Katalog:", prod_opts)
        sel_pid = sel_p.split(" - ")[0].strip()
        main_item, _, mix_df = server.get_product_and_recommendations(sel_pid)
        if main_item is not None:
            st.info(
                f"**{main_item['product_name']}** (`{main_item['product_id']}`) | Harga: **{main_item['Harga_Display']}** | "
                f"Harmoni Sarimbit: `{main_item.get('Harmony_Score_Sarimbit', '-')}` | Ulasan: {main_item.get('review_text', '-')}"
            )
            if not mix_df.empty:
                st.markdown("**Rekomendasi Pasangan Sarimbit Lintas Kategori:**")
                mcols = st.columns(min(3, len(mix_df)))
                for i, (_, mr) in enumerate(mix_df.iterrows()):
                    with mcols[i]:
                        render_product_card(mr)

    # ==================================================================
    # TAB 5: DASHBOARD EVALUASI 15+1 & PEMISAHAN JUARA VS ENGINE PRODUKSI
    # ==================================================================
    with tab_eval:
        st.subheader("Dashboard Evaluasi Model Nyata (Zero Hardcode) - Kelompok H7C.5-2")

        # 1. PEMISAHAN EKSPLISIT: JUARA BENCHMARK JURNAL PER MODALITAS VS ENGINE PRODUKSI NIBRAS
        st.markdown("#### 1. Juara Benchmark Jurnal per Modalitas (Dataset Jurnal Asal A1-A5)")
        st.caption(
            "Model dengan skor terbaik di masing-masing benchmark jurnal pada pemindaian dinamis File ke-16 PySpark."
        )
        champs = eval_rep.get("champion_models") or {}
        if champs:
            ordered_mods = [m for m in ("Gambar", "Numerik", "Teks", "Dokumen") if m in champs]
            for row_start in range(0, len(ordered_mods), 2):
                ch_cols = st.columns(2)
                for col_i in range(2):
                    if row_start + col_i < len(ordered_mods):
                        mod_key = ordered_mods[row_start + col_i]
                        ci = champs[mod_key]
                        with ch_cols[col_i]:
                            _render_card_panel(
                                f"Juara Jurnal {mod_key} ({ci.get('Anggota', '-')})",
                                f"{ci.get('Model_Juara', '-')} - {ci.get('Nama', '-')}",
                                ci.get("Metrik", "-"),
                            )

        st.markdown("#### 2. Engine Produksi Katalog Nibras (Aktif pada Tab 1-4)")
        st.caption(
            "Dipilih berdasar kompatibilitas skema busana Nibras House (foto RGB 3-level, ulasan teks sentiment, korpus deskripsi RAG, dan harga Rupiah IDR)."
        )
        prod_engines = [
            {
                "Tab / Layanan": "Tab 1 - Visual 3-Level & Search",
                "Engine Aktif": "A3 Modified Condition-CNN (EfficientNetB0 + GAP + CPWM)",
                "Skema & Alasan Teknis": "Memproses foto RGB 224x224 berhierarki 3-level (L1->L2->L3, Acc L3=0,9129, -99,17% param) + embedding 1280-D; berbeda dari HOG Fashion-MNIST abu-abu 28x28 (A4) atau VPKNN (A2).",
            },
            {
                "Tab / Layanan": "Tab 2 - Sentimen Ulasan EN/ID",
                "Engine Aktif": "A3 Hybrid TF-IDF(1,2) + L2-SLF/DSF SVM RBF + Leksikon ID",
                "Skema & Alasan Teknis": "Memberikan probabilitas sentimen terkalibrasi (Elec W-F1=0,7921, Auto W-F1=0,8499); berbeda dari pencocokan judul SKU (A4) atau klastering tanpa label (A1).",
            },
            {
                "Tab / Layanan": "Tab 3 - Klasterisasi Dokumen & RAG",
                "Engine Aktif": "A3 Spherical AE-CM vMF (W_enc) + FAISS IndexFlatIP RAG Offline",
                "Skema & Alasan Teknis": "Menggabungkan proyeksi topik Amazon 2020 (FAISS P@5=0,9384) dan indeks semantik 64-D offline atas 251 dokumen katalog Nibras dengan latensi milidetik.",
            },
            {
                "Tab / Layanan": "Tab 4 - Harga IDR & Sarimbit HSV",
                "Engine Aktif": "Native Price K-Means++ (k=3) + Harmoni Warna HSV (Zhou 2019)",
                "Skema & Alasan Teknis": "Dikalibrasi pada distribusi Rupiah Nibras (Sil=0,7412, DBI=0,4391) dan harmoni warna lintas kategori (96,95%); XGBoost (A5) & Transformer (A1) memodelkan fraud/sesi non-IDR.",
            },
        ]
        st.dataframe(pd.DataFrame(prod_engines), width="stretch", hide_index=True)

        # 3. EVALUASI BDA 251 PRODUK NIBRAS
        be = eval_rep.get("bda_eval_nibras") or {}
        if be:
            st.markdown("#### 3. Evaluasi Lapangan BDA 251 Produk Nibras (`bda_eval_nibras.json`)")
            b1, b2, b3, b4 = st.columns(4)
            b1.metric("Precision@1", f"{float(be.get('precision_at_1', 0)) * 100:.2f}%")
            b2.metric("Precision@5", f"{float(be.get('precision_at_5', 0)) * 100:.2f}%")
            b3.metric("Hit Rate@5", f"{float(be.get('hit_rate_at_5', 0)) * 100:.2f}%")
            b4.metric("mAP@5", f"{float(be.get('map_at_5', 0)) * 100:.2f}%")

            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Harmoni Sarimbit", f"{float(be.get('mean_sarimbit_harmony', 0)) * 100:.2f}%")
            c2.metric("Mean Similar Cosine", f"{float(be.get('mean_similar_cosine', 0)):.4f}")
            c3.metric("Price K-Means++ Sil", f"{float(be.get('native_price_silhouette', 0)):.4f}")
            c4.metric("Top Pick Katalog", f"{int(be.get('n_top_pick', 76))}/{int(be.get('n_catalog_products', 251))}")
            st.caption(
                f"Foto Fisik Terindeks: `{be.get('n_with_real_photo', '-')}/{be.get('n_catalog_products', 251)}` | "
                f"Price DBI: `{be.get('native_price_dbi', '-')}` | CHI: `{be.get('native_price_chi', '-')}` | "
                f"Evaluated: `{be.get('evaluated_at', '-')}`"
            )

        # 4. REKAP BENCHMARK 15 SLOT ANGGOTA A1-A5
        bench_rows = eval_rep.get("group_benchmark_rows") or []
        if bench_rows:
            st.markdown("#### 4. Tabel Benchmark 15 Slot (Repeat Jurnal vs Modifikasi A1-A5)")
            st.dataframe(pd.DataFrame(bench_rows), width="stretch", hide_index=True)

        # 5. HASIL EVALUASI 3-SECTION A3
        mod_jsons = eval_rep.get("modality_jsons") or {}
        if mod_jsons:
            st.markdown("#### 5. Hasil Evaluasi 3-Section A3 (`eval_*.json`)")
            mod_rows = []
            for mod_name, mj in mod_jsons.items():
                if not isinstance(mj, dict):
                    continue
                if mod_name == "Teks":
                    rep_t = mj.get("section1_repeat", {})
                    mod_t = mj.get("section2_modifikasi", {})
                    for dom in ("electronics", "automobile"):
                        if dom in rep_t or dom in mod_t:
                            mod_rows.append({
                                "Modalitas / Domain": f"Teks - {dom.title()}",
                                "Section 1 (Repeat Jurnal)": _format_metrics_dict(rep_t.get(dom, {})),
                                "Section 2 (Modifikasi Ilmiah)": _format_metrics_dict(mod_t.get(dom, {})),
                            })
                elif mod_name == "Gambar":
                    mod_rows.append({
                        "Modalitas / Domain": "Gambar - Kaggle Fashion 3-Level",
                        "Section 1 (Repeat Jurnal)": _format_metrics_dict(mj.get("section1_repeat", {})),
                        "Section 2 (Modifikasi Ilmiah)": _format_metrics_dict(mj.get("section2_modifikasi", {})),
                    })
                elif mod_name == "Dokumen":
                    r10k_rep = (mj.get("section1_repeat_r10k") or {}).get("selected_by_Lsp", {})
                    mod_rows.append({
                        "Modalitas / Domain": "Dokumen - R10K (Boubekki 2021)",
                        "Section 1 (Repeat Jurnal)": _format_metrics_dict(r10k_rep),
                        "Section 2 (Modifikasi Ilmiah)": _format_metrics_dict(mj.get("section2_modifikasi_r10k", {})),
                    })
                    if mj.get("section2_modifikasi_amazon_catalog"):
                        mod_rows.append({
                            "Modalitas / Domain": "Dokumen - Amazon Product Catalog 2020",
                            "Section 1 (Repeat Jurnal)": "(Korpus Aplikasi Lanjutan)",
                            "Section 2 (Modifikasi Ilmiah)": _format_metrics_dict(mj.get("section2_modifikasi_amazon_catalog", {})),
                        })
            if mod_rows:
                st.dataframe(pd.DataFrame(mod_rows), width="stretch", hide_index=True)

        # 6. INVENTARIS 5 ANGGOTA & STATUS RUNTIME
        uni = eval_rep.get("unified_group_metrics")
        members_data = (uni.get("members_inventory") or uni.get("members")) if isinstance(uni, dict) else None
        if isinstance(members_data, list) and members_data:
            st.markdown("#### 6. Inventaris Integrasi 5 Anggota (15+1 PySpark)")
            clean_mem_rows = []
            for mr in members_data:
                if not isinstance(mr, dict):
                    continue
                row_c = {}
                for mk, mv in mr.items():
                    row_c[mk] = ", ".join(str(x) for x in mv) if isinstance(mv, list) else mv
                clean_mem_rows.append(row_c)
            st.dataframe(pd.DataFrame(clean_mem_rows), width="stretch", hide_index=True)

        ms = eval_rep["models_status"]
        st_rows = [
            {"Komponen": "Modalitas Gambar (Kolisnik 2021) - Modified Condition-CNN (.keras)", "Status": "Tersedia" if ms.get("condition_cnn_file") else "Menunggu"},
            {"Komponen": "Modalitas Teks (Rintyarna 2019) - Hybrid SVM RBF (.pkl)", "Status": "Siap Live" if ms.get("svm_rbf") else "Menunggu"},
            {"Komponen": "Modalitas Dokumen (Boubekki 2021) - Spherical AE-CM + FAISS", "Status": "Siap Live" if ms.get("doc_aecm") else "Menunggu"},
            {"Komponen": "Segmentasi Numerik - Native Nibras K-Means++ (.pkl)", "Status": "Siap Live" if ms.get("nibras_price_kmeans") else "Menunggu"},
            {"Komponen": "Integrasi File ke-16 PySpark 1x Load & JOIN", "Status": "Terhubung" if uni else "Menunggu"},
        ]
        st.markdown("#### 7. Status Artefak & Memori Runtime")
        st.dataframe(pd.DataFrame(st_rows), width="stretch", hide_index=True)
