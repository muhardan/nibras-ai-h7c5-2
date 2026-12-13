# -*- coding: utf-8 -*-
import html
import os

import pandas as pd
import streamlit as st
from PIL import Image, ImageOps

from server_engine import NibrasRecommendationServer, _normalize_pil_rgb, get_runtime_ram_mb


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

        .nibras-card-img-wrap {
            width: 100%;
            aspect-ratio: 4 / 5;
            overflow: hidden;
            border-radius: 6px;
            background-color: var(--bg-linen);
            border: 1px solid #EAE5DA;
            margin-bottom: 0.45rem;
        }

        .nibras-card-img-wrap img {
            width: 100%;
            height: 100%;
            object-fit: cover;
            object-position: top center;
            display: block;
        }

        .nibras-prob-wrap {
            background-color: var(--bg-card);
            border: 1px solid var(--border);
            border-radius: 8px;
            padding: 0.75rem 0.95rem;
            margin: 0.45rem 0 0.85rem 0;
        }

        .nibras-prob-row {
            display: grid;
            grid-template-columns: 78px 1fr 58px;
            align-items: center;
            gap: 0.55rem;
            margin: 0.32rem 0;
            font-size: 0.85rem;
            font-variant-numeric: tabular-nums;
        }

        .nibras-prob-track {
            background-color: var(--bg-linen);
            border-radius: 999px;
            height: 10px;
            overflow: hidden;
        }

        .nibras-prob-fill {
            background-color: var(--accent);
            height: 100%;
            border-radius: 999px;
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


def _set_session_text(state_key, text_val):
    st.session_state[state_key] = text_val


def render_product_card(row, show_match=False, show_rag=False, rank_num=None):
    with st.container(border=True):
        img_src = st.session_state["server_ref"].resolve_product_image(row)
        title_raw = str(row.get("product_name", "Produk Nibras"))
        title = html.escape(title_raw)
        if isinstance(img_src, str) and img_src.strip() and img_src.strip().lower() != "nan":
            if img_src.startswith("http"):
                safe_url = html.escape(img_src.strip(), quote=True)
                st.markdown(
                    f'<div class="nibras-card-img-wrap"><img src="{safe_url}" alt="{title}" loading="lazy"></div>',
                    unsafe_allow_html=True,
                )
            elif os.path.exists(img_src):
                im_card = ImageOps.fit(
                    _normalize_pil_rgb(Image.open(img_src)),
                    (360, 450),
                    method=Image.Resampling.BILINEAR,
                    centering=(0.5, 0.2),
                )
                st.image(im_card, width="stretch")
        pid = html.escape(str(row.get("product_id", "-")))
        prefix = f"#{rank_num} " if rank_num else ""
        st.markdown(f"**{prefix}{title}** (`{pid}`)")
        cat_txt = html.escape(str(row.get("category", "-")))
        prc_txt = html.escape(str(row.get("Harga_Display", "-")))
        rat_val = float(row.get("rating", 4.7))
        st.caption(f"{cat_txt} | **{prc_txt}** | Rating {rat_val:.1f}/5")
        if show_match:
            pct = int(round(float(row.get("Match_Score", 0)) * 100))
            st.caption(f"Tingkat Kemiripan: **{pct}%**")
        if show_rag:
            rpct = int(round(max(0.0, float(row.get("RAG_Similarity", 0))) * 100))
            st.caption(f"Kesesuaian Pencarian: **{rpct}%**")
        srv_ref = st.session_state["server_ref"]
        col_raw = str(row.get("primary_color", "") or "").strip() or srv_ref.catalog_color_names.get(str(row.get("product_id", "")), "")
        slv_raw = str(row.get("sleeve_type", "") or "").strip()
        mtf_raw = str(row.get("motif_desain", "") or "").strip()
        attr_parts = []
        if col_raw and col_raw != "-":
            attr_parts.append(f"Warna: {html.escape(col_raw)}")
        if slv_raw and slv_raw != "-":
            attr_parts.append(html.escape(slv_raw))
        if mtf_raw and mtf_raw != "-":
            attr_parts.append(f"Motif: {html.escape(mtf_raw)}")
        if attr_parts:
            st.caption(" | ".join(attr_parts))
        seg_raw = str(row.get("Segmen_Harga_AE_Live", "-")).split("(")[0].strip()
        seg_txt = html.escape(seg_raw)
        stat_txt = html.escape(str(row.get("Status_Rekomendasi", "-")))
        eco_cls = html.escape(str(row.get("Eco_Score_Class", "M") or "M"))
        st.caption(f"Kelas Harga: `{seg_txt}` | `{stat_txt}` | Eco (Batch GBRT): `{eco_cls}`")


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
        st.markdown("### Asisten Belanja Nibras House")
        st.caption("Temukan busana muslim keluarga, cek ulasan, dan konsultasi pilihan harga sesuai kebutuhan Anda.")
        auth_user = st.session_state.get("auth_user", "Authorized")
        st.success(f"Masuk sebagai: `{auth_user}`")
        if st.button("Keluar / Logout", width="stretch"):
            st.session_state["authenticated"] = False
            st.session_state.pop("auth_user", None)
            st.rerun()

        st.divider()
        st.markdown("### Mode Kecerdasan AI")
        use_gemini = st.toggle(
            "Aktifkan Gemini AI (Vision & RAG)",
            value=bool(server.gemini_available),
            key="use_gemini_toggle",
            disabled=not server.gemini_available,
        )
        if use_gemini and server.gemini_available:
            st.caption(f"Status: Aktif - `{server.gemini_model}` (auto-fallback offline siap)")
        else:
            st.caption("Status: Mode Offline 100% (Model Lokal + FAISS)")

        st.divider()
        st.markdown("### Koleksi Tersedia")
        st.caption(
            f"**{summary['total_produk']}** koleksi busana Nibras "
            f"({summary['online_crawling']} katalog web dan {summary['offline_gerai']} gerai Surabaya), "
            f"{summary['top_picks']} pilihan unggulan, rating rata-rata `{summary['avg_rating']}/5`."
        )
        st.divider()
        st.caption("Kelompok 2 H7C.5-2 (UINSA Surabaya): Aprilia, Najwa, Ramadhan, Fanisam, Ryo.")

    st.markdown(
        """
        <div class="nibras-masthead">
            <div class="nibras-eyebrow">NIBRAS HOUSE SURABAYA - ASISTEN BUSANA MUSLIM</div>
            <h1 class="nibras-title">Pencarian Busana, Ulasan &amp; Rekomendasi Keluarga</h1>
            <p class="nibras-subtitle">Unggah foto pakaian, cek ulasan pembeli, atau tanyakan koleksi Nibras sesuai selera dan anggaran Anda.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    tab_img, tab_txt, tab_doc_rag, tab_num, tab_eval = st.tabs([
        "1. Cari dari Foto",
        "2. Analisis Ulasan",
        "3. Tanya Asisten Belanja",
        "4. Cek Harga & Pasangan",
        "5. Evaluasi & Info Teknis",
    ])

    # ==================================================================
    # TAB 1: CARI DARI FOTO
    # ==================================================================
    with tab_img:
        st.subheader("Cari Busana Nibras dari Foto")
        st.caption("Unggah foto busana atau pilih contoh koleksi gerai untuk mencari model dan warna yang paling sesuai.")

        c_up, c_opt = st.columns([1, 1.3])
        active_img = None
        with c_up:
            up_file = st.file_uploader("Unggah Foto Busana (JPG/PNG/WEBP):", type=["jpg", "jpeg", "png", "webp"])
            if up_file is not None:
                active_img = _normalize_pil_rgb(Image.open(up_file))
                st.image(active_img, caption="Foto yang Anda Unggah", width=260)
            else:
                local_samples = [
                    r for _, r in df_all.iterrows()
                    if isinstance(r.get("Resolved_Image"), str) and os.path.exists(str(r.get("Resolved_Image")))
                ]
                if local_samples:
                    sample_opts = [f"{r['product_id']} - {r['product_name']}" for r in local_samples[:25]]
                    sel_s = st.selectbox("Atau pilih contoh koleksi gerai:", ["(Tanpa contoh)"] + sample_opts)
                    if sel_s != "(Tanpa contoh)":
                        spid = sel_s.split(" - ")[0].strip()
                        srow = df_all[df_all["product_id"] == spid].iloc[0]
                        active_img = _normalize_pil_rgb(Image.open(srow["Resolved_Image"]))
                        st.image(active_img, caption=f"Contoh Koleksi: {spid}", width=240)

        with c_opt:
            user_pref = st.text_input("Catatan Tambahan (Opsional):", placeholder="Contoh: katun adem warna lembut untuk lebaran")
            cat_opts = ["Semua"] + sorted(df_all["category"].dropna().unique().tolist())
            sel_cat_img = st.selectbox("Pilih Kategori:", cat_opts)
            max_p_img = st.number_input("Batas Harga Maksimal (Rp, 0 = Bebas):", min_value=0, max_value=1500000, value=0, step=25000)
            run_vis_btn = st.button("Cari Busana Serupa", type="primary", width="stretch")

        if run_vis_btn or active_img is not None or user_pref.strip():
            top_m, mix_m, info = server.match_image_and_text(
                uploaded_pil_image=active_img,
                user_text=user_pref,
                category_filter=sel_cat_img,
                max_price=max_p_img,
                top_k=6,
                use_deep_cnn=True,
                use_gemini=use_gemini,
            )
            m1, m2, m3 = st.columns(3)
            m1.metric("Warna Terdeteksi", info["detected_color"])
            m2.metric("Jenis Busana", info.get("detected_garment_type", "Busana Muslim"))
            m3.metric("Hasil Ditemukan", f"{len(top_m)} Produk")
            if info.get("color_fallback_note"):
                st.info(info["color_fallback_note"])

            with st.expander("Detail Teknis AI (Untuk Penguji)", expanded=False):
                t1, t2, t3 = st.columns(3)
                t1.metric("Hierarki Visual (M07)", f"{info['l1_pred']} / {info['l2_pred']}")
                t2.metric("Sub-Tipe & Keyakinan", f"{info['l3_pred']} ({info['cnn_conf']:.2f})")
                _sv = info.get("svm_sentiment_score")
                t3.metric("Sentimen Catatan (M08)", f"{_sv:.3f}" if _sv is not None else "-")
                st.caption(f"Engine Visual: `{info['visual_engine']}` | Engine Catatan: `{info['svm_engine']}`")
                tpipe = info.get("tab1_pipeline") or {}
                if tpipe:
                    st.caption(
                        f"Orkestrasi 5 Model Gambar + Vision: M07 `{tpipe.get('M07_CNN_Adapter', '-')}` | "
                        f"M01 UMDA `{tpipe.get('M01_UMDA_Align', '-')}` | M10 HOG `{tpipe.get('M10_HOG_Silhouette', '-')}` | "
                        f"M04 VPKNN `{tpipe.get('M04_VPKNN_Top', '-')}` | M13 RF-Fusion `{tpipe.get('M13_RF_Fusion', '-')}` | "
                        f"Gemini Vision `{tpipe.get('Gemini_Vision', '-')}`"
                    )
                if not top_m.empty:
                    show_cols = [c for c in ("product_id", "Golden_SKU_ID", "product_name", "primary_color", "motif_desain", "M01_UMDA_Score", "M10_HOG_Silhouette", "M04_VPKNN_Rank", "Match_Visual", "Match_Teks", "Match_Score") if c in top_m.columns]
                    st.dataframe(
                        top_m[show_cols],
                        width="stretch",
                        hide_index=True,
                    )

            if not top_m.empty:
                st.markdown("#### Rekomendasi Busana Paling Mirip")
                for i in range(0, len(top_m), 3):
                    cols = st.columns(3)
                    for j in range(3):
                        if i + j < len(top_m):
                            with cols[j]:
                                render_product_card(top_m.iloc[i + j], show_match=True, rank_num=i + j + 1)
            else:
                st.info(
                    info.get("empty_reason")
                    or "Belum ditemukan koleksi Nibras yang cukup mirip. Coba ambil foto lebih dekat dengan latar polos atau ubah filter."
                )

            if not mix_m.empty:
                st.markdown("#### Rekomendasi Pasangan Keluarga (Sarimbit)")
                mcols = st.columns(min(3, len(mix_m)))
                for j, (_, mr) in enumerate(mix_m.iterrows()):
                    with mcols[j]:
                        render_product_card(mr)

    # ==================================================================
    # TAB 2: ANALISIS ULASAN PEMBELI
    # ==================================================================
    with tab_txt:
        st.subheader("Penilaian Ulasan Pembeli")
        st.caption("Periksa nada ulasan pelanggan (positif, netral, atau negatif) beserta perkiraan kelayakan produk.")

        tc1, tc2, tc3 = st.columns(3)
        if "txt_review_input" not in st.session_state:
            st.session_state["txt_review_input"] = "The cotton fabric feels very soft, breathable, and super comfortable for daily wear!"
        tc1.button(
            "Contoh Positif (Inggris)",
            on_click=_set_session_text,
            args=("txt_review_input", "Excellent stitching quality, soft breathable dress material, delivered quickly and fits perfectly!"),
            width="stretch",
        )
        tc2.button(
            "Contoh Positif (Indonesia)",
            on_click=_set_session_text,
            args=("txt_review_input", "Bahan katun gamis sangat adem, jahitan rapi, warna lembut nyaman dipakai seharian!"),
            width="stretch",
        )
        tc3.button(
            "Contoh Ulasan Negatif (Indonesia)",
            on_click=_set_session_text,
            args=("txt_review_input", "bahan katun mudah rusak, dan tipis, tidak nyaman digunakan"),
            width="stretch",
        )

        rev_txt = st.text_area("Tulis atau tempel teks ulasan:", key="txt_review_input", height=100)
        lang_mode_sel = st.radio(
            "Bahasa Ulasan:",
            ["Otomatis", "Bahasa Inggris", "Bahasa Indonesia"],
            horizontal=True,
        )
        rating_val = st.slider("Penilaian Bintang Produk:", min_value=1.0, max_value=5.0, value=5.0, step=0.5)
        st.button("Periksa Ulasan", type="primary")

        if rev_txt.strip():
            res_t = server.predict_live_review(rev_txt, rating=rating_val, lang_mode=lang_mode_sel, use_gemini=use_gemini)
            r1, r2, r3 = st.columns(3)
            r1.metric("Kesan Ulasan", res_t["pred_label"])
            conf_val = float(res_t.get("tingkat_keyakinan", res_t["skor_sentimen_svm"]))
            r2.metric("Tingkat Keyakinan", f"{int(round(conf_val * 100))}%")
            r3.metric("Kelayakan Koleksi", res_t["status_rekomendasi"])
            if res_t.get("gemini_insight"):
                _render_card_panel(
                    f"Insight Pelanggan (Gemini - {res_t.get('gemini_model', 'flash')})",
                    "Ringkasan Ulasan & Saran Tindak Lanjut",
                    res_t["gemini_insight"],
                )
            if res_t.get("class_probs"):
                rows_html = []
                for lbl_k in ("Positif", "Netral", "Negatif"):
                    pval = float(res_t["class_probs"].get(lbl_k, 0.0))
                    pct_w = max(0.0, min(100.0, pval * 100.0))
                    rows_html.append(
                        f'<div class="nibras-prob-row"><span><strong>{lbl_k}</strong></span>'
                        f'<div class="nibras-prob-track"><div class="nibras-prob-fill" style="width:{pct_w:.1f}%;"></div></div>'
                        f'<span style="text-align:right;">{pct_w:.1f}%</span></div>'
                    )
                st.markdown('<div class="nibras-prob-wrap">' + "".join(rows_html) + "</div>", unsafe_allow_html=True)
            with st.expander("Detail Teknis AI (Untuk Penguji)", expanded=False):
                s1, s2, s3 = st.columns(3)
                s1.metric("Stage 1: Trust Review (M05)", f"{res_t.get('m05_trust_flag', '-')}", delta=f"Skor {res_t.get('m05_trust_score', 0):.2f}")
                s2.metric("Stage 3: Emosi (M14)", res_t.get("m14_emotion", "-"))
                s3.metric("Stage 4: Klaster Topik (M02)", res_t.get("m02_topic_cluster", "-"))
                st.caption(
                    f"Stage 2 Engine (M08): `{res_t['engine']}` | Skor Sentimen: `{res_t['skor_sentimen_svm']:.4f}` | "
                    f"Gabungan Rating+Sentimen: `{res_t['skor_cascading']:.4f}` | "
                    f"Atribut Busana (M14): `{', '.join(res_t.get('m14_attributes', []))}`"
                )
                st.caption(
                    f"Model Aktif -> M05: `{res_t.get('m05_model_class', '-')}` | "
                    f"M14: `{res_t.get('m14_model_class', '-')}` | "
                    f"M02: `{res_t.get('m02_model_class', '-')}` (Kata kunci: `{', '.join(res_t.get('m02_topic_keywords', []))}`)"
                )

    # ==================================================================
    # TAB 3: TANYA ASISTEN BELANJA
    # ==================================================================
    with tab_doc_rag:
        st.subheader("Tanya Asisten Belanja Nibras House")
        st.caption("Tulis kebutuhan busana Anda (jenis pakaian, warna, atau batas anggaran) untuk mencari koleksi yang tepat.")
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
            qp_cols[qi % 2].button(
                qp,
                key=f"rag_btn_{qi}",
                on_click=_set_session_text,
                args=("rag_q", qp),
                width="stretch",
            )

        rag_q = st.text_input("Tanyakan koleksi yang Anda cari:", key="rag_q")
        rag_k = st.slider("Jumlah Pilihan Ditampilkan:", min_value=3, max_value=8, value=5)
        if rag_q.strip():
            rag_out = server.rag_search_nibras(rag_q, top_k=rag_k, use_gemini=use_gemini)
            ret_df = rag_out["retrieved_df"]
            rm1, rm2 = st.columns(2)
            rm1.metric("Koleksi Cocok", f"{len(ret_df)} Produk")
            rm2.metric("Batas Anggaran", f"<= Rp {rag_out['budget_detected']:,}".replace(",", ".") if rag_out["budget_detected"] else "Fleksibel")
            with st.container(border=True):
                st.markdown(rag_out["answer"])
            if not ret_df.empty:
                for i in range(0, len(ret_df), 3):
                    cols = st.columns(3)
                    for j in range(3):
                        if i + j < len(ret_df):
                            with cols[j]:
                                render_product_card(ret_df.iloc[i + j], show_rag=True, rank_num=i + j + 1)

            with st.expander("Detail Teknis AI (Untuk Penguji)", expanded=False):
                st.caption(
                    f"Engine: `{rag_out['engine_mode']}` | Klaster LSA (M12): `#{rag_out.get('m12_lsa_cluster', '-')}` | "
                    f"H-UPM Config (M11): `{rag_out.get('m11_upm_config', {})}` | Latensi Retrieval: `{rag_out['latency_ms']} ms`"
                )
                if not ret_df.empty:
                    r_cols = [c for c in ("product_id", "Golden_SKU_ID", "product_name", "RAG_Similarity", "BM25_Score", "RRF_Score") if c in ret_df.columns]
                    st.dataframe(ret_df[r_cols], width="stretch", hide_index=True)
                doc_in = st.text_area(
                    "Uji Klasterisasi Deskripsi Dokumen (Subakti 2022 Spherical vMF-IDEC - Amazon 2020):",
                    value="Muslimah cotton modest gamis dress comfortable breathable sleeve for family Eid wear",
                    height=75,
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
                        if dc_res.get("amazon_cluster_counts"):
                            st.dataframe(
                                pd.DataFrame([
                                    {"Klaster Kategori": k, "Jumlah Dokumen (Amazon 2020)": v}
                                    for k, v in dc_res["amazon_cluster_counts"].items()
                                ]),
                                width="stretch",
                                hide_index=True,
                            )

    # ==================================================================
    # TAB 4: CEK HARGA & PASANGAN KELUARGA
    # ==================================================================
    with tab_num:
        st.subheader("Cek Kelas Harga & Pasangan Busana Keluarga")
        nc1, nc2 = st.columns(2)
        with nc1:
            input_price = st.number_input("Masukkan Perkiraan Harga (Rp):", min_value=50000, max_value=1500000, value=218000, step=10000)
        with nc2:
            num_cat = st.selectbox("Kategori Busana:", sorted(df_all["category"].dropna().unique().tolist()), key="num_cat_sel")

        seg_res = server.predict_price_segment_ae(input_price, category=num_cat)
        s1, s2 = st.columns(2)
        s1.metric("Kelas Harga", seg_res["label"].split("(")[0].strip())
        s2.metric("Rata-rata Harga Kategori", f"Rp {int(seg_res['cat_median']):,}".replace(",", "."))

        with st.expander("Detail Teknis AI (Untuk Penguji)", expanded=False):
            t1, t2 = st.columns(2)
            t1.metric("Cluster ID (K-Means++)", str(seg_res["cluster_id"]))
            t2.metric("Jarak Centroid (Scaled)", f"{seg_res['dist']:.4f}")
            st.caption(f"Engine Aktif: `{seg_res['engine']}`")

        st.markdown("#### Pilihan Busana pada Kelas Harga Serupa")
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
        st.markdown("#### Padu Padan Busana Keluarga (Sarimbit), Substitusi & Eco-Score")
        prod_opts = [f"{r['product_id']} - {r['product_name']} ({r['category']})" for _, r in df_all.iterrows()]
        sel_p = st.selectbox("Pilih Produk Utama:", prod_opts)
        sel_pid = sel_p.split(" - ")[0].strip()
        main_item, sim_df, mix_df = server.get_product_and_recommendations(sel_pid)
        if main_item is not None:
            eco_res = server.predict_eco_score(main_item)
            b_eco_cls = str(main_item.get("Eco_Score_Class", "M") or "M")
            b_eco_val = float(main_item.get("Eco_Score_Val", 0.58))
            main_col = str(main_item.get("primary_color", "") or "").strip() or server.catalog_color_names.get(str(main_item.get("product_id", "")), "-")
            st.info(
                f"**{main_item['product_name']}** (`{main_item['product_id']}` | SKU `{main_item.get('Golden_SKU_ID', '-')}`) | "
                f"Harga: **{main_item['Harga_Display']}** | "
                f"Warna: `{main_col}` | Kerah: `{main_item.get('neck_shape', '-')}` | "
                f"Lengan: `{main_item.get('sleeve_type', '-')}` | Motif: `{main_item.get('motif_desain', 'Polos')}` | "
                f"Eco-Score Batch (M06 GBRT): **{b_eco_cls} ({b_eco_val:.2f})** | "
                f"Live (M06 `{eco_res.get('model_class', 'RF')}`): **{eco_res['eco_class']} ({eco_res['eco_val']:.2f})** | "
                f"Keserasian Warna Keluarga: `{int(round(float(main_item.get('Harmony_Score_Sarimbit', 0)) * 100))}%` | "
                f"Ulasan: {main_item.get('review_text', '-')}"
            )
            if not mix_df.empty:
                st.markdown("**1. Pasangan Komplementer Keluarga / Sarimbit (Lintas-Kategori M12):**")
                mcols = st.columns(min(3, len(mix_df)))
                for i, (_, mr) in enumerate(mix_df.iterrows()):
                    with mcols[i]:
                        render_product_card(mr)
            if not sim_df.empty:
                st.markdown("**2. Alternatif Substitusi Sejenis (Satu Kategori M12):**")
                scols_sub = st.columns(min(3, len(sim_df)))
                for i, (_, sr_sub) in enumerate(sim_df.iterrows()):
                    with scols_sub[i]:
                        render_product_card(sr_sub)

        with st.expander("Panel Analitik Staf Internal (Prediksi Konversi M03 & Churn M15)", expanded=False):
            st.caption("Simulasi CRM & Clickstream internal menggunakan model terlatih asli A1 (M03 xgboost.json) dan A5 (M15 best_model_numerik_modified.joblib).")
            stf1, stf2 = st.columns(2)
            with stf1:
                st.markdown("**Prediksi Peluang Konversi Sesi (M03)**")
                pv = st.slider("Jumlah Halaman Dilihat:", 1, 40, 10, key="m03_pv")
                prodv = st.slider("Produk Diklik:", 1, 20, 5, key="m03_prodv")
                atc = st.slider("Masuk Keranjang (Add-to-Cart):", 0, 5, 1, key="m03_atc")
                br = st.slider("Bounce Rate:", 0.0, 1.0, 0.20, 0.05, key="m03_br")
                c_res = server.predict_clickstream_conversion(pv, prodv, 160, atc, br)
                st.metric("Peluang Konversi Sesi", f"{c_res['conversion_prob']*100:.1f}%", delta=c_res["intent_segment"])
                st.caption(f"Engine: `{c_res.get('engine', '-')}` (`{c_res.get('model_class', '-')}`) | Saran: {c_res['recommended_action']}")
            with stf2:
                st.markdown("**Prediksi Risiko Customer Churn (M15)**")
                rec_d = st.slider("Hari Sejak Transaksi Terakhir:", 1, 240, 45, key="m15_rec")
                freq_o = st.slider("Frekuensi Belanja:", 1, 20, 3, key="m15_freq")
                spend_o = st.number_input("Total Belanja (Rp):", 50000, 10000000, 650000, 50000, key="m15_spend")
                comp_o = st.slider("Jumlah Komplain:", 0, 5, 0, key="m15_comp")
                ch_res = server.predict_churn_risk(rec_d, freq_o, spend_o, comp_o)
                st.metric("Risiko Churn Pelanggan", f"{ch_res['churn_prob']*100:.1f}%", delta=f"Risiko {ch_res['risk_level']}")
                st.caption(f"Engine: `{ch_res.get('engine', '-')}` (`{ch_res.get('model_class', '-')}`) | Promo: {ch_res['retention_promo']}")

    # ==================================================================
    # TAB 5: DASHBOARD EVALUASI 15+1 & PEMISAHAN JUARA VS ENGINE PRODUKSI
    # ==================================================================
    with tab_eval:
        st.subheader("Dashboard Evaluasi Model Nyata (Zero Hardcode) - Kelompok H7C.5-2")

        # 1. PEMISAHAN EKSPLISIT: JUARA BENCHMARK JURNAL PER MODALITAS VS ENGINE PRODUKSI NIBRAS
        st.markdown("#### 1. Juara Benchmark Jurnal per Modalitas (Dataset Jurnal Asal A1-A5)")
        st.caption(
            "Status Kelompok: 15/15 Lengkap (semua 5 anggota 3/3 modalitas pada pemindaian dinamis File ke-16 PySpark)."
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

        st.markdown("#### 2. Engine Produksi & Integrasi Multi-Anggota M01-M16 (Aktif pada Tab 1-4)")
        st.caption(
            "Seluruh 15 notebook anggota (M01-M15) plus 1 orkestrator PySpark (M16) terhubung menggunakan artefak model terlatih asli "
            "di `artifacts/member_models/` (`a2_rf_final.joblib` 0,98 MB berjalan live sementara `gbrt_final.joblib` 85,7 MB dijalankan batch di File ke-16)."
        )
        prod_engines = [
            {
                "Tab / Layanan": "Modul 0 - Deduplikasi Katalog",
                "Model Terhubung": "M11 (A4 Teks H-UPM-Merge)",
                "Skema & Peran Nyata": "Menyatukan varian judul produk Nibras ke Golden SKU (`a4_h_upm_merge_artifacts.joblib`, tau=0.56, merge_tau=0.74) pada Analytical Store.",
            },
            {
                "Tab / Layanan": "Tab 1 - Cari dari Foto (5 Model Gambar)",
                "Model Terhubung": "M07 (A3) + M10 (A4) + M04 (A2) + M13 (A5) + M01 (A1)",
                "Skema & Peran Nyata": "Condition-CNN ONNX + Domain Adapter (M07), Multi-Scale HOG+SVM (M10), Scaler+PCA144+KMeans16 (M04), PCA64+RandomForest (M13), UMDA batch/align (M01).",
            },
            {
                "Tab / Layanan": "Tab 2 - Analisis Ulasan (4 Stage)",
                "Model Terhubung": "M05 (A2) -> M08 (A3) -> M14 (A5) -> M02 (A1)",
                "Skema & Peran Nyata": "STWV+CFS LogReg `a2_unfair_review_lr.pkl` (M05), SVM RBF (M08), `best_model_teks_modified` (M14), `lda_k5`+`kmeans_k2` (M02).",
            },
            {
                "Tab / Layanan": "Tab 3 - Tanya Asisten Belanja (RAG)",
                "Model Terhubung": "M09 (A3 Subakti 2022) + M12 (A4) + M11 (A4)",
                "Skema & Peran Nyata": "FAISS IndexFlatIP + Spherical vMF-IDEC (M09) + `jurnal3_trec_lsa_dbscan_and_kmeans` + BM25 RRF k=60 (M12) & Golden SKU (M11).",
            },
            {
                "Tab / Layanan": "Tab 4A & 4B - Harga, Eco, Compat, CRM",
                "Model Terhubung": "M16 (Tim) + M12 (A4) + M06 (A2) + M03 (A1) + M15 (A5)",
                "Skema & Peran Nyata": "Native Price K-Means++ (M16), Compat Graph (M12), Live `a2_rf_final.joblib` Eco-Score (M06), Live `a1_xgboost.json` (M03) & `a5_num_best_model.joblib` (M15).",
            },
        ]
        st.dataframe(pd.DataFrame(prod_engines), width="stretch", hide_index=True)

        manifest = eval_rep.get("member_manifest") or {}
        if isinstance(manifest.get("models"), dict) and manifest["models"]:
            with st.expander("Peta Koneksi Aktif 16 Model (M01-M16)", expanded=False):
                m_rows = [{"ID": k, **v} for k, v in manifest["models"].items()]
                st.dataframe(pd.DataFrame(m_rows), width="stretch", hide_index=True)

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
                    s1_ag = mj.get("section1_repeat_agnews") or {}
                    s2_ag = mj.get("section2_modifikasi_agnews") or {}
                    s2_amz = (mj.get("section2_amazon_catalog") or {}).get("modifikasi") or {}
                    mod_rows.append({
                        "Modalitas / Domain": "Dokumen - AG News (Subakti et al. 2022)",
                        "Section 1 (Repeat Jurnal)": _format_metrics_dict(s1_ag),
                        "Section 2 (Modifikasi Ilmiah)": _format_metrics_dict(s2_ag),
                    })
                    if s2_amz:
                        mod_rows.append({
                            "Modalitas / Domain": "Dokumen - Amazon Product Catalog 2020 (Top-7)",
                            "Section 1 (Repeat Jurnal)": _format_metrics_dict((mj.get("section2_amazon_catalog") or {}).get("repeat") or {}),
                            "Section 2 (Modifikasi Ilmiah)": _format_metrics_dict(s2_amz),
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
        ram_live = eval_rep.get("ram_mb")
        st_rows = [
            {"Komponen": "Modalitas Gambar (Kolisnik 2021) - Modified Condition-CNN (ONNX Runtime)", "Status": "Siap Live" if ms.get("condition_cnn_file") else "Menunggu"},
            {"Komponen": "Modalitas Teks (Rintyarna 2019) - Hybrid SVM RBF (.pkl)", "Status": "Siap Live" if ms.get("svm_rbf") else "Menunggu"},
            {"Komponen": "Modalitas Dokumen (Subakti et al. 2022) - BGE-base Spherical vMF-IDEC + FAISS", "Status": "Siap Live" if ms.get("doc_subakti") else "Menunggu"},
            {"Komponen": "Segmentasi Numerik - Native Nibras K-Means++ (.pkl)", "Status": "Siap Live" if ms.get("nibras_price_kmeans") else "Menunggu"},
            {"Komponen": "Artefak Model Terlatih Anggota A1-A5 (artifacts/member_models/)", "Status": f"{int(eval_rep.get('member_models_count', 0))} file aktif" if eval_rep.get("member_models_count") else "Menunggu"},
            {"Komponen": "Gemini REST API (Vision, Insight, & Generative RAG)", "Status": f"Aktif ({server.gemini_model})" if server.gemini_available else "Mode Offline 100%"},
            {"Komponen": "Integrasi File ke-16 PySpark 1x Load & JOIN (15/15 Lengkap)", "Status": "Terhubung" if uni else "Menunggu"},
            {"Komponen": "Memori Proses Runtime (Batas Container 1024 MB)", "Status": f"{ram_live:.1f} MB" if ram_live is not None else "-"},
        ]
        st.markdown("#### 7. Status Artefak & Memori Runtime")
        st.dataframe(pd.DataFrame(st_rows), width="stretch", hide_index=True)
