# -*- coding: utf-8 -*-
import hmac
import os
import sys

import streamlit as st

APP_DIR = os.path.dirname(os.path.abspath(__file__))
if APP_DIR not in sys.path:
    sys.path.insert(0, APP_DIR)

st.set_page_config(
    page_title="Nibras House AI & RAG (Private App - H7C.5-2)",
    page_icon=None,
    layout="wide",
    initial_sidebar_state="expanded",
)


def _read_expected_credentials():
    user = ""
    pwd = ""
    try:
        user = str(st.secrets.get("APP_USERNAME", "") or "").strip()
        pwd = str(st.secrets.get("APP_PASSWORD", "") or "").strip()
    except Exception:
        pass
    if not user:
        user = os.environ.get("APP_USERNAME", "").strip()
    if not pwd:
        pwd = os.environ.get("APP_PASSWORD", "").strip()
    return user, pwd


def _verify_credentials(input_user, input_pwd, expected_user, expected_pwd):
    if not expected_user or not expected_pwd:
        return False
    u_ok = hmac.compare_digest(str(input_user or "").strip(), expected_user)
    p_ok = hmac.compare_digest(str(input_pwd or ""), expected_pwd)
    return bool(u_ok and p_ok)


def main():
    from client_ui import inject_editorial_theme, render_main_app

    inject_editorial_theme()

    if st.session_state.get("authenticated") is True:
        render_main_app()
        return

    expected_user, expected_pwd = _read_expected_credentials()

    _, center_col, _ = st.columns([1, 1.35, 1])
    with center_col:
        st.markdown(
            """
            <div class="nibras-masthead">
                <div class="nibras-eyebrow">KELOMPOK 2 H7C.5-2 - UINSA SURABAYA</div>
                <h2 class="nibras-title">Akses Terbatas Aplikasi AI Nibras House</h2>
                <p class="nibras-subtitle">Gerbang autentikasi lapis kedua sebelum mengakses 5 tab inferensi multimodal, indeks FAISS RAG offline, dan dashboard evaluasi 15+1.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        if not expected_user or not expected_pwd:
            st.error(
                "Konfigurasi autentikasi belum diisi di Streamlit Secrets (`APP_USERNAME` dan `APP_PASSWORD`). "
                "Tambahkan kedua key tersebut di App Settings -> Secrets (atau `.streamlit/secrets.toml` untuk uji lokal)."
            )
            st.stop()

        with st.form("login_form", clear_on_submit=False):
            u_in = st.text_input("Username Anggota / Dosen:")
            p_in = st.text_input("Password:", type="password")
            submitted = st.form_submit_button("Masuk ke Aplikasi AI", type="primary", width="stretch")

        if submitted:
            if _verify_credentials(u_in, p_in, expected_user, expected_pwd):
                st.session_state["authenticated"] = True
                st.session_state["auth_user"] = str(u_in).strip()
                st.rerun()
            else:
                st.error("Username atau Password salah. Akses ditolak.")


if __name__ == "__main__":
    main()
