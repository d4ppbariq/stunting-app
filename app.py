import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="Deteksi Dini Stunting Balita",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded",
)

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "model_stunting.pkl"
ENCODER_PATH = BASE_DIR / "label_encoder.pkl"
INFO_PATH = BASE_DIR / "model_info.json"
DATA_PATH = BASE_DIR / "data_balita_bersih.csv"

UMUR_MIN, UMUR_MAX = 0, 60
TINGGI_MIN, TINGGI_MAX = 40.0, 128.0

CLASS_ORDER = ["severely stunted", "stunted", "normal", "tinggi"]

CLASS_CONFIG = {
    "severely stunted": {
        "label": "Severely Stunted (Sangat Pendek)",
        "color": "#DC2626",
        "bg": "#FEF2F2",
        "border": "#FECACA",
        "definisi": "Tinggi badan berada jauh di bawah standar usia (z-score TB/U < -3 SD). Mengindikasikan kekurangan gizi kronis berat atau gangguan pertumbuhan serius.",
        "saran": (
            "Segera rujuk dan periksakan anak ke **Posyandu, Puskesmas, atau dokter spesialis anak** "
            "untuk verifikasi pengukuran antropometri, evaluasi medis menyeluruh, serta program intervensi "
            "gizi spesifik dan pemantauan pertumbuhan intensif."
        ),
    },
    "stunted": {
        "label": "Stunted (Pendek)",
        "color": "#EA580C",
        "bg": "#FFF7ED",
        "border": "#FED7AA",
        "definisi": "Tinggi badan berada di bawah standar usia (-3 SD ≤ z-score TB/U < -2 SD). Menunjukkan potensi gangguan pertumbuhan linear akibat asupan gizi atau infeksi berulang.",
        "saran": (
            "Segera konsultasikan anak ke **Posyandu atau Puskesmas** terdekat untuk pemeriksaan ulang "
            "tinggi/panjang badan, konseling pemberian makan bayi dan anak (PMBA) kaya protein hewani, "
            "serta pemantauan pertumbuhan rutin setiap bulan."
        ),
    },
    "normal": {
        "label": "Normal",
        "color": "#16A34A",
        "bg": "#F0FDF4",
        "border": "#BBF7D0",
        "definisi": "Tinggi badan sesuai dengan standar pertumbuhan anak pada usianya (-2 SD ≤ z-score TB/U ≤ +3 SD).",
        "saran": (
            "Pertahankan pola asuh dan asupan gizi seimbang (karbohidrat, protein hewani/nabati, sayur, buah) "
            "serta lanjutkan penimbangan dan pengukuran rutin setiap bulan di Posyandu untuk menjaga tumbuh kembang optimal."
        ),
    },
    "tinggi": {
        "label": "Tinggi",
        "color": "#2563EB",
        "bg": "#EFF6FF",
        "border": "#BFDBFE",
        "definisi": "Tinggi badan berada di atas rata-rata standar pertumbuhan anak pada usianya (z-score TB/U > +3 SD).",
        "saran": (
            "Pertumbuhan linear anak berada di atas rata-rata standar usia. Tetap jaga pola makan bergizi seimbang "
            "dan pantau pertumbuhan secara berkala di Posyandu; konsultasikan ke tenaga kesehatan bila terdapat "
            "keluhan proporsi tubuh atau perkembangan yang tidak biasa."
        ),
    },
}

GENDER_DISPLAY = {
    "laki-laki": "Laki-laki",
    "perempuan": "Perempuan",
}


@st.cache_resource
def load_model_artifacts():
    """Memuat model pipeline dan label encoder dari file lokal."""
    missing = [p.name for p in (MODEL_PATH, ENCODER_PATH) if not p.exists()]
    if missing:
        raise FileNotFoundError(
            f"File model tidak ditemukan di direktori aplikasi ({BASE_DIR}): {', '.join(missing)}"
        )
    model = joblib.load(MODEL_PATH)
    label_encoder = joblib.load(ENCODER_PATH)
    return model, label_encoder


@st.cache_data
def load_model_info():
    """Memuat metadata dan metrik evaluasi model dari model_info.json."""
    if not INFO_PATH.exists():
        raise FileNotFoundError(
            f"File informasi model tidak ditemukan: {INFO_PATH}"
        )
    with INFO_PATH.open("r", encoding="utf-8") as f:
        return json.load(f)


@st.cache_data
def load_dataset():
    """Memuat dataset bersih balita untuk eksplorasi dan referensi plot."""
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"File dataset tidak ditemukan: {DATA_PATH}"
        )
    return pd.read_csv(DATA_PATH)


def render_status_badge(status_key: str, confidence: float | None = None) -> None:
    """Menampilkan kartu status gizi berwarna sesuai kelas prediksi."""
    cfg = CLASS_CONFIG.get(
        status_key,
        {
            "label": status_key.title(),
            "color": "#334155",
            "bg": "#F8FAFC",
            "border": "#CBD5E1",
        },
    )
    conf_html = ""
    if confidence is not None:
        conf_html = (
            f"<div style='margin-top:0.35rem;font-size:1.05rem;color:#334155;'>"
            f"Tingkat Keyakinan Model: <strong>{confidence:.2f}%</strong></div>"
        )
    st.markdown(
        f"""
        <div style="
            background-color: {cfg['bg']};
            border-left: 6px solid {cfg['color']};
            border-top: 1px solid {cfg['border']};
            border-right: 1px solid {cfg['border']};
            border-bottom: 1px solid {cfg['border']};
            border-radius: 8px;
            padding: 1rem 1.25rem;
            margin-bottom: 1rem;
        ">
            <div style="font-size:0.85rem;text-transform:uppercase;letter-spacing:0.04em;color:#475569;font-weight:600;">
                Hasil Skrining Status Gizi
            </div>
            <div style="font-size:1.65rem;font-weight:700;color:{cfg['color']};margin-top:0.15rem;">
                {cfg['label']}
            </div>
            {conf_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def plot_probability_bars(proba_by_class: dict[str, float]) -> plt.Figure:
    """Membuat grafik batang probabilitas seluruh kelas."""
    classes = [c for c in CLASS_ORDER if c in proba_by_class]
    values = [proba_by_class[c] * 100.0 for c in classes]
    colors = [CLASS_CONFIG[c]["color"] for c in classes]
    labels = [c.title() for c in classes]

    fig, ax = plt.subplots(figsize=(7, 3.8))
    bars = ax.barh(labels, values, color=colors, edgecolor="#1E293B", linewidth=0.6)
    ax.set_xlim(0, 108)
    ax.set_xlabel("Probabilitas (%)")
    ax.set_title("Distribusi Probabilitas Prediksi per Kelas")
    ax.grid(axis="x", linestyle="--", alpha=0.4)
    ax.invert_yaxis()

    for bar, val in zip(bars, values):
        ax.text(
            val + 1.5,
            bar.get_y() + bar.get_height() / 2,
            f"{val:.2f}%",
            va="center",
            ha="left",
            fontsize=9.5,
            fontweight="bold",
            color="#0F172A",
        )

    fig.tight_layout()
    return fig


def plot_prediction_scatter(
    df: pd.DataFrame,
    umur_bulan: int,
    jenis_kelamin: str,
    tinggi_badan_cm: float,
    predicted_status: str,
) -> plt.Figure:
    """Scatter plot data latih untuk jenis kelamin sama dengan penanda titik anak."""
    subset = df[df["jenis_kelamin"] == jenis_kelamin]

    fig, ax = plt.subplots(figsize=(8, 4.8))
    for status in CLASS_ORDER:
        grp = subset[subset["status_gizi"] == status]
        if grp.empty:
            continue
        ax.scatter(
            grp["umur_bulan"],
            grp["tinggi_badan_cm"],
            c=CLASS_CONFIG[status]["color"],
            label=status.title(),
            s=10,
            alpha=0.25,
            edgecolors="none",
            rasterized=True,
        )

    ax.scatter(
        [umur_bulan],
        [tinggi_badan_cm],
        c="#FACC15",
        s=220,
        marker="*",
        edgecolors="#0F172A",
        linewidths=1.4,
        zorder=10,
        label=f"Anak Diperiksa ({predicted_status.title()})",
    )

    ax.annotate(
        f"({umur_bulan} bln, {tinggi_badan_cm:.1f} cm)",
        xy=(umur_bulan, tinggi_badan_cm),
        xytext=(8, 10),
        textcoords="offset points",
        fontsize=9,
        fontweight="bold",
        color="#0F172A",
        bbox=dict(boxstyle="round,pad=0.25", fc="#FEF08A", ec="#0F172A", lw=0.8),
    )

    ax.set_title(
        f"Posisi Anak terhadap Data Latih ({GENDER_DISPLAY.get(jenis_kelamin, jenis_kelamin)})"
    )
    ax.set_xlabel("Umur (bulan)")
    ax.set_ylabel("Tinggi Badan (cm)")
    ax.grid(True, linestyle="--", alpha=0.35)
    leg = ax.legend(loc="upper left", frameon=True, fontsize=8.5)
    for handle in leg.legend_handles:
        if hasattr(handle, "set_alpha"):
            handle.set_alpha(1.0)

    fig.tight_layout()
    return fig


def render_beranda(df: pd.DataFrame, model_info: dict) -> None:
    """Halaman 1: Beranda."""
    st.title("Deteksi Dini Status Gizi / Stunting Balita")
    st.markdown(
        """
        Aplikasi ini dikembangkan untuk membantu **skrining awal status gizi balita (usia 0–60 bulan)**
        berdasarkan indikator antropometri **Tinggi Badan menurut Umur (TB/U)** menggunakan model
        pembelajaran mesin (*Random Forest Classifier*).
        """
    )

    st.warning(
        "**Disclaimer Medis:** Aplikasi ini merupakan **alat skrining awal** berbasis pembelajaran mesin "
        "dan **bukan merupakan diagnosis medis**. Hasil prediksi tidak menggantikan pemeriksaan langsung "
        "oleh tenaga kesehatan di Posyandu, Puskesmas, atau dokter."
    )

    col1, col2, col3 = st.columns(3)
    col1.metric("Jumlah Data Latih", f"{len(df):,}".replace(",", "."))
    col2.metric("Model Terbaik", model_info.get("model_terbaik", "Random Forest"))
    col3.metric(
        "Akurasi Uji (Test)",
        f"{model_info.get('accuracy_test', 0.0) * 100:.2f}%",
    )

    st.subheader("Cara Kerja Singkat")
    st.markdown(
        """
        1. Pengguna memasukkan **umur (bulan)**, **jenis kelamin**, dan **tinggi/panjang badan (cm)**.
        2. Model memprediksi kategori status gizi balita beserta tingkat keyakinan (*probabilitas*) tiap kelas.
        3. Sistem menampilkan saran tindak lanjut dan memvisualisasikan posisi anak terhadap sebaran data latih.
        """
    )

    st.subheader("Arti Tiap Kategori Status Gizi")
    cols = st.columns(2)
    for idx, status_key in enumerate(CLASS_ORDER):
        cfg = CLASS_CONFIG[status_key]
        with cols[idx % 2]:
            st.markdown(
                f"""
                <div style="
                    background-color: {cfg['bg']};
                    border-left: 5px solid {cfg['color']};
                    border-radius: 6px;
                    padding: 0.85rem 1rem;
                    margin-bottom: 0.85rem;
                    min-height: 118px;
                ">
                    <div style="font-weight:700;color:{cfg['color']};font-size:1.05rem;">
                        {cfg['label']}
                    </div>
                    <div style="color:#1E293B;font-size:0.92rem;margin-top:0.3rem;">
                        {cfg['definisi']}
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )


def render_prediksi(model, label_encoder, df: pd.DataFrame) -> None:
    """Halaman 2: Prediksi."""
    st.title("Prediksi Status Gizi Balita")
    st.markdown(
        "Masukkan data antropometri anak untuk melakukan skrining awal status gizi berdasarkan model terlatih."
    )

    with st.form("form_prediksi"):
        c1, c2, c3 = st.columns(3)
        with c1:
            umur_bulan = st.number_input(
                "Umur (bulan)",
                min_value=0,
                max_value=120,
                value=24,
                step=1,
                help=f"Rentang data latih: {UMUR_MIN}–{UMUR_MAX} bulan.",
            )
        with c2:
            jenis_kelamin = st.selectbox(
                "Jenis Kelamin",
                options=["laki-laki", "perempuan"],
                format_func=lambda x: GENDER_DISPLAY.get(x, x),
            )
        with c3:
            tinggi_badan_cm = st.number_input(
                "Tinggi Badan (cm)",
                min_value=20.0,
                max_value=180.0,
                value=85.0,
                step=0.5,
                format="%.1f",
                help=f"Rentang data latih: {int(TINGGI_MIN)}–{int(TINGGI_MAX)} cm.",
            )

        submitted = st.form_submit_button("Prediksi", type="primary", width="stretch")

    if not submitted:
        st.info("Isi data balita di atas lalu klik tombol **Prediksi** untuk melihat hasil skrining.")
        return

    umur_int = int(umur_bulan)
    tinggi_float = float(tinggi_badan_cm)

    out_of_range_msgs = []
    if not (UMUR_MIN <= umur_int <= UMUR_MAX):
        out_of_range_msgs.append(
            f"Umur **{umur_int} bulan** berada di luar rentang data latih ({UMUR_MIN}–{UMUR_MAX} bulan)."
        )
    if not (TINGGI_MIN <= tinggi_float <= TINGGI_MAX):
        out_of_range_msgs.append(
            f"Tinggi badan **{tinggi_float:.1f} cm** berada di luar rentang data latih ({int(TINGGI_MIN)}–{int(TINGGI_MAX)} cm)."
        )
    if out_of_range_msgs:
        st.warning(
            "**Peringatan Rentang Data:** "
            + " ".join(out_of_range_msgs)
            + " Prediksi di luar rentang latih bersifat ekstrapolasi dan tingkat akurasinya dapat menurun."
        )

    input_df = pd.DataFrame(
        [
            {
                "umur_bulan": umur_int,
                "jenis_kelamin": jenis_kelamin,
                "tinggi_badan_cm": tinggi_float,
            }
        ]
    )

    pred_encoded = model.predict(input_df)
    pred_label = str(label_encoder.inverse_transform(pred_encoded)[0])
    proba_values = model.predict_proba(input_df)[0]
    proba_by_class = {
        str(cls): float(prob) for cls, prob in zip(label_encoder.classes_, proba_values)
    }
    confidence_pct = proba_by_class.get(pred_label, 0.0) * 100.0

    render_status_badge(pred_label, confidence_pct)

    cfg = CLASS_CONFIG.get(pred_label)
    if cfg:
        if pred_label in ("severely stunted", "stunted"):
            st.error(f"**Saran Tindak Lanjut:** {cfg['saran']}")
        elif pred_label == "normal":
            st.success(f"**Saran Tindak Lanjut:** {cfg['saran']}")
        else:
            st.info(f"**Saran Tindak Lanjut:** {cfg['saran']}")

    col_left, col_right = st.columns([1, 1.3])
    with col_left:
        st.subheader("Probabilitas Semua Kelas")
        fig_prob = plot_probability_bars(proba_by_class)
        st.pyplot(fig_prob)
        plt.close(fig_prob)

    with col_right:
        st.subheader("Posisi Anak pada Data Latih")
        fig_scatter = plot_prediction_scatter(
            df=df,
            umur_bulan=umur_int,
            jenis_kelamin=jenis_kelamin,
            tinggi_badan_cm=tinggi_float,
            predicted_status=pred_label,
        )
        st.pyplot(fig_scatter)
        plt.close(fig_scatter)


def render_eksplorasi(df: pd.DataFrame) -> None:
    """Halaman 3: Eksplorasi Data."""
    st.title("Eksplorasi Data Balita")
    st.markdown(
        "Analisis sebaran data latih (`data_balita_bersih.csv`) berdasarkan jenis kelamin, umur, tinggi badan, dan status gizi."
    )

    filter_jk = st.selectbox(
        "Filter Jenis Kelamin",
        options=["Semua", "laki-laki", "perempuan"],
        format_func=lambda x: "Semua Jenis Kelamin" if x == "Semua" else GENDER_DISPLAY.get(x, x),
    )

    filtered = df if filter_jk == "Semua" else df[df["jenis_kelamin"] == filter_jk]

    total = len(filtered)
    stunted_cnt = int(filtered["status_gizi"].isin(["stunted", "severely stunted"]).sum())
    normal_cnt = int((filtered["status_gizi"] == "normal").sum())

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Total Data", f"{total:,}".replace(",", "."))
    m2.metric("Proporsi Normal", f"{(normal_cnt / total * 100):.1f}%" if total else "0.0%")
    m3.metric(
        "Stunted + Severely Stunted",
        f"{(stunted_cnt / total * 100):.1f}%" if total else "0.0%",
    )
    m4.metric(
        "Rata-rata Tinggi Badan",
        f"{filtered['tinggi_badan_cm'].mean():.1f} cm" if total else "-",
    )

    tab1, tab2, tab3, tab4 = st.tabs(
        [
            "Distribusi Status Gizi",
            "Boxplot Tinggi per Status",
            "Scatter Umur vs Tinggi",
            "Proporsi per Kelompok Umur",
        ]
    )

    with tab1:
        counts = filtered["status_gizi"].value_counts().reindex(CLASS_ORDER, fill_value=0)
        fig, ax = plt.subplots(figsize=(8, 4.5))
        colors = [CLASS_CONFIG[c]["color"] for c in CLASS_ORDER]
        bars = ax.bar(
            [c.title() for c in CLASS_ORDER],
            counts.values,
            color=colors,
            edgecolor="#1E293B",
            linewidth=0.6,
        )
        ax.set_ylabel("Jumlah Balita")
        ax.set_title("Distribusi Status Gizi Balita")
        ax.grid(axis="y", linestyle="--", alpha=0.4)
        ax.set_ylim(0, max(counts.values.max() * 1.15, 1))
        for bar, cnt in zip(bars, counts.values):
            pct = (cnt / total * 100) if total else 0.0
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                cnt + max(counts.values.max() * 0.02, 0.5),
                f"{cnt:,}\n({pct:.1f}%)".replace(",", "."),
                ha="center",
                va="bottom",
                fontsize=9,
                fontweight="bold",
            )
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    with tab2:
        data_groups = [
            filtered.loc[filtered["status_gizi"] == c, "tinggi_badan_cm"].dropna().values
            for c in CLASS_ORDER
        ]
        fig, ax = plt.subplots(figsize=(8, 4.8))
        bp = ax.boxplot(
            data_groups,
            tick_labels=[c.title() for c in CLASS_ORDER],
            patch_artist=True,
            medianprops=dict(color="#0F172A", linewidth=1.6),
        )
        for patch, status in zip(bp["boxes"], CLASS_ORDER):
            patch.set_facecolor(CLASS_CONFIG[status]["color"])
            patch.set_alpha(0.7)
        ax.set_ylabel("Tinggi Badan (cm)")
        ax.set_title("Sebaran Tinggi Badan per Kategori Status Gizi")
        ax.grid(axis="y", linestyle="--", alpha=0.4)
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    with tab3:
        fig, ax = plt.subplots(figsize=(8.5, 5.0))
        for status in CLASS_ORDER:
            grp = filtered[filtered["status_gizi"] == status]
            if grp.empty:
                continue
            ax.scatter(
                grp["umur_bulan"],
                grp["tinggi_badan_cm"],
                c=CLASS_CONFIG[status]["color"],
                label=status.title(),
                s=10,
                alpha=0.25,
                edgecolors="none",
                rasterized=True,
            )
        ax.set_xlabel("Umur (bulan)")
        ax.set_ylabel("Tinggi Badan (cm)")
        ax.set_title("Hubungan Umur dan Tinggi Badan Menurut Status Gizi")
        ax.grid(True, linestyle="--", alpha=0.35)
        leg = ax.legend(loc="upper left", frameon=True)
        for handle in leg.legend_handles:
            if hasattr(handle, "set_alpha"):
                handle.set_alpha(1.0)
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    with tab4:
        age_bins = [-1, 11, 23, 35, 47, 60]
        age_labels = ["0-11", "12-23", "24-35", "36-47", "48-60"]
        age_df = filtered.copy()
        age_df["kelompok_umur"] = pd.cut(
            age_df["umur_bulan"], bins=age_bins, labels=age_labels
        )
        ctab = pd.crosstab(age_df["kelompok_umur"], age_df["status_gizi"]).reindex(
            index=age_labels, columns=CLASS_ORDER, fill_value=0
        )
        prop_pct = ctab.div(ctab.sum(axis=1).replace(0, np.nan), axis=0).fillna(0.0) * 100.0

        fig, ax = plt.subplots(figsize=(8.5, 5.0))
        bottom = np.zeros(len(age_labels))
        x = np.arange(len(age_labels))
        for status in CLASS_ORDER:
            vals = prop_pct[status].values
            ax.bar(
                x,
                vals,
                bottom=bottom,
                color=CLASS_CONFIG[status]["color"],
                label=status.title(),
                edgecolor="white",
                linewidth=0.6,
            )
            for xi, val, btm in zip(x, vals, bottom):
                if val >= 7.0:
                    ax.text(
                        xi,
                        btm + val / 2,
                        f"{val:.1f}%",
                        ha="center",
                        va="center",
                        color="white",
                        fontsize=8.5,
                        fontweight="bold",
                    )
            bottom += vals

        ax.set_xticks(x)
        ax.set_xticklabels([f"{lbl} bln" for lbl in age_labels])
        ax.set_ylim(0, 100)
        ax.set_ylabel("Proporsi (%)")
        ax.set_title("Proporsi Status Gizi per Kelompok Umur")
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=4, frameon=False)
        ax.grid(axis="y", linestyle="--", alpha=0.35)
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

        st.markdown("**Tabel Proporsi (%) per Kelompok Umur**")
        st.dataframe(prop_pct.round(2), width="stretch")


def extract_feature_importances(model) -> pd.DataFrame:
    """Mengambil feature importance dari pipeline ColumnTransformer + RandomForest."""
    prep = model.named_steps.get("prep")
    clf = model.named_steps.get("model")
    if prep is None or clf is None or not hasattr(clf, "feature_importances_"):
        return pd.DataFrame(columns=["Fitur", "Importance"])

    raw_names = list(prep.get_feature_names_out())
    friendly_map = {
        "jk__jenis_kelamin": "Jenis Kelamin",
        "num__umur_bulan": "Umur (bulan)",
        "num__tinggi_badan_cm": "Tinggi Badan (cm)",
    }
    readable_names = [
        friendly_map.get(name, name.split("__", 1)[-1]) for name in raw_names
    ]
    imp_df = pd.DataFrame(
        {
            "Fitur": readable_names,
            "Importance": clf.feature_importances_,
        }
    ).sort_values("Importance", ascending=False)
    return imp_df


def render_performa_model(model, model_info: dict) -> None:
    """Halaman 4: Performa Model."""
    st.title("Performa dan Evaluasi Model")

    m1, m2, m3 = st.columns(3)
    m1.metric("Model Final Terpilih", model_info.get("model_terbaik", "Random Forest"))
    m2.metric("Test Accuracy", f"{model_info.get('accuracy_test', 0.0) * 100:.2f}%")
    m3.metric("Test F1-Macro", f"{model_info.get('f1_macro_test', 0.0) * 100:.2f}%")

    st.subheader("Perbandingan 3 Model (Cross-Validation & Test)")
    comp_list = model_info.get("perbandingan_model", [])
    comp_df = pd.DataFrame(comp_list)
    if not comp_df.empty:
        st.dataframe(comp_df, width="stretch", hide_index=True)

        st.subheader("Grafik Perbandingan F1-Macro")
        fig, ax = plt.subplots(figsize=(8, 4.4))
        x = np.arange(len(comp_df))
        width = 0.35
        cv_f1 = comp_df["CV F1-macro"].values
        test_f1 = comp_df["Test F1-macro"].values

        b1 = ax.bar(x - width / 2, cv_f1, width, label="CV F1-macro", color="#3B82F6")
        b2 = ax.bar(x + width / 2, test_f1, width, label="Test F1-macro", color="#10B981")

        ax.set_xticks(x)
        ax.set_xticklabels(comp_df["Model"].values)
        ax.set_ylim(0, 1.12)
        ax.set_ylabel("Skor F1-Macro")
        ax.set_title("Perbandingan Skor F1-Macro Antar Model")
        ax.grid(axis="y", linestyle="--", alpha=0.4)
        ax.legend()

        for bars in (b1, b2):
            for bar in bars:
                val = bar.get_height()
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    val + 0.015,
                    f"{val:.4f}",
                    ha="center",
                    va="bottom",
                    fontsize=9,
                    fontweight="bold",
                )

        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    st.subheader("Feature Importance Model Final")
    imp_df = extract_feature_importances(model)
    if not imp_df.empty:
        col_chart, col_note = st.columns([1.3, 1])
        with col_chart:
            fig_imp, ax_imp = plt.subplots(figsize=(7, 3.5))
            ordered = imp_df.sort_values("Importance", ascending=True)
            bars = ax_imp.barh(
                ordered["Fitur"],
                ordered["Importance"] * 100.0,
                color=["#94A3B8", "#3B82F6", "#0F766E"][-len(ordered) :],
                edgecolor="#1E293B",
                linewidth=0.6,
            )
            ax_imp.set_xlim(0, 80)
            ax_imp.set_xlabel("Kontribusi Fitur (%)")
            ax_imp.set_title("Feature Importance (Random Forest)")
            ax_imp.grid(axis="x", linestyle="--", alpha=0.4)
            for bar, val in zip(bars, ordered["Importance"] * 100.0):
                ax_imp.text(
                    val + 1.2,
                    bar.get_y() + bar.get_height() / 2,
                    f"{val:.2f}%",
                    va="center",
                    ha="left",
                    fontsize=9.5,
                    fontweight="bold",
                )
            fig_imp.tight_layout()
            st.pyplot(fig_imp)
            plt.close(fig_imp)

        with col_note:
            st.markdown("**Interpretasi Kontribusi Fitur:**")
            for _, row in imp_df.iterrows():
                st.write(f"- **{row['Fitur']}**: {row['Importance'] * 100:.2f}%")
            st.caption(
                "Tinggi badan dan umur mendominasi keputusan model karena penentuan status gizi TB/U "
                "bergantung langsung pada perbandingan tinggi badan terhadap kurva usia anak."
            )

    st.subheader("Catatan Keterbatasan Model")
    st.info(
        """
        - **Label berasal dari rumus z-score:** Label `status_gizi` pada dataset latih diturunkan dari
          perhitungan standar antropometri z-score (TB/U), sehingga model mempelajari aproksimasi
          kurva ambang batas tersebut dan tidak menggantikan perhitungan z-score baku klinis.
        - **Hanya menggunakan 3 fitur:** Model hanya menerima `umur_bulan`, `jenis_kelamin`, dan
          `tinggi_badan_cm`, sehingga tidak memperhitungkan berat badan, lingkar lengan atas, riwayat
          penyakit infeksi, asupan nutrisi harian, maupun kondisi klinis lainnya.
        - **Ketergantungan kualitas pengukuran & rentang latih:** Prediksi akurat bergantung pada
          ketepatan pengukuran tinggi/panjang badan dan dibatasi optimal pada rentang data latih
          (umur 0–60 bulan, tinggi 40–128 cm).
        """
    )


def main() -> None:
    try:
        model, label_encoder = load_model_artifacts()
        model_info = load_model_info()
        df = load_dataset()
    except FileNotFoundError as exc:
        st.error(
            f"**Gagal memuat file aplikasi:** {exc}\n\n"
            "Pastikan `model_stunting.pkl`, `label_encoder.pkl`, `model_info.json`, "
            "dan `data_balita_bersih.csv` berada pada direktori yang sama dengan `app.py`."
        )
        st.stop()
    except Exception as exc:
        st.error(f"**Terjadi kesalahan saat memuat resource aplikasi:** {exc}")
        st.stop()

    menu_items = ["Beranda", "Prediksi", "Eksplorasi Data", "Performa Model"]
    if "halaman" not in st.session_state:
        st.session_state["halaman"] = menu_items[0]

    st.markdown(
        """
        <style>
        [data-testid="stSidebar"] .stButton button {
            justify-content: center;
            text-align: center;
            padding: 0.45rem 0.85rem;
            border-radius: 8px;
            font-weight: 500;
        }
        [data-testid="stSidebar"] .stButton {
            margin-bottom: -0.35rem;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )

    with st.sidebar:
        st.markdown(
            "<h2 style='text-align: center; margin-bottom: 0.75rem;'>Menu Navigasi</h2>",
            unsafe_allow_html=True,
        )
        for item in menu_items:
            is_active = st.session_state["halaman"] == item
            if st.button(
                item,
                key=f"nav_{item}",
                type="primary" if is_active else "tertiary",
                width="stretch",
            ):
                st.session_state["halaman"] = item
                st.rerun()
        st.divider()
        st.caption(
            "Alat skrining awal status gizi balita (0–60 bulan) berbasis Machine Learning. "
            "Bukan diagnosis medis."
        )

    halaman = st.session_state["halaman"]

    if halaman == "Beranda":
        render_beranda(df, model_info)
    elif halaman == "Prediksi":
        render_prediksi(model, label_encoder, df)
    elif halaman == "Eksplorasi Data":
        render_eksplorasi(df)
    elif halaman == "Performa Model":
        render_performa_model(model, model_info)


if __name__ == "__main__":
    main()
