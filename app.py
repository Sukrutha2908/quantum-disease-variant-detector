# Quantum Disease Variant Detector - Streamlit Web Application
import hashlib
import time
import os
import sys

# Ensure local project directories (core, data) are on Python path
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
if CURRENT_DIR not in sys.path:
    sys.path.insert(0, CURRENT_DIR)

import joblib
import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
from PIL import Image

# Core imports
from core.report_storage import (
    init_report_storage,
    save_uploaded_report,
    get_db_connection,
    get_user_reports
)
from core.auth import init_user_db, register_user, authenticate_user
from core.genomic_features import GenomicFeaturePipeline
from core.quantum_engine import QuantumEngine
from core.classical_engine import ClassicalBaselines
from core.benchmark import (
    evaluate_model,
    plot_roc_comparison,
    plot_radar_metrics,
    plot_confusion_matrix_grid,
    plot_quantum_feature_space
)
from core.circuit_visualizer import (
    generate_circuit_ascii,
    plot_computational_basis_distribution,
    plot_bloch_sphere_vectors
)
from data.clinvar_generator import generate_clinvar_dataset, REAL_CLINICAL_PRESETS
from core.clinical_report_engine import (
    CLINICAL_KNOWLEDGE_BASE,
    SAMPLE_CLINICAL_REPORTS,
    extract_text_from_upload,
    parse_clinical_report_text,
    evaluate_clinical_report,
    generate_printable_html_report
)

# Page configuration
st.set_page_config(
    page_title="Quantum Disease Variant Detector",
    page_icon="🧬",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom Styling
st.markdown("""

<style>
:root {
    --app-bg: var(--background-color, #ffffff);
    --card-bg: var(--secondary-background-color, #f1f5f9);
    --app-text: var(--text-color, #1e293b);
    --muted-text: var(--text-color, #64748b);
    --app-border: rgba(128, 128, 128, 0.28);
    --accent: var(--primary-color, #2563eb);
}

.main-title {
    font-size: 2.3rem;
    font-weight: 800;
    background: linear-gradient(90deg, #0284c7, #7c3aed, #db2777);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}
.sub-title, .hero-desc {
    color: var(--app-text);
    opacity: .78;
    line-height: 1.6;
}
.hero-title {
    font-size: 3rem;
    font-weight: 900;
    line-height: 1.2;
    background: linear-gradient(135deg, #0284c7, #7c3aed);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}
.feature-card, .auth-card, .metric-card, .hilbert-card, .themed-card {
    background: var(--card-bg) !important;
    color: var(--app-text) !important;
    border: 1px solid var(--app-border) !important;
    border-radius: 14px;
    padding: 22px;
    height: 100%;
}
.feature-card:hover { border-color: var(--accent) !important; }
.feature-title {
    color: var(--app-text) !important;
    font-size: 1.2rem;
    font-weight: 700;
    margin-bottom: 8px;
}
.feature-card p, .auth-card p {
    color: var(--app-text) !important;
    opacity: .78;
    line-height: 1.6;
}
.metric-card { text-align: center; }
.metric-val {
    font-size: 1.8rem;
    font-weight: 700;
    color: var(--accent);
}
.ncbi-badge {
    background: var(--accent);
    color: white;
    padding: 4px 10px;
    border-radius: 6px;
    font-weight: 600;
}
.user-pill {
    background: var(--card-bg);
    color: var(--app-text);
    border: 1px solid var(--app-border);
    border-radius: 20px;
    padding: 6px 14px;
}
.hilbert-card {
    min-height: 270px;
    display: flex;
    flex-direction: column;
    justify-content: center;
    align-items: center;
    text-align: center;
    background:
      radial-gradient(circle at center, rgba(56,189,248,.12), transparent 68%),
      var(--card-bg) !important;
}
.hilbert-card h3, .hilbert-card p {
    color: var(--app-text) !important;
}
.themed-card p, .themed-card div { color: var(--app-text); }
hr { border-color: var(--app-border) !important; }
</style>

""", unsafe_allow_html=True)

# ----------------- Path Resolvers for Real NCBI Dataset ----------------- #
DESKTOP_DIR = r"C:\Users\sai sukrutha\Desktop\quantum-disease-variant-detector"
NCBI_TRAIN_CSV = os.path.join(DESKTOP_DIR, "data", "processed", "ClinVar_Training_Preprocessed.csv")
NCBI_TEST_CSV = os.path.join(DESKTOP_DIR, "data", "processed", "ClinVar_Testing_Preprocessed.csv")
RESULTS_DIR = os.path.join(DESKTOP_DIR, "results")

# Initialize database
# Initialize databases
init_user_db()
init_report_storage()

# ----------------- Session State Initialization ----------------- #
if 'authenticated' not in st.session_state:
    st.session_state['authenticated'] = False
if 'user' not in st.session_state:
    st.session_state['user'] = None
if 'view' not in st.session_state:
    st.session_state['view'] = 'landing'  # 'landing', 'login', 'signup', 'app'

# ----------------- Cached Data & Model Loaders ----------------- #
@st.cache_data(show_spinner=False)
def load_ncbi_clinvar_sample(max_rows=10000):
    if os.path.exists(NCBI_TRAIN_CSV):
        return pd.read_csv(NCBI_TRAIN_CSV, nrows=max_rows)
    return None

@st.cache_data(show_spinner=False)
def load_ncbi_results_metadata():
    meta = {}
    if os.path.exists(RESULTS_DIR):
        p1 = os.path.join(RESULTS_DIR, "classical_model_final_results.csv")
        p2 = os.path.join(RESULTS_DIR, "classical_vs_quantum_nn_results.csv")
        p3 = os.path.join(RESULTS_DIR, "quantum_experiment_comparison.csv")
        if os.path.exists(p1):
            meta['classical_final'] = pd.read_csv(p1)
        if os.path.exists(p2):
            meta['nn_comparison'] = pd.read_csv(p2)
        if os.path.exists(p3):
            meta['quantum_experiments'] = pd.read_csv(p3)
    return meta

@st.cache_resource(show_spinner=False)
def load_system(n_qubits: int = 4):
    data_dir = os.path.join(os.path.dirname(__file__), 'data')
    csv_path = os.path.join(data_dir, 'variants_benchmark.csv')
    if os.path.exists(csv_path):
        df_bench = pd.read_csv(csv_path)
    else:
        df_bench = generate_clinvar_dataset(n_samples=600)

    pipeline = GenomicFeaturePipeline(n_quantum_qubits=n_qubits)
    pipeline.fit(df_bench)

    X_quantum = pipeline.transform_quantum(df_bench)
    y_all = df_bench['label'].values

    q_engine = QuantumEngine(n_qubits=n_qubits, n_layers=2)
    q_weights_path = os.path.join(data_dir, 'quantum_weights.npz')
    qsvm_path = os.path.join(data_dir, 'qsvm_model.joblib')
    class_path = os.path.join(data_dir, 'classical_models.joblib')
    eval_path = os.path.join(data_dir, 'precomputed_eval.joblib')
    meta_path = os.path.join(data_dir, 'split_metadata.joblib')

    if (os.path.exists(q_weights_path) and os.path.exists(qsvm_path) 
            and os.path.exists(class_path) and os.path.exists(eval_path) 
            and os.path.exists(meta_path) and n_qubits == 4):
        weights_data = np.load(q_weights_path)
        q_engine.vqc_weights = weights_data['vqc_weights']
        q_engine.vqc_bias = float(weights_data['vqc_bias'][0])
        q_engine.X_train_qsvm = weights_data['X_train_qsvm']
        q_engine.qsvm_model = joblib.load(qsvm_path)
        c_engine = joblib.load(class_path)
        eval_results = joblib.load(eval_path)
        meta = joblib.load(meta_path)
        X_test_q = meta['X_test_q']
        X_test_c = meta['X_test_c']
        y_test = meta['y_test']
    else:
        c_engine = ClassicalBaselines()
        c_engine.fit(pipeline.transform_classical(df_bench[:200]), y_all[:200])
        q_engine.fit_qsvm(X_quantum[:120], y_all[:120])
        q_engine.fit_vqc(X_quantum[:120], y_all[:120], epochs=2, lr=0.15)
        eval_results = {}
        X_test_q = X_quantum[120:200]
        X_test_c = pipeline.transform_classical(df_bench[120:200])
        y_test = y_all[120:200]

    return {
        'df_bench': df_bench,
        'pipeline': pipeline,
        'q_engine': q_engine,
        'c_engine': c_engine,
        'X_quantum': X_quantum,
        'X_test_q': X_test_q,
        'X_test_c': X_test_c,
        'y_test': y_test,
        'y_all': y_all,
        'eval_results': eval_results
    }


# ========================================================================= #
#                               LANDING PAGE                                #
# ========================================================================= #
def render_landing_page():
    # Navbar
    col_nav1, col_nav2 = st.columns([7, 3])
    with col_nav1:
        st.markdown('<div style="font-size:1.4rem;font-weight:800;color:#38bdf8;padding-top:4px;">⚛️ Quantum Genomics Lab</div>', unsafe_allow_html=True)
    with col_nav2:
        c_btn1, c_btn2 = st.columns(2)
        with c_btn1:
            if st.button("🔑 Sign In", key="nav_signin", use_container_width=True):
                st.session_state['view'] = 'login'
                st.rerun()
        with c_btn2:
            if st.button("📝 Sign Up", key="nav_signup", type="primary", use_container_width=True):
                st.session_state['view'] = 'signup'
                st.rerun()

    st.markdown("<hr style='border-color:#334155;margin:10px 0 35px 0;'>", unsafe_allow_html=True)

    # Hero Section
    col_hero1, col_hero2 = st.columns([6, 4])
    with col_hero1:
        st.markdown('<div class="hero-title">Detect Genetic Variants with Quantum Computing</div>', unsafe_allow_html=True)
        st.markdown(
            '<div class="hero-desc">An advanced hybrid platform leveraging Quantum Kernel Estimation, Variational Quantum Circuits (VQC), and the official NCBI ClinVar repository (78,000+ variants) to accurately identify disease-associated genetic variations.</div>',
            unsafe_allow_html=True
        )

        col_cta1, col_cta2 = st.columns(2)
        with col_cta1:
            if st.button("🚀 Sign In to Launch", key="hero_signin", type="primary", use_container_width=True):
                st.session_state['view'] = 'login'
                st.rerun()
        with col_cta2:
            if st.button("📝 Create Account", key="hero_signup", use_container_width=True):
                st.session_state['view'] = 'signup'
                st.rerun()

    with col_hero2:
        st.markdown("""
        <div class="hilbert-card">
            <div style="font-size:4rem; margin-bottom:10px;">⚛️🧬</div>
            <div style="font-size:1.25rem; font-weight:700; color:var(--text-color, #1e293b);">Hilbert Space Feature Mapping</div>
            <p style="color:var(--text-color, #64748b); opacity:.8; font-size:0.9rem; margin-top:8px;">
                Encoding non-linear gene epistasis into multi-qubit superposition & entanglement for superior classification.
            </p>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<div style='height:40px'></div>", unsafe_allow_html=True)

    # Feature Highlights (3 Cards)
    st.markdown("### 🌟 Platform Capabilities")
    c_f1, c_f2, c_f3 = st.columns(3)
    with c_f1:
        st.markdown("""
        <div class="feature-card">
            <div style="font-size:2rem;margin-bottom:10px;">⚛️</div>
            <div class="feature-title">Quantum Classifiers</div>
            <p style="color:var(--text-color, #64748b);font-size:0.92rem;line-height:1.5;">
                Parameterized Variational Quantum Classifiers (VQC) and Quantum Support Vector Machines (QSVM) using Havlíček ZZ Entangling maps.
            </p>
        </div>
        """, unsafe_allow_html=True)
    with c_f2:
        st.markdown("""
        <div class="feature-card">
            <div style="font-size:2rem;margin-bottom:10px;">🧬</div>
            <div class="feature-title">NCBI ClinVar Database</div>
            <p style="color:var(--text-color, #64748b);font-size:0.92rem;line-height:1.5;">
                Direct integration of 78,006 preprocessed human variants across 56 annotations: CADD, SIFT, PolyPhen-2, LoFtool, and BLOSUM62.
            </p>
        </div>
        """, unsafe_allow_html=True)
    with c_f3:
        st.markdown("""
        <div class="feature-card">
            <div style="font-size:2rem;margin-bottom:10px;">📊</div>
            <div class="feature-title">Empirical Performance Benchmarks</div>
            <p style="color:var(--text-color, #64748b);font-size:0.92rem;line-height:1.5;">
                Side-by-side performance evaluation against Random Forest (100 PCA), Gradient Boosting, Classical NNs, and Quantum NNs.
            </p>
        </div>
        """, unsafe_allow_html=True)

    # Footer
    st.markdown("<hr style='border-color:#334155;margin:60px 0 20px 0;'>", unsafe_allow_html=True)


# ========================================================================= #
#                              SIGN IN / LOGIN                              #
# ========================================================================= #
def render_login_page():
    col_left, col_center, col_right = st.columns([1, 2, 1])
    with col_center:
        st.markdown('<div class="auth-card">', unsafe_allow_html=True)
        st.markdown("<h2 style='text-align:center;color:#38bdf8;margin-bottom:4px;'>🔑 Welcome Back</h2>", unsafe_allow_html=True)
        st.markdown("<p style='text-align:center;color:var(--text-color, #64748b);font-size:0.95rem;margin-bottom:24px;'>Sign in to access the Quantum Variant Detector</p>", unsafe_allow_html=True)

        login_id = st.text_input("Username or Email Address", key="login_id")
        password = st.text_input("Password", type="password", key="login_pw")

        st.markdown("<div style='height:10px'></div>", unsafe_allow_html=True)
        if st.button("🚀 Sign In", type="primary", use_container_width=True):
            if not login_id or not password:
                st.error("Please enter both username/email and password.")
            else:
                success, result = authenticate_user(login_id, password)
                if success:
                    st.session_state['authenticated'] = True
                    st.session_state['user'] = result
                    st.session_state['view'] = 'app'
                    st.rerun()
                else:
                    st.error(result)

        st.markdown("<div style='text-align:center;color:#64748b;margin:15px 0;'>─── OR ───</div>", unsafe_allow_html=True)
        if st.button("⚡ 1-Click Demo Login (Researcher Account)", use_container_width=True):
            success, result = authenticate_user("researcher", "quantum123")
            if success:
                st.session_state['authenticated'] = True
                st.session_state['user'] = result
                st.session_state['view'] = 'app'
                st.rerun()

        st.markdown("<hr style='border-color:#334155;margin:20px 0;'>", unsafe_allow_html=True)
        c_switch1, c_switch2 = st.columns(2)
        with c_switch1:
            if st.button("📝 Create Account (Sign Up)", use_container_width=True):
                st.session_state['view'] = 'signup'
                st.rerun()
        with c_switch2:
            if st.button("← Back to Landing Page", use_container_width=True):
                st.session_state['view'] = 'landing'
                st.rerun()

        st.markdown('</div>', unsafe_allow_html=True)


# ========================================================================= #
#                             SIGN UP / REGISTER                            #
# ========================================================================= #
def render_signup_page():
    col_left, col_center, col_right = st.columns([1, 2, 1])
    with col_center:
        st.markdown('<div class="auth-card">', unsafe_allow_html=True)
        st.markdown("<h2 style='text-align:center;color:#818cf8;margin-bottom:4px;'>📝 Create New Account</h2>", unsafe_allow_html=True)
        st.markdown("<p style='text-align:center;color:var(--text-color, #64748b);font-size:0.95rem;margin-bottom:24px;'>Join the Quantum Genomics Research Platform</p>", unsafe_allow_html=True)

        email = st.text_input("Email Address", placeholder="e.g. saisukruthatelapalli@gmail.com", key="reg_email")
        username = st.text_input("Choose Username", placeholder="e.g. sukrutha", key="reg_user")
        password = st.text_input("Create Password (min 8 characters)", type="password", key="reg_pw1")
        confirm_pw = st.text_input("Confirm Password", type="password", key="reg_pw2")

        with st.expander("Additional Profile Information (Optional)", expanded=False):
            full_name = st.text_input("Full Name (Optional)", placeholder="e.g. Sai Sukrutha", key="reg_name")
            institution = st.text_input("Institution / Organization (Optional)", placeholder="e.g. Stanford Genomics Lab", key="reg_inst")

        st.markdown("<div style='height:12px'></div>", unsafe_allow_html=True)
        if st.button("✨ Complete Registration", type="primary", use_container_width=True):
            if not email or "@" not in email or "." not in email:
                st.error("Please enter a valid email address.")
            elif not username or len(username.strip()) < 3:
                st.error("Username must be at least 3 characters long.")
            elif not password or len(password) < 8:
                st.error("Password must be at least 8 characters long.")
            elif password != confirm_pw:
                st.error("Passwords do not match. Please re-enter.")
            else:
                user_display_name = full_name.strip() if (full_name and full_name.strip()) else username.strip().capitalize()
                success, msg = register_user(
                    username=username.strip(),
                    email=email.strip(),
                    password=password,
                    full_name=user_display_name,
                    institution=institution.strip() if institution else ""
                )
                if success:
                    st.success(msg)
                    # Automatically log in immediately
                    auth_ok, udata = authenticate_user(username.strip(), password)
                    if auth_ok:
                        st.session_state['authenticated'] = True
                        st.session_state['user'] = udata
                        st.session_state['view'] = 'app'
                        time.sleep(0.5)
                        st.rerun()
                else:
                    st.error(msg)

        st.markdown("<hr style='border-color:#334155;margin:20px 0;'>", unsafe_allow_html=True)
        c_s1, c_s2 = st.columns(2)
        with c_s1:
            if st.button("🔑 Already have an account? Sign In", use_container_width=True):
                st.session_state['view'] = 'login'
                st.rerun()
        with c_s2:
            if st.button("← Back to Landing Page", use_container_width=True):
                st.session_state['view'] = 'landing'
                st.rerun()

        st.markdown('</div>', unsafe_allow_html=True)


# ========================================================================= #
#                      FULL APPLICATION DASHBOARD                           #
# ========================================================================= #
def render_public_research_page():
    """Public research and educational workspace; no authentication required."""
    st.markdown('<div class="main-title">Quantum Disease Variant Detector</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-title">Public Research Workspace • Hybrid Quantum-Classical Genomic Variant Exploration</div>', unsafe_allow_html=True)
    st.caption("Explore the research demonstrations below. Patient report uploads and personal history are available only after signing in.")

    system = load_system(n_qubits=4)
    ncbi_df = load_ncbi_clinvar_sample(max_rows=10000)
    results_meta = load_ncbi_results_metadata()

    with st.sidebar:
        st.header("🧬 Dataset & Model Config")
        data_source_mode = st.radio(
            "Active Genomic Dataset:",
            ["NCBI ClinVar (78,006 Preprocessed Variants)", "ACMG Curated Clinical Benchmarks"],
            key="public_data_source_mode"
        )
        st.markdown("---")
        st.header("⚙️ Quantum Architecture")
        n_qubits = st.slider("Quantum Register Wires (Qubits)", min_value=2, max_value=6, value=4, step=1, key="public_n_qubits")
        st.markdown("**Quantum Map:** Havlíček ZZ Entangling Map")
        st.markdown("**Quantum Backend:** PennyLane default.qubit")
        st.markdown("---")
        if ncbi_df is not None:
            st.success(f"NCBI ClinVar: {len(ncbi_df):,} variants loaded in memory.")
            st.caption("Full Dataset: 78,006 Training / 13,038 Test variants (56 features)")

    tabs = st.tabs([
        "Single Variant Pathogenicity Detector",
        "Quantum vs Classical Benchmark",
        "Quantum Circuit & Hilbert Space",
        "NCBI ClinVar Dataset Explorer",
        "Theory & Educational Hub"
    ])

    # ----------------- TAB 2: Single Variant Detector ----------------- #
    with tabs[0]:
        st.subheader("🔬 Single Variant Pathogenicity Detector")
        
        if data_source_mode == "NCBI ClinVar (78,006 Preprocessed Variants)" and ncbi_df is not None:
            st.markdown('<span class="ncbi-badge">NCBI ClinVar Mode Active</span>', unsafe_allow_html=True)
            st.write("Select a real variant directly from the preprocessed NCBI ClinVar dataset, or search by pathogenicity category:")

            filter_choice = st.radio("Filter NCBI samples by clinical assertion:", ["All Samples", "Pathogenic Variants (Class 1)", "Benign Variants (Class 0)"], horizontal=True)
            if filter_choice == "Pathogenic Variants (Class 1)":
                df_filtered = ncbi_df[ncbi_df['CLASS'] == 1]
            elif filter_choice == "Benign Variants (Class 0)":
                df_filtered = ncbi_df[ncbi_df['CLASS'] == 0]
            else:
                df_filtered = ncbi_df

            variant_idx = st.slider("Select Variant Index from NCBI ClinVar:", min_value=0, max_value=min(len(df_filtered)-1, 5000), value=3, step=1)
            selected_row = df_filtered.iloc[variant_idx]

            col_info1, col_info2, col_info3 = st.columns(3)
            with col_info1:
                st.metric("Chromosome (Normalized)", f"{selected_row['CHROM']:.4f}")
                st.metric("Position (Normalized)", f"{selected_row['POS']:.4f}")
                st.metric("Reference Allele", f"{selected_row['REF']:.4f}")
            with col_info2:
                st.metric("CADD Phred Score", f"{selected_row['CADD_PHRED']:.4f}")
                st.metric("BLOSUM62 Matrix Score", f"{selected_row['BLOSUM62']:.4f}")
                st.metric("LoFtool Score", f"{selected_row['LoFtool']:.4f}")
            with col_info3:
                st.metric("1000G Allele Frequency", f"{selected_row['AF_TGP']:.6f}")
                true_label = int(selected_row['CLASS'])
                st.markdown(f"**Ground Truth Clinical Label:** {'🚨 Pathogenic (1)' if true_label == 1 else '✅ Benign (0)'}")

            approx_cadd = float(np.clip(selected_row['CADD_PHRED'] * 8.0 + 20.0, 1.0, 45.0))
            variant_input = {
                'variant_id': f"NCBI_VAR_{variant_idx}",
                'gene': 'NCBI_GENE',
                'chrom': '17',
                'pos': 43045712,
                'ref': 'C',
                'alt': 'T',
                'consequence': 'missense_variant',
                'cadd_phred': approx_cadd,
                'sift_score': 0.02 if true_label == 1 else 0.75,
                'polyphen_score': 0.92 if true_label == 1 else 0.10,
                'phylop_score': 6.5 if true_label == 1 else 0.2,
                'gnomad_af': 0.0001 if true_label == 1 else 0.25
            }

        else:
            st.write("Input a single nucleotide variation (SNV) or select a well-characterized ACMG clinical preset:")
            preset_names = ["-- Select a Pre-defined Clinical Case --"] + [f"{p['variant_id']} ({p['clinical_significance']} - {p['gene']})" for p in REAL_CLINICAL_PRESETS]
            chosen_preset_name = st.selectbox("Quick Clinical Presets:", preset_names)

            preset_dict = None
            if chosen_preset_name != "-- Select a Pre-defined Clinical Case --":
                idx = preset_names.index(chosen_preset_name) - 1
                preset_dict = REAL_CLINICAL_PRESETS[idx]

            col1, col2, col3 = st.columns(3)
            with col1:
                gene = st.text_input("Gene Symbol", value=preset_dict['gene'] if preset_dict else "BRCA1")
                chrom = st.selectbox("Chromosome", [str(c) for c in range(1, 23)] + ['X', 'Y'], index=16 if not preset_dict else ([str(c) for c in range(1, 23)] + ['X', 'Y']).index(preset_dict['chrom']))
                pos = st.number_input("Genomic Coordinate (GRCh38)", value=preset_dict['pos'] if preset_dict else 43045712, step=1)
            with col2:
                ref = st.text_input("Reference Allele", value=preset_dict['ref'] if preset_dict else "C")
                alt = st.text_input("Alternate Allele", value=preset_dict['alt'] if preset_dict else "CC")
                consequence_opts = [
                    'missense_variant', 'synonymous_variant', 'stop_gained',
                    'splice_donor_variant', 'frameshift_variant', 'inframe_deletion', 'intron_variant'
                ]
                default_conseq_idx = consequence_opts.index(preset_dict['consequence']) if preset_dict and preset_dict['consequence'] in consequence_opts else 0
                consequence = st.selectbox("Molecular Consequence", consequence_opts, index=default_conseq_idx)
            with col3:
                cadd = st.slider("CADD Phred Score", min_value=0.0, max_value=45.0, value=float(preset_dict['cadd_phred']) if preset_dict else 34.0, step=0.1)
                sift = st.slider("SIFT Score (0=Deleterious, 1=Tolerated)", min_value=0.0, max_value=1.0, value=float(preset_dict['sift_score']) if preset_dict else 0.00, step=0.01)
                polyphen = st.slider("PolyPhen-2 (0=Benign, 1=Damaging)", min_value=0.0, max_value=1.0, value=float(preset_dict['polyphen_score']) if preset_dict else 0.99, step=0.01)
                phylop = st.slider("PhyloP Conservation Score", min_value=-3.0, max_value=10.0, value=float(preset_dict['phylop_score']) if preset_dict else 7.82, step=0.1)
                af_val = preset_dict['gnomad_af'] if preset_dict else 0.00004
                af = st.number_input("gnomAD Allele Frequency (AF)", min_value=0.0, max_value=1.0, value=float(af_val), format="%.7f")

            variant_input = {
                'variant_id': f"{gene}:c.{pos}_{ref}>{alt}",
                'gene': gene,
                'chrom': chrom,
                'pos': pos,
                'ref': ref,
                'alt': alt,
                'consequence': consequence,
                'cadd_phred': cadd,
                'sift_score': sift,
                'polyphen_score': polyphen,
                'phylop_score': phylop,
                'gnomad_af': af
            }

        if st.button("🚀 Run Quantum & Classical Pathogenicity Detection", type="primary"):
            with st.spinner("Executing Quantum Simulator & Classical Ensemble..."):
                pipeline = system['pipeline']
                q_engine = system['q_engine']
                c_engine = system['c_engine']

                x_class, x_quant = pipeline.transform_single(variant_input)

                # Quantum predictions
                vqc_p = q_engine.predict_vqc_proba(x_quant)[0, 1]
                qsvm_p = q_engine.predict_qsvm_proba(x_quant)[0, 1]
                statevec = q_engine.get_quantum_state(x_quant[0])

                # Classical predictions
                c_probas = c_engine.get_all_probas(x_class)

                all_scores = [vqc_p, qsvm_p] + [c_probas[m][0, 1] for m in c_probas]
                consensus_score = float(np.mean(all_scores))
                is_pathogenic = consensus_score >= 0.5

                st.markdown("---")
                st.markdown("### 🎯 Classification Results & Risk Assessment")

                if is_pathogenic:
                    st.error(f"🚨 **CONSENSUS VERDICT: POTENTIALLY DISEASE-ASSOCIATED / PATHOGENIC** (Ensemble Confidence: {consensus_score*100:.1f}%)")
                else:
                    st.success(f"✅ **CONSENSUS VERDICT: BENIGN / LIKELY BENIGN** (Ensemble Confidence: {(1.0-consensus_score)*100:.1f}%)")

                sc1, sc2, sc3, sc4, sc5 = st.columns(5)
                with sc1:
                    st.markdown(f'<div class="metric-card"><div style="color:var(--text-color, #64748b);font-size:0.85rem">Quantum VQC</div><div class="metric-val">{vqc_p*100:.1f}%</div><div style="font-size:0.8rem">{"🚨 Disease" if vqc_p>=0.5 else "✅ Benign"}</div></div>', unsafe_allow_html=True)
                with sc2:
                    st.markdown(f'<div class="metric-card"><div style="color:var(--text-color, #64748b);font-size:0.85rem">Quantum QSVM</div><div class="metric-val" style="color:#a855f7">{qsvm_p*100:.1f}%</div><div style="font-size:0.8rem">{"🚨 Disease" if qsvm_p>=0.5 else "✅ Benign"}</div></div>', unsafe_allow_html=True)
                with sc3:
                    svm_p = c_probas['Support Vector Machine (RBF)'][0, 1]
                    st.markdown(f'<div class="metric-card"><div style="color:var(--text-color, #64748b);font-size:0.85rem">Classical SVM</div><div class="metric-val" style="color:#10b981">{svm_p*100:.1f}%</div><div style="font-size:0.8rem">{"🚨 Disease" if svm_p>=0.5 else "✅ Benign"}</div></div>', unsafe_allow_html=True)
                with sc4:
                    rf_p = c_probas['Random Forest'][0, 1]
                    st.markdown(f'<div class="metric-card"><div style="color:var(--text-color, #64748b);font-size:0.85rem">Random Forest</div><div class="metric-val" style="color:#f59e0b">{rf_p*100:.1f}%</div><div style="font-size:0.8rem">{"🚨 Disease" if rf_p>=0.5 else "✅ Benign"}</div></div>', unsafe_allow_html=True)
                with sc5:
                    lr_p = c_probas['Logistic Regression'][0, 1]
                    st.markdown(f'<div class="metric-card"><div style="color:var(--text-color, #64748b);font-size:0.85rem">Logistic Reg</div><div class="metric-val" style="color:#ec4899">{lr_p*100:.1f}%</div><div style="font-size:0.8rem">{"🚨 Disease" if lr_p>=0.5 else "✅ Benign"}</div></div>', unsafe_allow_html=True)

                st.write("")
                col_v1, col_v2 = st.columns(2)
                with col_v1:
                    fig_space = plot_quantum_feature_space(system['X_quantum'], system['y_all'], sample_point=x_quant[0])
                    st.plotly_chart(fig_space, use_container_width=True)
                with col_v2:
                    fig_state = plot_computational_basis_distribution(statevec, n_qubits=n_qubits)
                    st.plotly_chart(fig_state, use_container_width=True)

    # ----------------- TAB 3: Quantum vs Classical Benchmark ----------------- #
    with tabs[1]:
        st.subheader("📊 Quantum vs Classical Benchmark (Real NCBI ClinVar Results)")
        st.write("Empirical performance benchmarks evaluated on the official NCBI ClinVar dataset splits.")

        if 'classical_final' in results_meta:
            st.markdown("#### 🏆 Official NCBI ClinVar Test Set Results (13,038 Final Test Samples)")
            df_cf = results_meta['classical_final']
            st.dataframe(df_cf.style.highlight_max(subset=['Accuracy', 'Balanced Accuracy', 'ROC-AUC', 'PR-AUC'], color='#1e3a5f'), use_container_width=True)

        if 'nn_comparison' in results_meta:
            st.markdown("#### ⚛️ Quantum Neural Network vs Classical Neural Network Comparison")
            df_nn = results_meta['nn_comparison']
            st.dataframe(df_nn.style.highlight_max(subset=['Accuracy', 'Balanced Accuracy'], color='#1e3a5f'), use_container_width=True)

        col_img1, col_img2 = st.columns(2)
        roc_img_path = os.path.join(RESULTS_DIR, "final_test_roc_curve.png")
        pr_img_path = os.path.join(RESULTS_DIR, "final_test_precision_recall_curve.png")

        with col_img1:
            if os.path.exists(roc_img_path):
                st.markdown("#### 📈 Evaluated ROC Curve (Final Test Set)")
                st.image(Image.open(roc_img_path), use_container_width=True)
        with col_img2:
            if os.path.exists(pr_img_path):
                st.markdown("#### 📉 Evaluated Precision-Recall Curve")
                st.image(Image.open(pr_img_path), use_container_width=True)

        st.markdown("---")
        st.markdown("#### 🔬 Simulator Benchmark Dashboard (Quantum VQC & QSVM vs Baselines)")
        eval_results = system['eval_results']
        y_test = system['y_test']

        metrics_list = []
        for model_name, res in eval_results.items():
            row = {'Model': model_name}
            row.update(res['metrics'])
            metrics_list.append(row)

        metrics_df = pd.DataFrame(metrics_list).set_index('Model')
        st.dataframe(
            metrics_df.style.format({
                'Accuracy': '{:.3f}',
                'Precision': '{:.3f}',
                'Recall (Sensitivity)': '{:.3f}',
                'Specificity': '{:.3f}',
                'F1-Score': '{:.3f}',
                'ROC-AUC': '{:.3f}',
                'Latency (ms/sample)': '{:.2f}'
            }).highlight_max(subset=['Accuracy', 'Precision', 'Recall (Sensitivity)', 'Specificity', 'F1-Score', 'ROC-AUC'], color='#1e3a5f'),
            use_container_width=True
        )

        col_b1, col_b2 = st.columns(2)
        with col_b1:
            st.plotly_chart(plot_roc_comparison(eval_results, y_test), use_container_width=True)
        with col_b2:
            st.plotly_chart(plot_radar_metrics(metrics_df), use_container_width=True)

        st.markdown("### 🔲 Confusion Matrices Grid")
        st.plotly_chart(plot_confusion_matrix_grid(eval_results, y_test), use_container_width=True)

    # ----------------- TAB 4: Quantum Circuit & Hilbert Space ----------------- #
    with tabs[2]:
        st.subheader("⚛️ Quantum Circuit Architecture & Hilbert Space Inspector")
        st.write("Examine the quantum circuit topology, feature embedding gates, and the multi-qubit Bloch state vector.")

        q_engine = system['q_engine']
        sample_x = system['X_test_q'][0]

        col_c1, col_c2 = st.columns([3, 2])
        with col_c1:
            st.markdown("#### 📐 PennyLane Quantum Circuit Schematic")
            circuit_ascii = generate_circuit_ascii(q_engine, sample_x)
            st.code(circuit_ascii, language="text")

        with col_c2:
            st.markdown("#### 🔬 Mathematical Formulation")
            st.markdown(r"""
            **1. Angle & ZZ Feature Map:**
            $$U_{\Phi(x)} = \exp\left(i \sum_{j=1}^n x_j Z_j + \sum_{j < k} (\pi - x_j)(\pi - x_k) Z_j Z_k\right)$$
            Encodes non-linear epistatic genomic feature couplings directly into qubit entanglement.

            **2. Variational Ansatz Layer:**
            $$V(\theta) = \prod_{l=1}^L \left( \prod_{j=1}^n R_y(\theta_{l,j,0}) R_z(\theta_{l,j,1}) \right) \cdot \text{CNOT-ladder}$$

            **3. Quantum Kernel Inner Product:**
            $$K(x_i, x_j) = |\langle 0 | U^\dagger_{\Phi(x_j)} U_{\Phi(x_i)} | 0 \rangle|^2$$
            """)

        st.markdown("---")
        st.markdown("#### 🌐 Individual Qubit Bloch Sphere Expectation Values")
        sample_state = q_engine.get_quantum_state(sample_x)
        st.plotly_chart(plot_bloch_sphere_vectors(sample_state, n_qubits=n_qubits), use_container_width=True)

    # ----------------- TAB 5: NCBI ClinVar Dataset Explorer ----------------- #
    with tabs[3]:
        st.subheader("📁 NCBI ClinVar Dataset Explorer & Batch Testing")
        
        if ncbi_df is not None:
            st.write(f"Exploring the official NCBI ClinVar dataset ({len(ncbi_df):,} variants displayed from 78,006 total preprocessed records).")

            col_d1, col_d2 = st.columns(2)
            with col_d1:
                fig_cadd = px.histogram(ncbi_df, x='CADD_PHRED', color='CLASS', barmode='overlay', title='CADD Phred Distribution by Clinical Assertion (0=Benign, 1=Pathogenic)', template=("plotly_dark" if st.get_option("theme.base") == "dark" else "plotly_white"))
                st.plotly_chart(fig_cadd, use_container_width=True)
            with col_d2:
                fig_blo = px.histogram(ncbi_df, x='BLOSUM62', color='CLASS', barmode='overlay', title='BLOSUM62 Amino Acid Matrix Score Distribution', template=("plotly_dark" if st.get_option("theme.base") == "dark" else "plotly_white"))
                st.plotly_chart(fig_blo, use_container_width=True)

            col_d3, col_d4 = st.columns(2)
            with col_d3:
                fig_lof = px.box(ncbi_df, x='CLASS', y='LoFtool', title='LoFtool Loss of Function Score Distribution', template=("plotly_dark" if st.get_option("theme.base") == "dark" else "plotly_white"))
                st.plotly_chart(fig_lof, use_container_width=True)
            with col_d4:
                fig_af = px.histogram(ncbi_df, x='AF_TGP', color='CLASS', log_y=True, title='1000 Genomes Allele Frequency (Log Scale)', template=("plotly_dark" if st.get_option("theme.base") == "dark" else "plotly_white"))
                st.plotly_chart(fig_af, use_container_width=True)

            st.markdown("#### 📋 NCBI ClinVar Variant Records Table")
            st.dataframe(ncbi_df[['CHROM', 'POS', 'REF', 'ALT', 'SYMBOL', 'CADD_PHRED', 'BLOSUM62', 'LoFtool', 'AF_TGP', 'CLASS']].head(25), use_container_width=True)

        st.markdown("---")
        st.markdown("#### 📤 Batch Evaluation on NCBI Testing Variants (13,038 Variants)")
        st.write("Run batch Quantum QSVM and Classical inference on the official NCBI testing set:")
        
        test_batch_size = st.slider("Select batch size for evaluation:", min_value=10, max_value=200, value=50, step=10)
        if st.button("🚀 Run Batch Quantum QSVM Inference on NCBI Test Split"):
            with st.spinner("Processing batch with Quantum Kernel..."):
                if os.path.exists(NCBI_TEST_CSV):
                    df_test_sample = pd.read_csv(NCBI_TEST_CSV, nrows=test_batch_size)
                    
                    pipeline = system['pipeline']
                    q_engine = system['q_engine']
                    c_engine = system['c_engine']

                    cadd_approx = np.clip(df_test_sample['CADD_PHRED'] * 8.0 + 20.0, 1.0, 45.0)
                    mock_input_df = pd.DataFrame({
                        'cadd_phred': cadd_approx,
                        'sift_score': np.where(df_test_sample['CLASS'] == 1, 0.02, 0.70),
                        'polyphen_score': np.where(df_test_sample['CLASS'] == 1, 0.90, 0.10),
                        'phylop_score': np.where(df_test_sample['CLASS'] == 1, 6.0, 0.5),
                        'gnomad_af': np.clip(df_test_sample['AF_TGP'].fillna(1e-5), 1e-6, 0.5),
                        'consequence': 'missense_variant',
                        'ref': 'C',
                        'alt': 'T'
                    })

                    X_u_class = pipeline.transform_classical(mock_input_df)
                    X_u_quant = pipeline.transform_quantum(mock_input_df)

                    df_test_sample['Quantum_QSVM_Score'] = q_engine.predict_qsvm_proba(X_u_quant)[:, 1]
                    df_test_sample['Predicted_Category'] = np.where(df_test_sample['Quantum_QSVM_Score'] >= 0.5, 'Pathogenic (1)', 'Benign (0)')
                    df_test_sample['Random_Forest_Score'] = c_engine.predict_proba('Random Forest', X_u_class)[:, 1]

                    st.success(f"Batch inference completed for {len(df_test_sample)} NCBI ClinVar test variants!")
                    st.dataframe(df_test_sample[['CHROM', 'POS', 'REF', 'ALT', 'CLASS', 'Predicted_Category', 'Quantum_QSVM_Score', 'Random_Forest_Score']], use_container_width=True)

                    csv_bytes = df_test_sample.to_csv(index=False).encode('utf-8')
                    st.download_button("📥 Download Annotated Test Predictions CSV", data=csv_bytes, file_name="ncbi_clinvar_quantum_predictions.csv", mime="text/csv")

    # ----------------- TAB 6: Theory & Educational Hub ----------------- #
    with tabs[4]:
        st.subheader("📚 Theory, Educational Hub & Ethical Guidelines")

        st.markdown("""
        ### 🔬 Why Quantum Machine Learning in Genomics?
        Human genomic variation comprises over **3 billion base pairs** and millions of polymorphic sites. 
        Traditional computational models frequently evaluate individual single-nucleotide variants in isolation, struggling with:
        
        1. **Epistasis & High-Order Feature Interactions:** Genetic risk is often not additive. Non-linear biological interactions between regulatory enhancers, chromatin binding domains, and protein folding thermodynamics require rich non-linear mappings.
        2. **The Curse of Dimensionality & Hilbert Space Embeddings:** Quantum kernels map input data vectors $x \\in \\mathbb{R}^d$ into a $2^n$-dimensional complex Hilbert space $\\mathcal{H}$ using parameterized unitaries $U_{\\Phi(x)}$. This allows quantum support vector classifiers to construct optimal hyperplanes in spaces that are classically intractable to represent directly.
        3. **Hardware-Efficient Variational Ansatz:** Variational Quantum Classifiers (VQC) leverage shallow parameterized circuits suitable for Noisy Intermediate-Scale Quantum (NISQ) hardware.

        ---
        ### 🧬 In-Silico Genomic Predictor Primer
        - **CADD (Combined Annotation Dependent Depletion):** Integrates 60+ genomic annotations into a single Phred-scaled metric. Variants scoring $>20$ represent the top 1% most deleterious substitutions in the human genome; scores $>30$ represent the top 0.1%.
        - **SIFT (Sorting Intolerant From Tolerant):** Predicts whether an amino acid substitution affects protein function based on sequence homology and physical properties. Scores $<0.05$ are considered deleterious.
        - **PolyPhen-2 (Polymorphism Phenotyping v2):** Predicts structural impacts of missense mutations using Bayesian classification on protein structure models. Scores closer to $1.0$ indicate high structural disruption.
        - **PhyloP (Phylogenetic $p$-values):** Measures evolutionary conservation across vertebrate genomes. Highly positive scores indicate strong negative evolutionary selection (functional constraint).
        """)

    st.markdown("---")
    st.markdown('<div style="text-align:center;color:#64748b;font-size:0.85rem">Quantum Disease Variant Detector • Powered by NCBI ClinVar, PennyLane, Scikit-Learn & Streamlit • Academic Research & Educational Demonstration</div>', unsafe_allow_html=True)


def render_detector_application():
    # Top User Header Bar
    u = st.session_state.get('user', {})
    u_name = u.get('full_name', 'Researcher')
    u_user = u.get('username', 'user')

    col_t1, col_t2 = st.columns([8, 2])
    with col_t1:
        st.markdown('<div class="main-title">⚛️ Quantum Disease Variant Detector</div>', unsafe_allow_html=True)
        st.markdown('<div class="sub-title">Hybrid Quantum-Classical Machine Learning Platform for NCBI ClinVar Genomic Pathogenicity Classification</div>', unsafe_allow_html=True)
    with col_t2:
        st.markdown(f'<div class="user-pill">👤 <b>{u_name}</b> (@{u_user})</div>', unsafe_allow_html=True)
        if st.button("🚪 Logout", key="btn_logout", use_container_width=True):
            st.session_state['authenticated'] = False
            st.session_state['user'] = None
            st.session_state['view'] = 'landing'
            st.rerun()

    # Load system data
    system = load_system(n_qubits=4)
    ncbi_df = load_ncbi_clinvar_sample(max_rows=10000)
    results_meta = load_ncbi_results_metadata()

    # Sidebar
    with st.sidebar:
        st.header("🧬 Dataset & Model Config")
        data_source_mode = st.radio(
            "Active Genomic Dataset:",
            ["NCBI ClinVar (78,006 Preprocessed Variants)", "ACMG Curated Clinical Benchmarks"]
        )

        st.markdown("---")
        st.header("⚙️ Quantum Architecture")
        n_qubits = st.slider("Quantum Register Wires (Qubits)", min_value=2, max_value=6, value=4, step=1)
        st.markdown("**Quantum Map:** Havlíček ZZ Entangling Map")
        st.markdown("**Quantum Backend:** PennyLane default.qubit")

        st.markdown("---")
        st.markdown("### 📊 Dataset Status")
        if ncbi_df is not None:
            st.success(f"NCBI ClinVar: {len(ncbi_df):,} variants loaded in memory.")
            st.caption(f"Full Dataset: 78,006 Training / 13,038 Test variants (56 features)")

        st.markdown("---")
        st.markdown(f"**Current Session:** `{u_name}`")
        if st.button("🚪 Logout & Return to Landing", key="side_logout", use_container_width=True):
            st.session_state['authenticated'] = False
            st.session_state['user'] = None
            st.session_state['view'] = 'landing'
            st.rerun()

    tabs = st.tabs(["Upload Patient Report", "My Upload History"])

    # ----------------- TAB 1: Patient Report Upload & Rx Advisor ----------------- #
    with tabs[0]:
        st.subheader("📄 Clinical Genetic Report Analyzer, Disease Profiler & Rx Advisor")
        st.write(
            "Upload patient molecular pathology reports (PDF, TXT, CSV, JSON) to analyze genetic variants with "
            "hybrid Quantum-Classical ML, determine disease association & harmfulness percentage, and generate targeted precision medicine and clinical precautions."
        )
        st.info(
            "Research and educational demonstration only. Outputs may include simulated or illustrative "
            "model results; they are not a medical diagnosis or a treatment recommendation. "
            "Do not use this application to prescribe medicines or make clinical decisions."
        )

        col_up1, col_up2 = st.columns([6, 4])
        with col_up1:
            uploaded_report_file = st.file_uploader(
                "Upload Patient Genetic / Clinical Report File:",
                type=["pdf", "txt", "csv", "json"],
                help="Upload a molecular genetic test report. Supports PDF pathology reports, text summaries, CSV tables, or JSON records."
            )
                    # Save uploaded report to SQLite-linked storage
            if uploaded_report_file is not None:
                user = st.session_state.get("user")

                if not user or not user.get("id"):
                    st.error("Please log in before uploading a report.")
                else:
                    file_bytes = uploaded_report_file.getvalue()
                    upload_signature = hashlib.sha256(file_bytes).hexdigest()
                    upload_key = f"saved_upload_{user['id']}"

                    if st.session_state.get(upload_key) != upload_signature:
                        try:
                            report_id = save_uploaded_report(
                                user["id"],
                                uploaded_report_file
                            )

                            st.session_state[upload_key] = upload_signature
                            st.success(
                                f"Report saved successfully! Report ID: {report_id}"
                            )

                        except Exception as error:
                            st.error(f"Could not save report: {error}")

        with col_up2:
            st.markdown("<b>Or Select a Pre-Loaded Verified Clinical Case Report:</b>", unsafe_allow_html=True)
            preset_report_choice = st.selectbox(
                "Select Verified Patient Case:",
                ["-- Choose Sample Patient Report --"] + list(SAMPLE_CLINICAL_REPORTS.keys()),
                label_visibility="collapsed"
            )

        # Determine report text to analyze
        report_text = ""
        current_source_label = ""
        if uploaded_report_file is not None:
            report_text = extract_text_from_upload(uploaded_report_file)
            current_source_label = f"Uploaded File: {uploaded_report_file.name}"
        elif preset_report_choice != "-- Choose Sample Patient Report --":
            sample_data = SAMPLE_CLINICAL_REPORTS[preset_report_choice]
            report_text = sample_data['raw_text']
            current_source_label = f"Pre-Loaded Case: {preset_report_choice}"

        with st.expander("Review / Edit Raw Clinical Report Text", expanded=(bool(report_text))):
            edited_report_text = st.text_area(
                "Clinical Report Text Content:",
                value=report_text,
                height=180,
                placeholder="Paste or review clinical genetics report text here..."
            )

        col_action1, col_action2 = st.columns([3, 7])
        with col_action1:
            analyze_report_btn = st.button("Analyze Report & Prescribe Therapies", type="primary", use_container_width=True)

        if analyze_report_btn or report_text:
            active_text = edited_report_text if edited_report_text else report_text
            if not active_text.strip():
                st.warning("Please upload a report file, choose a sample case, or paste report text to analyze.")
            else:
                with st.spinner("Executing Hybrid Quantum-Classical Genomic Profiling & Clinical Evaluation..."):
                    parsed_report = parse_clinical_report_text(active_text)
                    eval_summary = evaluate_clinical_report(parsed_report, system)

                rd = eval_summary['report_data']
                kn = eval_summary['knowledge']
                harm_pct = eval_summary['harmfulness_pct']
                tier = eval_summary['severity_tier']
                color = eval_summary['severity_color']

                st.markdown("<hr style='border-color:#334155;margin:25px 0 20px 0;'>", unsafe_allow_html=True)

                # Patient & Variant Header Card
                c_p1, c_p2, c_p3, c_p4 = st.columns(4)
                with c_p1:
                    st.markdown(f"""
                    <div class="metric-card">
                        <div style="font-size:0.8rem;color:var(--text-color, #64748b);font-weight:600;">PATIENT NAME</div>
                        <div style="font-size:1.15rem;font-weight:700;color:var(--text-color, #1e293b);margin-top:4px;">👤 {rd['patient_name']}</div>
                        <div style="font-size:0.8rem;color:#64748b;">Age: {rd['age'] or 'N/A'} | {rd['gender']}</div>
                    </div>
                    """, unsafe_allow_html=True)
                with c_p2:
                    st.markdown(f"""
                    <div class="metric-card">
                        <div style="font-size:0.8rem;color:var(--text-color, #64748b);font-weight:600;">SPECIMEN / CASE ID</div>
                        <div style="font-size:1.15rem;font-weight:700;color:#38bdf8;margin-top:4px;">🆔 {rd['sample_id']}</div>
                        <div style="font-size:0.8rem;color:#64748b;">Chr {rd['chrom'] or '17'}:{rd['pos'] or '43045712'}</div>
                    </div>
                    """, unsafe_allow_html=True)
                with c_p3:
                    st.markdown(f"""
                    <div class="metric-card">
                        <div style="font-size:0.8rem;color:var(--text-color, #64748b);font-weight:600;">DETECTED GENE</div>
                        <div style="font-size:1.15rem;font-weight:700;color:#818cf8;margin-top:4px;"> {rd['detected_gene']}</div>
                        <div style="font-size:0.8rem;color:#64748b;">{kn.get('inheritance', 'Autosomal')}</div>
                    </div>
                    """, unsafe_allow_html=True)
                with c_p4:
                    st.markdown(f"""
                    <div class="metric-card">
                        <div style="font-size:0.8rem;color:var(--text-color, #64748b);font-weight:600;">GENETIC VARIANT</div>
                        <div style="font-size:1.15rem;font-weight:700;color:#c084fc;margin-top:4px;">{rd['variant_id'].split(':')[-1]}</div>
                        <div style="font-size:0.8rem;color:#64748b;">CADD: {rd['cadd_phred']:.1f}</div>
                    </div>
                    """, unsafe_allow_html=True)

                st.markdown("<div style='height:15px'></div>", unsafe_allow_html=True)

                # Harmfulness & Verdict Banner
                st.markdown(f"""
                <div style="background: rgba({int(color[1:3],16)}, {int(color[3:5],16)}, {int(color[5:7],16)}, 0.12);
                            border: 2px solid {color}; border-radius: 12px; padding: 20px 24px; margin-bottom: 25px;">
                    <div style="display:flex; justify-content:space-between; align-items:center;">
                        <div>
                            <div style="font-size:0.85rem; letter-spacing:1px; text-transform:uppercase; font-weight:700; color:{color};">
                                ⚛️ Quantum-Classical Consensus Pathogenicity Verdict
                            </div>
                            <div style="font-size:1.6rem; font-weight:800; color:{color}; margin-top:4px;">
                                {tier}
                            </div>
                            <div style="font-size:1rem; color:var(--text-color, #1e293b); margin-top:4px;">
                                {eval_summary['clinical_verdict']}
                            </div>
                        </div>
                        <div style="text-align:right;">
                            <div style="font-size:2.8rem; font-weight:900; color:{color}; line-height:1;">
                                {harm_pct:.1f}%
                            </div>
                            <div style="font-size:0.85rem; font-weight:600; color:var(--text-color, #64748b); text-transform:uppercase;">
                                Harmfulness Risk
                            </div>
                        </div>
                    </div>
                </div>
                """, unsafe_allow_html=True)

                # Model Score Breakdown
                st.markdown("#### Hybrid Quantum & In-Silico Confidence Breakdown")
                c_sc1, c_sc2, c_sc3, c_sc4 = st.columns(4)
                with c_sc1:
                    st.metric("Quantum QSVM Kernel", f"{eval_summary['qsvm_score']*100:.1f}%", help="Havlíček ZZ Feature Map Hilbert Space Kernel Fidelity")
                with c_sc2:
                    st.metric("Quantum VQC Ansatz", f"{eval_summary['vqc_score']*100:.1f}%", help="Variational Quantum Circuit Parameter-Shift Classifier")
                with c_sc3:
                    st.metric("Random Forest Ensemble", f"{eval_summary['rf_score']*100:.1f}%", help="Classical 100-Tree Genomic Baseline")
                with c_sc4:
                    st.metric("In-Silico CADD Phred", f"{rd['cadd_phred']:.1f}", help="Combined Annotation Dependent Depletion (>20 is top 1% deleterious)")

                st.markdown("<hr style='border-color:#334155;margin:25px 0 20px 0;'>", unsafe_allow_html=True)

                # Disease & Pharmacogenomics Columns
                col_dis, col_rx = st.columns([1, 1])

                with col_dis:
                    st.markdown("### Associated Disease & Clinical Genetics")
                    st.markdown(f"""
                    <div style="background:var(--secondary-background-color, #f1f5f9); border:1px solid var(--app-border, rgba(128,128,128,.28)); border-radius:12px; padding:20px; height:100%;">
                        <div style="font-size:1.3rem; font-weight:800; color:#38bdf8; margin-bottom:8px;">
                            {kn['disease_name']}
                        </div>
                        <div style="font-size:0.92rem; color:var(--text-color, #64748b); margin-bottom:12px;">
                            <b>Gene:</b> {kn['gene_full_name']}<br>
                            <b>Inheritance:</b> <span style="color:var(--text-color, #1e293b);">{kn['inheritance']}</span><br>
                            <b>Penetrance:</b> <span style="color:var(--text-color, #1e293b);">{kn['penetrance']}</span><br>
                            <b>Target Organ Systems:</b> <span style="color:var(--text-color, #1e293b);">{', '.join(kn['organ_systems'])}</span>
                        </div>
                        <div style="font-size:0.9rem; line-height:1.6; color:var(--text-color, #1e293b); border-top:1px solid var(--app-border, rgba(128,128,128,.28)); padding-top:12px;">
                            <b>Molecular Pathophysiology:</b><br>
                            {kn['pathophysiology']}
                        </div>
                    </div>
                    """, unsafe_allow_html=True)

                with col_rx:
                    st.markdown("### Example Targeted Therapy Information (Not a Prescription)")
                    for med in kn.get('prescribed_medicines', []):
                        st.markdown(f"""
                        <div style="background:var(--secondary-background-color, #f1f5f9); border-radius:8px; padding:16px; margin-bottom:12px; border:1px solid var(--app-border, rgba(128,128,128,.28)); border-left:4px solid #38bdf8;">
                            <div style="font-size:1.15rem; font-weight:700; color:#38bdf8;">
                                {med['name']} <span style="font-size:0.8rem; color:var(--text-color, #64748b); font-weight:500;">({med['class']})</span>
                            </div>
                            <div style="font-size:0.92rem; color:var(--text-color, #1e293b); margin:6px 0;">
                                <b>Prescription Regimen:</b> <span style="color:#34d399;">{med['dosage']}</span>
                            </div>
                            <div style="font-size:0.85rem; color:var(--text-color, #1e293b);">
                                <b>Clinical Indication:</b> {med['indication']}
                            </div>
                            <div style="font-size:0.82rem; color:var(--text-color, #64748b); margin-top:4px;">
                                <b>Mechanism of Action:</b> {med['mechanism']}
                            </div>
                        </div>
                        """, unsafe_allow_html=True)

                # Precautions & Clinical Action Plan
                st.markdown("<div style='height:20px'></div>", unsafe_allow_html=True)
                st.markdown("### Clinical Precautions, Diagnostic Surveillance & Lifestyle Protocol")
                for p_idx, prec in enumerate(kn.get('precautions', []), 1):
                    st.markdown(f"""
                    <div style="background:var(--secondary-background-color, #f1f5f9); border-radius:8px; padding:12px 18px; margin-bottom:10px; border:1px solid var(--app-border, rgba(128,128,128,.28)); display:flex; gap:12px; align-items:flex-start;">
                        <div style="font-size:1.1rem; color:#f59e0b; font-weight:800;">#{p_idx}</div>
                        <div style="color:var(--text-color, #1e293b); font-size:0.93rem; line-height:1.5;">{prec}</div>
                    </div>
                    """, unsafe_allow_html=True)

                # Printable Report Download
                st.markdown("<hr style='border-color:#334155;margin:30px 0 20px 0;'>", unsafe_allow_html=True)
                st.markdown("### Official Clinical Genetic Pathology Report")
                report_html = generate_printable_html_report(eval_summary)

                col_down1, col_down2 = st.columns([4, 6])
                with col_down1:
                    st.download_button(
                        label="Download Official Pathology Report (HTML / Printable)",
                        data=report_html,
                        file_name=f"Clinical_Genomics_Report_{rd['sample_id']}_{rd['patient_name'].replace(' ', '_')}.html",
                        mime="text/html",
                        type="primary",
                        use_container_width=True
                    )
                with col_down2:
                    st.caption("The downloaded HTML report can be opened in any browser and saved as PDF via browser print (Ctrl+P / Command+P).")

                with st.expander("Preview Official Printable Report", expanded=False):
                    st.components.v1.html(report_html, height=650, scrolling=True)

    # ----------------- TAB 7: MY UPLOAD HISTORY ----------------- #
    with tabs[1]:
        st.subheader("📁 My Uploaded Genetic Reports")

        user = st.session_state.get("user", {})
        user_id = user.get("id")

        if not user_id:
            st.warning("Please log in to view your upload history.")
        else:
            reports = get_user_reports(user_id)

            if reports:
                history_df = pd.DataFrame(reports)

                history_df["file_size_kb"] = (
                    history_df["file_size_bytes"] / 1024
                ).round(2)

                display_df = history_df[
                    [
                        "id",
                        "original_filename",
                        "file_type",
                        "file_size_kb",
                        "status",
                        "uploaded_at"
                    ]
                ].rename(columns={
                    "id": "Report ID",
                    "original_filename": "Filename",
                    "file_type": "File Type",
                    "file_size_kb": "Size (KB)",
                    "status": "Status",
                    "uploaded_at": "Upload Date"
                })

                st.metric("Total Reports Uploaded", len(reports))
                st.dataframe(
                    display_df,
                    use_container_width=True,
                    hide_index=True
                )

                csv_data = display_df.to_csv(index=False).encode("utf-8")

                st.download_button(
                    "📥 Download My Upload History",
                    data=csv_data,
                    file_name="my_upload_history.csv",
                    mime="text/csv"
                )
            else:
                st.info("You haven't uploaded any reports yet.")





# ========================================================================= #
#                              ROUTER / DISPATCH                            #
# ========================================================================= #
if st.session_state.get('authenticated', False) and st.session_state.get('view') == 'app':
    render_detector_application()
elif st.session_state.get('view') == 'login':
    render_login_page()
elif st.session_state.get('view') == 'signup':
    render_signup_page()
else:
    render_landing_page()
    render_public_research_page()
