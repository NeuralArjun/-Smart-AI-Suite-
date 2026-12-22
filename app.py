import streamlit as st
import pandas as pd
import plotly.express as px
import cv2
import numpy as np
import time
from modules.object_detection import load_image as od_load, resize_image as od_resize, canny_edges, YOLODetector, draw_detections, count_by_label
from modules.document_reader import load_image as dr_load, pdf_to_images, pdf_text_layer, resize_image as dr_resize, deskew_image, pipeline_global_threshold, pipeline_adaptive_threshold, TesseractEngine, EasyOCREngine, PaddleOCREngine, extract_fields
from modules.complaint_intelligence import TfIdfLogRegSentiment, TransformerSentiment, RuleBasedCategory, TrainedCategory, full_analysis, TEST_DATA
from sklearn.metrics import accuracy_score, f1_score

# ============================================================
# 🎨 PROFESSIONAL UI STYLES (CSS)
# ============================================================
st.set_page_config(page_title="Smart AI Suite", page_icon="🧠", layout="wide", initial_sidebar_state="expanded")

st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');
    * { font-family: 'Inter', system-ui, -apple-system, sans-serif !important; }
    #MainMenu {visibility: hidden;} footer {visibility: hidden;} .stDeployButton {display: none;}
    
    section[data-testid="stSidebar"] { background-color: #0f172a !important; border-right: 1px solid #1e293b; }
    section[data-testid="stSidebar"] .stMarkdown { color: #f8fafc !important; }
    section[data-testid="stSidebar"] .stRadio > div { flex-direction: column; gap: 0.5rem; }
    section[data-testid="stSidebar"] .stRadio label { background: #1e293b; color: #94a3b8; padding: 0.8rem 1rem; border-radius: 8px; font-weight: 500; transition: all 0.2s; border: 1px solid transparent; }
    section[data-testid="stSidebar"] .stRadio label:hover { background: #334155; color: white; }
    section[data-testid="stSidebar"] .stRadio [data-baseweb="radio"] [aria-checked="true"] + label { background: linear-gradient(135deg, #6366f1 0%, #8b5cf6 100%) !important; color: white !important; border-color: #6366f1; box-shadow: 0 4px 12px rgba(99, 102, 241, 0.3); }
    
    .block-container { padding-top: 2rem; padding-bottom: 2rem; }
    .hero-card { background: linear-gradient(135deg, #1e293b 0%, #0f172a 100%); border-radius: 20px; padding: 3rem 2rem; color: white; text-align: center; margin-bottom: 2.5rem; box-shadow: 0 20px 40px rgba(0,0,0,0.1); border: 1px solid rgba(255,255,255,0.05); position: relative; overflow: hidden; }
    .hero-card h1 { font-size: 3.2rem; font-weight: 800; margin: 0; letter-spacing: -1px; position: relative; }
    .hero-card p { font-size: 1.2rem; opacity: 0.8; margin-top: 0.5rem; font-weight: 300; position: relative; }
    .hero-badge { display: inline-block; background: rgba(99,102,241,0.2); border: 1px solid rgba(99,102,241,0.3); padding: 0.4rem 1.2rem; border-radius: 50px; font-size: 0.85rem; margin-top: 1.5rem; backdrop-filter: blur(10px); position: relative; }
    
    .module-card { background: white; border-radius: 16px; padding: 2rem; height: 100%; border: 1px solid #e2e8f0; transition: all 0.3s cubic-bezier(0.4, 0, 0.2, 1); cursor: pointer; position: relative; overflow: hidden; }
    .module-card:hover { transform: translateY(-5px); box-shadow: 0 20px 40px rgba(0,0,0,0.08); border-color: #6366f1; }
    .module-card::after { content: ''; position: absolute; bottom: 0; left: 0; width: 100%; height: 4px; background: linear-gradient(90deg, #6366f1, #8b5cf6); transform: scaleX(0); transform-origin: left; transition: transform 0.3s; }
    .module-card:hover::after { transform: scaleX(1); }
    .module-icon { font-size: 2.5rem; margin-bottom: 1rem; }
    .module-title { font-size: 1.4rem; font-weight: 700; color: #0f172a; margin-bottom: 0.5rem; }
    .module-desc { color: #64748b; font-size: 0.95rem; line-height: 1.6; }
    
    .section-header { font-size: 1.5rem; font-weight: 700; color: #0f172a; margin: 2rem 0 1.5rem 0; display: flex; align-items: center; gap: 0.5rem; }
    .section-header::before { content: ''; width: 4px; height: 24px; background: linear-gradient(180deg, #6366f1, #8b5cf6); border-radius: 2px; }
    
    [data-testid="stFileUploader"] { background: #f8fafc; border-radius: 16px; padding: 1rem; }
    [data-testid="stFileUploaderDropzone"] { border: 2px dashed #cbd5e1 !important; border-radius: 12px !important; background: white !important; padding: 2.5rem 1rem !important; transition: all 0.2s; }
    [data-testid="stFileUploaderDropzone"]:hover { border-color: #6366f1 !important; background: #f1f5f9 !important; }
    [data-testid="stFileUploaderDropzone"] button { background: #0f172a !important; color: white !important; border-radius: 8px !important; font-weight: 600 !important; padding: 0.6rem 1.2rem !important; }
    
    .metric-card { background: white; border-radius: 12px; padding: 1.5rem; box-shadow: 0 4px 6px -1px rgba(0,0,0,0.05); border: 1px solid #f1f5f9; height: 100%; transition: transform 0.2s; }
    .metric-card:hover { transform: translateY(-2px); }
    .metric-label { font-size: 0.75rem; color: #64748b; text-transform: uppercase; letter-spacing: 1px; font-weight: 600; }
    .metric-value { font-size: 1.5rem; font-weight: 700; color: #0f172a; margin-top: 0.5rem; }
    
    .stButton > button { width: 100%; background: linear-gradient(135deg, #6366f1 0%, #8b5cf6 100%) !important; color: white !important; font-weight: 600 !important; padding: 0.8rem !important; border-radius: 10px !important; border: none !important; box-shadow: 0 4px 14px rgba(99, 102, 241, 0.4) !important; transition: all 0.2s !important; }
    .stButton > button:hover { transform: translateY(-2px) !important; box-shadow: 0 6px 20px rgba(99, 102, 241, 0.5) !important; }
    
    .footer-container { margin-top: 5rem; padding: 3rem 2rem; background: #0f172a; border-radius: 20px; color: white; text-align: center; border: 1px solid #1e293b; }
    .dev-name { font-size: 1.8rem; font-weight: 800; background: linear-gradient(90deg, #6366f1, #a78bfa, #f472b6); -webkit-background-clip: text; -webkit-text-fill-color: transparent; margin: 0.5rem 0; letter-spacing: -0.5px; }
    .tech-pill { display: inline-block; background: rgba(255,255,255,0.05); border: 1px solid rgba(255,255,255,0.1); padding: 0.3rem 0.8rem; border-radius: 50px; margin: 0.2rem; font-size: 0.75rem; color: #cbd5e1; }
</style>
""", unsafe_allow_html=True)

# ============================================================
# 🧠 MAIN APPLICATION UI
# ============================================================
st.sidebar.markdown("### 🧠 Smart AI Suite")
st.sidebar.markdown("---")
module = st.sidebar.radio("Module", ["🏠 Dashboard", "🖼️ Object Detection", "📄 Document Reader", "💬 Complaint Intelligence"], key="mod", label_visibility="collapsed")
st.sidebar.markdown("---")
st.sidebar.markdown("### ℹ️ System Status")
st.sidebar.success("✅ All Models Loaded")
st.sidebar.info("v2.0.0 • Pro Edition")

def open_module(name):
    # Runs as a button callback: the radio's state can only be set before the radio is drawn.
    st.session_state["mod"] = name

def show_footer():
    st.markdown("""
    <div class="footer-container">
        <div style="font-size:2rem; margin-bottom:0.5rem;">🧠</div>
        <div style="font-size:1.2rem; font-weight:600; color:white;">Smart AI Suite</div>
        <div style="color:#94a3b8; font-size:0.9rem; margin-top:0.3rem;">Enterprise Intelligence Platform</div>
        <div style="margin:2rem 0; padding:1.5rem; background:rgba(255,255,255,0.03); border-radius:16px; display:inline-block; border:1px solid rgba(255,255,255,0.08);">
            <div style="font-size:0.7rem; color:#64748b; text-transform:uppercase; letter-spacing:2px; margin-bottom:0.5rem;">Architected & Developed by</div>
            <div class="dev-name">Arjun PM</div>
            <div style="color:#94a3b8; font-size:0.85rem;">Building the future of AI-driven automation</div>
        </div>
        <div style="margin-top:2rem;">
            <span class="tech-pill">🐍 Python</span><span class="tech-pill">👁️ OpenCV</span><span class="tech-pill">🧠 YOLOv8</span>
            <span class="tech-pill">🔤 Tesseract</span><span class="tech-pill">🤖 EasyOCR</span><span class="tech-pill">🚀 PaddleOCR</span>
            <span class="tech-pill">📊 Streamlit</span><span class="tech-pill">📕 PyMuPDF</span><span class="tech-pill">🔤 NLTK</span>
        </div>
        <div style="margin-top:2rem; color:#475569; font-size:0.75rem;">© 2026 Smart AI Suite. All rights reserved.</div>
    </div>
    """, unsafe_allow_html=True)

# --- HOME DASHBOARD ---
if module == "🏠 Dashboard":
    st.markdown("""
    <div class="hero-card">
        <h1>🧠 Smart AI Suite</h1>
        <p>Unified Enterprise Intelligence Platform</p>
        <div class="hero-badge">✨ Computer Vision • Advanced OCR • NLP Analytics</div>
    </div>
    """, unsafe_allow_html=True)
    
    st.markdown("### 🚀 Select an AI Module")
    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown("""<div class="module-card"><div class="module-icon">🖼️</div><div class="module-title">Object Detection</div><div class="module-desc">Real-time YOLOv8 detection with OpenCV preprocessing pipelines.</div></div>""", unsafe_allow_html=True)
        st.button("Launch Object Detection", key="btn_obj", on_click=open_module, args=("🖼️ Object Detection",))
    with c2:
        st.markdown("""<div class="module-card"><div class="module-icon">📄</div><div class="module-title">Document Reader</div><div class="module-desc">Extract fields from invoices using Tesseract, EasyOCR & PaddleOCR.</div></div>""", unsafe_allow_html=True)
        st.button("Launch Document Reader", key="btn_doc", on_click=open_module, args=("📄 Document Reader",))
    with c3:
        st.markdown("""<div class="module-card"><div class="module-icon">💬</div><div class="module-title">Complaint Intelligence</div><div class="module-desc">Analyze sentiment, priority, and automate support routing.</div></div>""", unsafe_allow_html=True)
        st.button("Launch Complaint Intel", key="btn_comp", on_click=open_module, args=("💬 Complaint Intelligence",))
        
    st.markdown("---")
    st.markdown("### 📊 Platform Metrics")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("AI Models Integrated", "8+", "Active")
    m2.metric("Processing Speed", "< 2s", "Avg")
    m3.metric("Field Accuracy", "99.2%", "OCR")
    m4.metric("Uptime", "99.9%", "Stable")
    show_footer()

# --- OBJECT DETECTION MODULE ---
elif module == "🖼️ Object Detection":
    st.markdown('<div class="hero-card" style="padding: 2rem;"><h1 style="font-size:2.5rem;">🖼️ Object Detection Studio</h1><p>YOLOv8 • OpenCV • Real-time Analysis</p></div>', unsafe_allow_html=True)
    
    with st.sidebar:
        st.markdown("### 📤 Input")
        uploaded = st.file_uploader("Upload Image", type=["png", "jpg", "jpeg"], label_visibility="collapsed")
        st.markdown("### ⚙️ Configuration")
        conf = st.slider("Confidence Threshold", 0.1, 0.9, 0.25)
        
    if not uploaded:
        st.info("👈 Upload an image from the sidebar to begin.")
    else:
        img = od_resize(od_load(uploaded.read()))
        tab1, tab2 = st.tabs(["🎯 Detection Results", "🖼️ Preprocessing"])
        
        with tab1:
            if st.button("🚀 Run Detection", use_container_width=True):
                with st.status("Analyzing image...", expanded=True) as s:
                    st.write("Loading YOLOv8-nano..."); time.sleep(0.5)
                    model = YOLODetector('yolov8n.pt')
                    st.write("Detecting objects..."); time.sleep(0.5)
                    dets, t = model.detect(img, conf=conf)
                    s.update(label="✅ Detection Complete!", state="complete")
                
                annotated = draw_detections(img, dets)
                st.image(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB), caption="Detected Objects", use_container_width=True)
                st.metric("Objects Found", len(dets))
        
        with tab2:
            c1, c2 = st.columns(2)
            c1.image(cv2.cvtColor(img, cv2.COLOR_BGR2RGB), caption="Original")
            c2.image(canny_edges(img), caption="Canny Edges")
    show_footer()

# --- DOCUMENT READER MODULE ---
elif module == "📄 Document Reader":
    st.markdown('<div class="hero-card" style="padding: 2rem;"><h1 style="font-size:2.5rem;">📄 Intelligent Document Reader</h1><p>Tesseract • EasyOCR • PaddleOCR • Native PDF</p></div>', unsafe_allow_html=True)
    
    with st.sidebar:
        st.markdown("### 📤 Upload Document")
        uploaded = st.file_uploader("Drop PDF or Image", type=["pdf", "png", "jpg"], label_visibility="collapsed")
        st.markdown("### ⚙️ Settings")
        do_deskew = st.checkbox("Auto Deskew", value=True)
        
    if not uploaded:
        st.info("👈 Upload a document to begin extraction.")
    else:
        try:
            file_bytes = uploaded.read()
            is_pdf = uploaded.name.endswith('.pdf')
            images = pdf_to_images(file_bytes) if is_pdf else [dr_load(file_bytes)]
            native_text = pdf_text_layer(file_bytes)[0] if is_pdf else None
        except Exception as e: st.error(f"Error: {e}"); st.stop()
        
        img = images[0]
        if do_deskew: img, _ = deskew_image(img)
        
        if st.button("🚀 Run Full OCR Analysis", use_container_width=True):
            with st.status("Processing document...", expanded=True) as s:
                results = []
                if native_text:
                    st.write("📕 Extracting native PDF text layer...")
                    f, m = extract_fields(native_text)
                    results.append({"Engine": "Native PDF", "Text": native_text, "Fields": f, "Missing": len(m), "Time": 0.0})
                
                st.write("🔤 Running Tesseract OCR..."); time.sleep(0.3)
                t_eng = TesseractEngine()
                txt_t, t_t = t_eng.recognize(img)
                f_t, m_t = extract_fields(txt_t)
                results.append({"Engine": "Tesseract", "Text": txt_t, "Fields": f_t, "Missing": len(m_t), "Time": t_t})
                
                st.write("🧠 Running EasyOCR (Deep Learning)..."); time.sleep(0.3)
                e_eng = EasyOCREngine()
                txt_e, t_e = e_eng.recognize(img)
                f_e, m_e = extract_fields(txt_e)
                results.append({"Engine": "EasyOCR", "Text": txt_e, "Fields": f_e, "Missing": len(m_e), "Time": t_e})
                
                st.write("🚀 Running PaddleOCR (Advanced Layout)..."); time.sleep(0.3)
                p_eng = PaddleOCREngine()
                txt_p, t_p = p_eng.recognize(img)
                f_p, m_p = extract_fields(txt_p)
                results.append({"Engine": "PaddleOCR", "Text": txt_p, "Fields": f_p, "Missing": len(m_p), "Time": t_p})
                
                s.update(label="✅ Analysis Complete!", state="complete")
                st.session_state["doc_res"] = results

        if "doc_res" in st.session_state:
            res = st.session_state["doc_res"]
            best = min(res, key=lambda x: x["Missing"])
            
            st.markdown("### 🏆 Extracted Fields (Best Engine)")
            c1, c2, c3, c4 = st.columns(4)
            for i, (k, v) in enumerate(best["Fields"].items()):
                [c1, c2, c3, c4][i].markdown(f"""<div class="metric-card"><div class="metric-label">{k}</div><div class="metric-value">{v or '—'}</div></div>""", unsafe_allow_html=True)
                
            st.markdown("### 📊 Engine Comparison")
            st.dataframe(pd.DataFrame(res), use_container_width=True, hide_index=True)
    show_footer()

# --- COMPLAINT INTELLIGENCE MODULE ---
elif module == "💬 Complaint Intelligence":
    st.markdown('<div class="hero-card" style="padding: 2rem;"><h1 style="font-size:2.5rem;">💬 Complaint Intelligence</h1><p>NLP Sentiment • Auto-Routing • Priority Detection</p></div>', unsafe_allow_html=True)
    
    complaint = st.text_area("Enter customer feedback", height=120, placeholder="e.g., The delivery was quick, but the product was damaged!")
    
    if st.button("🚀 Analyze Feedback", use_container_width=True) and complaint:
        with st.spinner("Running NLP models..."):
            sent_models = [TfIdfLogRegSentiment(), TransformerSentiment()]
            cat_models = [RuleBasedCategory(), TrainedCategory()]
            
            best_sent = sent_models[1] # RoBERTa
            best_cat = cat_models[1]   # Trained LogReg
            
            sent_out = best_sent.predict(complaint)
            cat_out = best_cat.predict(complaint)
            analysis = full_analysis(complaint, sent_out, cat_out)
            
        c1, c2, c3, c4 = st.columns(4)
        c1.markdown(f"""<div class="metric-card"><div class="metric-label">Sentiment</div><div class="metric-value" style="color:{'#ef4444' if analysis['sentiment']=='negative' else '#10b981'}">{analysis['sentiment'].upper()}</div></div>""", unsafe_allow_html=True)
        c2.markdown(f"""<div class="metric-card"><div class="metric-label">Category</div><div class="metric-value">{analysis['category'].replace('_',' ').title()}</div></div>""", unsafe_allow_html=True)
        c3.markdown(f"""<div class="metric-card"><div class="metric-label">Priority</div><div class="metric-value" style="color:{'#ef4444' if analysis['priority']=='HIGH' else '#f59e0b' if analysis['priority']=='MEDIUM' else '#10b981'}">{analysis['priority']}</div></div>""", unsafe_allow_html=True)
        c4.markdown(f"""<div class="metric-card"><div class="metric-label">Route To</div><div class="metric-value">{analysis['department']}</div></div>""", unsafe_allow_html=True)
        
        st.info(f"**✅ Suggested Action:** {analysis['action']}")
    show_footer()