"""
streamlit_app.py - Production Streamlit Application
Flood Segmentation in Satellite Images Using Attention U-Net

Usage:
    streamlit run streamlit_app.py
"""

import io
import time
import sys
import os

# Ensure project root is on path
ROOT = os.path.dirname(os.path.abspath(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import numpy as np
import cv2
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
import streamlit as st

# Project modules (reuse existing implementations)
from . import config
from .models   import build_model
from .datasets import get_val_transforms
from .utils    import denormalize, overlay_mask
from .metrics  import compute_all_metrics

st.set_page_config(
    page_title="FloodSeg | Attention U-Net",
    page_icon="",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');
html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
body, .stApp { background: #07111F !important; color: #F8FAFC; }
.css-1d391kg, .css-1lcbmhc, .css-12oz5g7, .css-18e3th9 { background: transparent !important; }
.block-container { padding-top: 1.5rem; padding-left: 1.5rem; padding-right: 1.5rem; max-width: 1500px; }
.stSidebar { background: rgba(6, 21, 45, 0.95) !important; border: 1px solid rgba(255,255,255,0.08) !important; box-shadow: 0 28px 80px rgba(0,0,0,0.35) !important; }
.stSidebar .css-1d391kg { padding-top: 1rem !important; }
.stSidebar .css-1lcbmhc { padding: 0 1rem 1rem 1rem !important; }
.stSidebar > div { position: sticky; top: 1rem; }
.hero {
    border-radius: 28px;
    padding: 2.2rem 2.4rem;
    margin-bottom: 2rem;
    background: linear-gradient(135deg, rgba(59,130,246,0.15), rgba(6,182,212,0.08));
    backdrop-filter: blur(24px);
    border: 1px solid rgba(255,255,255,0.08);
    box-shadow: 0 35px 90px rgba(0,0,0,0.35);
}
.hero h1 { color: #FFFFFF; font-size: 3.1rem; font-weight: 800; margin: 0 0 0.5rem 0; letter-spacing: -0.04em; }
.hero p { color: #E2E8F0; font-size: 1.05rem; line-height: 1.85; margin: 0; max-width: 760px; }
.hero .subtitle { color: #94A3B8; margin-top: 1rem; font-size: 1rem; }
.hero .hero-badges { display: flex; flex-wrap: wrap; gap: 0.75rem; margin-top: 1.6rem; }
.hero .hero-badge { font-size: 0.92rem; font-weight: 700; color: #D7F9FF; background: rgba(59,130,246,0.16); padding: 0.7rem 1rem; border-radius: 999px; border: 1px solid rgba(59,130,246,0.18); }
.glass-card { background: rgba(17, 24, 39, 0.88); border: 1px solid rgba(255,255,255,0.08); border-radius: 26px; box-shadow: 0 28px 70px rgba(0,0,0,0.28); padding: 1.5rem; transition: transform 0.28s ease, border-color 0.28s ease; }
.glass-card:hover { transform: translateY(-3px); border-color: rgba(59,130,246,0.25); }
.glass-card h3, .glass-card .card-title { color: #FFFFFF; margin-bottom: 0.75rem; }
.glass-card p, .glass-card .card-copy, .glass-card .card-footer { color: #C3CBDD; }
.upload-card { min-height: 260px; }
.upload-card .card-title { font-size: 1.08rem; font-weight: 700; }
.upload-card .card-copy { font-size: 0.94rem; line-height: 1.75; }
.upload-card .card-hint { margin-top: 1rem; color: #94A3B8; font-size: 0.9rem; }
.sidebar-card { background: rgba(8, 16, 30, 0.94); border: 1px solid rgba(255,255,255,0.08); border-radius: 26px; padding: 1.35rem; margin-bottom: 1rem; }
.sidebar-card .badge-pill { display: inline-flex; align-items: center; justify-content: center; background: rgba(59,130,246,0.18); color: #D7F9FF; border-radius: 999px; padding: 0.55rem 0.95rem; font-size: 0.86rem; letter-spacing: 0.02em; margin-bottom: 1rem; }
.sidebar-card .sidebar-label { display: inline-block; margin-bottom: 0.75rem; color: #94A3B8; text-transform: uppercase; letter-spacing: 0.1em; font-size: 0.78rem; }
.sidebar-card .sidebar-title { color: #FFFFFF; font-size: 1.15rem; font-weight: 700; margin-bottom: 0.75rem; }
.sidebar-card .sidebar-copy { color: #C3CBDD; font-size: 0.95rem; line-height: 1.75; margin-bottom: 1.2rem; }
.sidebar-card .sidebar-note { color: #94A3B8; font-size: 0.9rem; line-height: 1.6; margin-top: 1rem; }
.sidebar-card .device-pill { display: inline-flex; align-items: center; justify-content: center; padding: 0.55rem 1rem; border-radius: 999px; background: rgba(6,182,212,0.16); color: #C7F9FF; font-weight: 700; margin-bottom: 1rem; }
.dashboard-card { padding: 1.5rem; background: rgba(17, 24, 39, 0.92); border: 1px solid rgba(255,255,255,0.08); border-radius: 24px; transition: transform 0.28s ease, box-shadow 0.28s ease, border-color 0.28s ease; animation: float 8s ease-in-out infinite alternate; }
.dashboard-card:hover { transform: translateY(-5px); border-color: rgba(59,130,246,0.22); box-shadow: 0 40px 90px rgba(0,0,0,0.35); }
.dashboard-card .label { color: #94A3B8; font-size: 0.82rem; text-transform: uppercase; letter-spacing: 0.12em; margin-bottom: 0.9rem; }
.dashboard-card .value { color: #FFFFFF; font-size: 1.7rem; font-weight: 800; }
.dashboard-card .subtext { color: #94A3B8; font-size: 0.88rem; margin-top: 0.75rem; }
@keyframes float { 0% { transform: translateY(0px); } 100% { transform: translateY(-6px); } }
.metric-bar-card { min-height: 190px; padding: 1.35rem; margin-bottom: 1rem; }
.metric-bar-card .metric-title { display: flex; align-items: center; gap: 0.7rem; color: #E2E8F0; font-weight: 700; margin-bottom: 0.75rem; }
.metric-bar-card .metric-value { color: #FFFFFF; font-size: 1.5rem; font-weight: 800; margin-bottom: 0.55rem; }
.metric-bar-card .metric-description { color: #94A3B8; font-size: 0.92rem; line-height: 1.6; }
.metric-bar-card .progress { width:100%; height:0.5rem; background: rgba(255,255,255,0.08); border-radius:999px; overflow:hidden; margin-top:1rem; }
.metric-bar-card .progress-fill { height:100%; border-radius:999px; background: linear-gradient(90deg,#3B82F6,#06B6D4); box-shadow: 0 10px 24px rgba(59,130,246,0.28); }
.card-highlight { display: inline-flex; gap: 0.55rem; align-items: center; color: #38BDF8; font-weight: 700; margin-bottom: 1rem; }
.card-highlight span { font-size: 1.25rem; }
.result-grid .stImage > div, .preview-card { background: rgba(17,24,39,0.95); border: 1px solid rgba(255,255,255,0.08); border-radius: 24px; padding: 0.8rem; box-shadow: 0 24px 60px rgba(0,0,0,0.24); transition: transform 0.28s ease, box-shadow 0.28s ease; }
.result-grid .stImage:hover > div, .preview-card:hover { transform: translateY(-3px); box-shadow: 0 32px 90px rgba(0,0,0,0.28); }
.result-grid img, .preview-card img { border-radius: 22px; transition: transform 0.35s ease, filter 0.35s ease; }
.result-grid img:hover, .preview-card img:hover { transform: scale(1.04); filter: contrast(1.03); }
.result-note { color: #94A3B8; font-size: 0.92rem; margin-top: 0.75rem; }
.download-grid .stDownloadButton>button { width: 100% !important; }
.download-card { padding: 1.25rem; display: flex; flex-direction: column; gap: 0.9rem; justify-content: space-between; }
.download-card .download-title { color: #FFFFFF; font-weight: 700; font-size: 1rem; }
.download-card .download-copy { color: #94A3B8; font-size: 0.92rem; line-height: 1.6; }
.download-card .download-meta { color: #6B7280; font-size: 0.85rem; }
.info-panel { background: rgba(6, 22, 43, 0.94); border: 1px solid rgba(3, 105, 161, 0.18); border-radius: 24px; padding: 1.25rem 1.35rem; color: #E2E8F0; }
.warning-panel { border-color: rgba(251,191,36,0.35); background: rgba(57,46,15,0.78); color: #F8E7C4; border-radius:24px; padding:1rem; margin-bottom:1.2rem; }
.stButton>button, .stDownloadButton>button { background: linear-gradient(90deg,#3B82F6,#06B6D4) !important; color:#fff !important; border:none !important; border-radius:14px !important; padding:0.9rem 1rem !important; font-size:1rem !important; font-weight:700 !important; box-shadow:0 22px 44px rgba(0,0,0,0.24) !important; }
.stButton>button:hover, .stDownloadButton>button:hover { filter:brightness(1.08) !important; }
.footer-card { text-align:center; color:#94A3B8; font-size:0.94rem; padding:1.25rem 0.8rem; margin-top:2rem; border:1px solid rgba(255,255,255,0.06); border-radius:24px; }
.section-title { color:#fff; font-size:1.12rem; font-weight:700; margin:1.8rem 0 0.85rem 0; }
@media (max-width: 900px) { .hero h1 { font-size:2.4rem; } .dashboard-card, .metric-bar-card, .glass-card, .sidebar-card { border-radius:20px; } .block-container { padding-left: 1rem; padding-right: 1rem; } }
</style>
""", unsafe_allow_html=True)

@st.cache_resource(show_spinner=False)
def load_model_cached(weights_path: str, device_str: str):
    device = torch.device(device_str)
    model  = build_model(
        in_channels  = config.IMAGE_CHANNELS,
        out_channels = config.NUM_CLASSES,
        features     = config.ENCODER_FEATURES,
        device       = device_str,
    )
    ckpt       = torch.load(weights_path, map_location=device, weights_only=False)
    state_dict = ckpt.get("model_state_dict", ckpt)
    model.load_state_dict(state_dict)
    model.eval()
    return model, device

def run_inference(image_rgb, model, device, threshold):
    transform  = get_val_transforms(config.IMAGE_HEIGHT, config.IMAGE_WIDTH)
    dummy_mask = np.zeros(image_rgb.shape[:2], dtype=np.float32)
    aug        = transform(image=image_rgb, mask=dummy_mask)
    tensor     = aug["image"].unsqueeze(0).to(device)
    t0 = time.perf_counter()
    with torch.no_grad():
        logits   = model(tensor)
        prob_map = torch.sigmoid(logits).squeeze().cpu().numpy()
    elapsed_ms  = (time.perf_counter() - t0) * 1000
    binary_mask = ((prob_map > threshold) * 255).astype(np.uint8)
    orig_disp   = denormalize(aug["image"])
    return prob_map, binary_mask, orig_disp, elapsed_ms

def make_figure(orig_disp, prob_map, binary_mask, ov_img):
    fig, axes = plt.subplots(1, 4, figsize=(18, 4.5))
    fig.patch.set_facecolor("#0d1b2a")
    titles = ["Original Image", "Probability Map", "Binary Mask", "Flood Overlay"]
    imgs   = [orig_disp, prob_map, binary_mask, ov_img]
    cmaps  = [None, "RdYlBu_r", "gray", None]
    for ax, title, img, cmap in zip(axes, titles, imgs, cmaps):
        ax.imshow(img, cmap=cmap, vmin=0, vmax=1 if cmap == "RdYlBu_r" else None)
        ax.set_title(title, color="#00cfff", fontsize=11, fontweight="bold", pad=8)
        ax.axis("off")
    sm   = plt.cm.ScalarMappable(cmap="RdYlBu_r", norm=plt.Normalize(0, 1))
    sm.set_array([])
    cbar = plt.colorbar(sm, ax=axes[1], fraction=0.046, pad=0.04)
    plt.setp(cbar.ax.yaxis.get_ticklabels(), color="white", fontsize=8)
    fig.suptitle("Attention U-Net - Flood Segmentation Result",
                 color="#fff", fontsize=13, fontweight="bold", y=1.02)
    fig.tight_layout()
    return fig

def render_metric_cards(metrics):
    LABELS = {"iou":"IoU","dice":"Dice Score","precision":"Precision",
              "recall":"Recall","f1":"F1 Score","pixel_accuracy":"Pixel Accuracy"}
    ICONS = {"iou":"","dice":"","precision":"","recall":"","f1":"","pixel_accuracy":""}
    cols = st.columns(len(metrics))
    for col, (k, v) in zip(cols, metrics.items()):
        with col:
            progress = int(v * 100)
            st.markdown(
                f'<div class="metric-bar-card">'
                f'<div class="metric-title">{ICONS.get(k, "")} {LABELS.get(k,k)}</div>'
                f'<div class="metric-value">{v:.4f}</div>'
                f'<div class="metric-description">{LABELS.get(k,k)} performance for the current prediction.</div>'
                f'<div class="progress"><div class="progress-fill" style="width:{progress}%;"></div></div>'
                f'</div>',
                unsafe_allow_html=True)

def render_metric_chart(metrics):
    names  = [k.replace("_"," ").title() for k in metrics.keys()]
    values = list(metrics.values())
    fig, ax = plt.subplots(figsize=(10, 3))
    fig.patch.set_facecolor("#0d1b2a")
    ax.set_facecolor("#0a1628")
    colors = ["#0070e0","#00cfff","#0055b3","#00a8cc","#003580","#0094b3"]
    bars   = ax.bar(names, values, color=colors[:len(names)], edgecolor="none", width=0.55)
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("Score", color="#b3d4ff", fontsize=9)
    ax.tick_params(colors="#b3d4ff", labelsize=8)
    ax.spines[["top","right","left","bottom"]].set_visible(False)
    ax.yaxis.grid(True, color="#ffffff11", linewidth=0.5)
    for bar, val in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width()/2, val + 0.015,
                f"{val:.3f}", ha="center", va="bottom",
                color="#fff", fontsize=8, fontweight="bold")
    fig.tight_layout()
    return fig

def verify_gt_match(pred_mask, gt_mask):
    """Heuristic check whether GT mask likely belongs to the input image.
    Returns: one of "match", "mismatch", "inconclusive" and a dict with details.
    This is only a heuristic - when inconclusive the UI will show a warning.
    """
    # pred_mask: uint8 or bool array (0/255 or 0/1)
    # gt_mask: float or int (0/1) array (already resized to pred shape by caller)
    try:
        p = (pred_mask > 0).astype(np.uint8)
        g = (gt_mask > 0).astype(np.uint8)
        union = ((p | g).sum())
        inter = ((p & g).sum())
        iou = (inter / union) if union > 0 else 0.0
        p_cov = p.sum() / p.size
        g_cov = g.sum() / g.size
        # correlation (fallback to 0 if constant)
        if p.std() == 0 or g.std() == 0:
            corr = 0.0
        else:
            corr = float(np.corrcoef(p.flatten(), g.flatten())[0, 1])

        details = {"iou": float(iou), "pred_coverage": float(p_cov), "gt_coverage": float(g_cov), "corr": float(corr)}

        # Heuristics
        if iou > 0.5 or corr > 0.5:
            return "match", details
        # If both have near-zero coverage and overlap is trivial -> inconclusive
        if (p_cov < 0.005 and g_cov < 0.005):
            return "inconclusive", details
        # If coverage differs hugely and overlap tiny -> likely mismatch
        if (iou < 0.01) and (abs(p_cov - g_cov) > 0.5):
            return "mismatch", details
        # Otherwise we cannot be sure
        return "inconclusive", details
    except Exception:
        return "inconclusive", {}

def sidebar():
    opts = {}
    if os.path.exists(config.BEST_MODEL_PATH):
        opts["Best Model (weights/best_model.pth)"] = config.BEST_MODEL_PATH
    if os.path.exists(config.LAST_CHECKPOINT_PATH):
        opts["Last Checkpoint (checkpoints/last_checkpoint.pth)"] = config.LAST_CHECKPOINT_PATH
    if not opts:
        st.sidebar.error("No weights found. Run python train.py first.")
        st.stop()

    keys = list(opts.keys())
    default_index = 0
    for i, k in enumerate(keys):
        if k.startswith("Best Model"):
            default_index = i
            break

    with st.sidebar:
        st.markdown('<div class="sidebar-card">', unsafe_allow_html=True)
        st.markdown('<div class="sidebar-label">Model settings</div>', unsafe_allow_html=True)
        st.markdown('<div class="sidebar-title">Premium inference control</div>', unsafe_allow_html=True)
        label = st.selectbox(
            "Model checkpoint",
            keys,
            index=default_index,
            help="Choose the model weights file used for inference.")
        weights = opts[label]

        threshold = st.slider(
            "Prediction threshold",
            0.0, 1.0, 0.38, 0.01,
            help="Probability threshold used to convert prediction probabilities into the final binary flood mask.")

        device_str = "cuda" if torch.cuda.is_available() else "cpu"
        device_label = "GPU (CUDA)" if device_str == "cuda" else "CPU"

        note_text = (
            "Best validation checkpoint. Recommended for stable inference." if label.startswith("Best Model")
            else "Last training checkpoint. Useful for resume and comparison.")

        st.markdown(f'<div class="device-pill">Device: {device_label}</div>', unsafe_allow_html=True)
        st.markdown(f'<div class="sidebar-copy">{note_text}</div>', unsafe_allow_html=True)
        st.markdown('</div>', unsafe_allow_html=True)

    st.sidebar.markdown('---')
    st.sidebar.markdown('<div class="sidebar-card"><div class="sidebar-title">Usage guide</div><div class="sidebar-copy">Upload a satellite image and optionally its ground truth mask. Run inference to see predictions, metrics, and download outputs.</div></div>', unsafe_allow_html=True)

    return weights, threshold, device_str

def decode_image(uploaded, grayscale=False):
    data = np.frombuffer(uploaded.read(), np.uint8)
    flag = cv2.IMREAD_GRAYSCALE if grayscale else cv2.IMREAD_COLOR
    img  = cv2.imdecode(data, flag)
    if img is None:
        uploaded.seek(0)
        pil = Image.open(uploaded)
        pil = pil.convert("L" if grayscale else "RGB")
        img = np.array(pil)
    elif not grayscale:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    return img

def main():
    st.markdown(
        '<div class="hero">'
        '<h1> FloodSeg AI - Premium Flood Detection</h1>'
        '<p>Enterprise-grade satellite flood segmentation with Attention U-Net. Fast, accurate, and built for modern geospatial analytics dashboards.</p>'
        '<div class="hero-badges">'
        '<span class="hero-badge">Responsive SaaS Design</span>'
        '<span class="hero-badge">Glassmorphism UI</span>'
        '<span class="hero-badge">Real-time Inference</span>'
        '<span class="hero-badge">Download-ready Outputs</span>'
        '</div>'
        '</div>', unsafe_allow_html=True)

    weights, threshold, device_str = sidebar()

    with st.spinner(" Loading Attention U-Net..."):
        try:
            model, device = load_model_cached(weights, device_str)
        except Exception as e:
            st.error(f" Failed to load model: {e}")
            st.stop()

    st.markdown('<div class="section-title">Input Uploads</div>', unsafe_allow_html=True)
    c1, c2 = st.columns(2, gap="large")

    with c1:
        st.markdown(
            '<div class="glass-card upload-card">'
            '<div class="card-title">Satellite Image</div>'
            '<div class="card-copy">Upload the satellite image for flood prediction. Maximum quality input yields clearer results.</div>'
            '<div class="card-hint">Supported formats: PNG, JPG, JPEG, TIF, TIFF.</div>'
            '</div>', unsafe_allow_html=True)
        up_img = st.file_uploader("Satellite image", ["png", "jpg", "jpeg", "tif", "tiff"],
                                   key="img", label_visibility="collapsed")
        image_rgb = None
        if up_img:
            image_rgb = decode_image(up_img)
            st.image(image_rgb, caption="Uploaded Satellite Image", use_container_width=True)

    with c2:
        st.markdown(
            '<div class="glass-card upload-card">'
            '<div class="card-title">Ground Truth Mask</div>'
            '<div class="card-copy">Optionally upload a ground truth flood mask to compute validation metrics.</div>'
            '<div class="card-hint">Only upload a matching mask for accurate evaluation.</div>'
            '</div>', unsafe_allow_html=True)
        up_gt = st.file_uploader("Ground truth mask", ["png", "jpg", "jpeg", "tif", "tiff"],
                                  key="gt", label_visibility="collapsed")
        gt_binary = None
        if up_gt:
            gt_gray = decode_image(up_gt, grayscale=True)
            gt_binary = (gt_gray > 0).astype(np.float32)
            st.image((gt_binary * 255).astype(np.uint8), caption="Uploaded Ground Truth Mask",
                     use_container_width=True, clamp=True)
            st.markdown('<div class="info-panel">OK Ground truth loaded - metrics will appear after prediction.</div>', unsafe_allow_html=True)

    st.markdown('<div style="margin:1.5rem 0;"></div>', unsafe_allow_html=True)
    go = st.button(" Run Flood Segmentation", use_container_width=True)

    if go:
        if image_rgb is None:
            st.warning(" Please upload a satellite image first.")
            return

        with st.spinner(" Running inference on the uploaded image..."):
            prob_map, binary_mask, orig_disp, elapsed_ms = run_inference(
                image_rgb, model, device, threshold)

        flood_pct = (binary_mask > 0).sum() / binary_mask.size * 100
        st.success(" Segmentation complete - scroll for results")

        dice_value = None
        metrics = None
        if gt_binary is not None:
            ph, pw = binary_mask.shape
            gt_r = cv2.resize(gt_binary, (pw, ph), interpolation=cv2.INTER_NEAREST)
            p_tensor = torch.from_numpy(prob_map).unsqueeze(0).unsqueeze(0)
            g_tensor = torch.from_numpy(gt_r.astype(np.float32)).unsqueeze(0).unsqueeze(0)
            metrics = compute_all_metrics(p_tensor, g_tensor, threshold=threshold)
            dice_value = metrics.get("dice", None)

        st.markdown('<div class="section-title">Live Metrics</div>', unsafe_allow_html=True)
        dc1, dc2, dc3, dc4 = st.columns(4, gap="large")
        with dc1:
            st.markdown(
                '<div class="dashboard-card">'
                '<div class="label">Inference Time</div>'
                f'<div class="value">{elapsed_ms:.1f} ms</div>'
                '<div class="subtext">Optimized for fast batch review.</div>'
                '</div>', unsafe_allow_html=True)
        with dc2:
            st.markdown(
                '<div class="dashboard-card">'
                '<div class="label">Flood Coverage</div>'
                f'<div class="value">{flood_pct:.2f}%</div>'
                '<div class="subtext">Area predicted as flooded.</div>'
                '</div>', unsafe_allow_html=True)
        with dc3:
            st.markdown(
                '<div class="dashboard-card">'
                '<div class="label">Dice Score</div>'
                f'<div class="value">{dice_value:.4f}</div>' if dice_value is not None else '<div class="value">N/A</div>'
                f'<div class="subtext">Ground truth required for score.</div>'
                '</div>', unsafe_allow_html=True)
        with dc4:
            st.markdown(
                '<div class="dashboard-card">'
                '<div class="label">Device</div>'
                f'<div class="value">{"GPU" if device_str == "cuda" else "CPU"}</div>'
                '<div class="subtext">Execution environment.</div>'
                '</div>', unsafe_allow_html=True)

        st.markdown('<div class="section-title">Prediction Canvas</div>', unsafe_allow_html=True)
        ov_img = overlay_mask(orig_disp, binary_mask, alpha=0.45, color=(0, 100, 255))
        fig = make_figure(orig_disp, prob_map, binary_mask, ov_img)
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

        st.markdown('<div class="section-title">Interactive Visual Outputs</div>', unsafe_allow_html=True)
        pc1, pc2 = st.columns([1.1, 1], gap="large")
        with pc1:
            st.markdown('<div class="preview-card"><div class="card-title">Original Image</div></div>', unsafe_allow_html=True)
            st.image(orig_disp, caption="Original", use_column_width=True)
            st.markdown('<div class="result-note">Hover the image to inspect sharp detail.</div>', unsafe_allow_html=True)
            st.markdown('<div class="preview-card" style="margin-top:1rem;"><div class="card-title">Flood Overlay</div></div>', unsafe_allow_html=True)
            st.image(ov_img, caption="Flood Overlay", use_column_width=True)
        with pc2:
            st.markdown('<div class="preview-card"><div class="card-title">Probability Map</div></div>', unsafe_allow_html=True)
            prob_u8 = (prob_map * 255).astype(np.uint8)
            prob_color = cv2.applyColorMap(prob_u8, cv2.COLORMAP_JET)
            prob_color = cv2.cvtColor(prob_color, cv2.COLOR_BGR2RGB)
            st.image(prob_color, caption="Probability Map", use_column_width=True)
            st.markdown('<div class="result-note">Probability intensities are shown in heatmap colors.</div>', unsafe_allow_html=True)
            st.markdown('<div class="preview-card" style="margin-top:1rem;"><div class="card-title">Binary Mask</div></div>', unsafe_allow_html=True)
            st.image(binary_mask, caption="Binary Mask", use_column_width=True, clamp=True)

        if gt_binary is not None:
            st.markdown('<div class="section-title">Evaluation Metrics</div>', unsafe_allow_html=True)
            ph, pw = binary_mask.shape
            gt_r = cv2.resize(gt_binary, (pw, ph), interpolation=cv2.INTER_NEAREST)

            verify_status, verify_details = verify_gt_match(binary_mask, gt_r)
            warning_text = (
                "Evaluation metrics are valid only when the uploaded ground truth mask matches the uploaded satellite image."
            )
            if verify_status != "match":
                st.markdown(f'<div class="warning-panel"> {warning_text}</div>', unsafe_allow_html=True)

            if metrics is not None:
                render_metric_cards(metrics)
                st.markdown("<br>", unsafe_allow_html=True)

                explanations = {
                    "dice": "Overlap harmonic mean - 1.0 is perfect segmentation.",
                    "iou": "Intersection over Union (Jaccard) - measures set overlap.",
                    "precision": "How many predicted flood pixels are correct.",
                    "recall": "How many true flood pixels were recovered.",
                    "f1": "Harmonic mean of Precision and Recall.",
                    "pixel_accuracy": "Fraction of pixels correctly classified."
                }
                cols_ex = st.columns(len(metrics), gap="large")
                for col, (k, v) in zip(cols_ex, metrics.items()):
                    with col:
                        st.markdown(f"<div style='font-size:0.88rem;color:#94A3B8;margin-top:.35rem'>{explanations.get(k,'')}</div>", unsafe_allow_html=True)

                chart = render_metric_chart(metrics)
                st.pyplot(chart, use_container_width=True)
                plt.close(chart)

        st.markdown('<div class="section-title">Download Results</div>', unsafe_allow_html=True)
        d1, d2, d3, d4 = st.columns(4, gap="large")
        with d1:
            buf = io.BytesIO()
            Image.fromarray(binary_mask, mode="L").save(buf, format="PNG")
            buf.seek(0)
            st.markdown(
                '<div class="download-card">'
                '<div class="download-title">Binary Mask</div>'
                '<div class="download-copy">High-contrast mask good for GIS overlays.</div>'
                '<div class="download-meta">PNG format</div>'
                '</div>', unsafe_allow_html=True)
            st.download_button("Binary Mask", buf, "flood_mask.png", "image/png", use_container_width=True)
        with d2:
            buf2 = io.BytesIO()
            Image.fromarray(ov_img).save(buf2, format="PNG")
            buf2.seek(0)
            st.markdown(
                '<div class="download-card">'
                '<div class="download-title">Flood Overlay</div>'
                '<div class="download-copy">Overlay with flood regions highlighted over original input.</div>'
                '<div class="download-meta">PNG format</div>'
                '</div>', unsafe_allow_html=True)
            st.download_button("Flood Overlay", buf2, "flood_overlay.png", "image/png", use_container_width=True)
        with d3:
            buf3 = io.BytesIO()
            prob_u8 = (prob_map * 255).astype(np.uint8)
            prob_color = cv2.applyColorMap(prob_u8, cv2.COLORMAP_JET)
            prob_color = cv2.cvtColor(prob_color, cv2.COLOR_BGR2RGB)
            Image.fromarray(prob_color).save(buf3, format="PNG")
            buf3.seek(0)
            st.markdown(
                '<div class="download-card">'
                '<div class="download-title">Probability Map</div>'
                '<div class="download-copy">Visualize pixel-level confidence with the heatmap output.</div>'
                '<div class="download-meta">PNG format</div>'
                '</div>', unsafe_allow_html=True)
            st.download_button("Probability Map", buf3, "probability_map.png", "image/png", use_container_width=True)
        with d4:
            buf4 = io.BytesIO()
            np.save(buf4, prob_map)
            buf4.seek(0)
            st.markdown(
                '<div class="download-card">'
                '<div class="download-title">Prob Map (.npy)</div>'
                '<div class="download-copy">Raw prediction tensor for advanced analysis.</div>'
                '<div class="download-meta">NumPy file</div>'
                '</div>', unsafe_allow_html=True)
            st.download_button("Prob Map (.npy)", buf4, "prob_map.npy", "application/octet-stream", use_container_width=True)

        device_label = "GPU (CUDA)" if device_str == "cuda" else "CPU"
        st.markdown(
            f'<div class="info-panel">'
            f'<strong> Prediction Summary</strong><br>'
            f'- Image size: {image_rgb.shape[1]}x{image_rgb.shape[0]} px -> Model input: {config.IMAGE_WIDTH}x{config.IMAGE_HEIGHT} px<br>'
            f'- Threshold: {threshold:.2f} | Device: {device_label}<br>'
            f'- Flood pixels: {(binary_mask > 0).sum():,} / {binary_mask.size:,} ({flood_pct:.2f}%)<br>'
            f'- Inference time: {elapsed_ms:.1f} ms'
            f'</div>', unsafe_allow_html=True)
    elif image_rgb is None:
        st.markdown(
            '<div class="info-panel" style="text-align:center;padding:2.5rem 1rem;">'
            '<div style="font-size:3rem;"></div>'
            '<div style="font-size:1.1rem;font-weight:600;color:#3B82F6;margin:.6rem 0;">Upload a Satellite Image to Begin</div>'
            '<div style="color:#94A3B8;font-size:0.95rem;">Supported: PNG, JPG, JPEG, TIF, TIFF<br>'
            'The model segments flooded regions and displays the probability map, binary mask, and overlay.<br>'
            'Optionally upload a ground truth mask to evaluate prediction quality.</div>'
            '</div>', unsafe_allow_html=True)

    st.markdown(
        '<div class="footer-card">PyTorch - Attention U-Net - Streamlit - FloodNet</div>',
        unsafe_allow_html=True)

if __name__ == "__main__":
    main()
