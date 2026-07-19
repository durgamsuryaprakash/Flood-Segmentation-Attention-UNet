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
import config
from models   import build_model
from datasets import get_val_transforms
from utils    import denormalize, overlay_mask
from metrics  import compute_all_metrics


# ─── PAGE CONFIG ────────────────────────────────────────────
st.set_page_config(
    page_title="FloodSeg | Attention U-Net",
    page_icon="🌊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─── CSS ────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600;700;800&display=swap');
html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
.stApp { background: linear-gradient(135deg,#0a0e1a 0%,#0d1b2a 50%,#0a1628 100%); color:#e8f0fe; }
section[data-testid="stSidebar"] { background: rgba(13,27,42,0.97); border-right:1px solid rgba(0,112,224,0.2); }
.hero { background: linear-gradient(135deg,#003580 0%,#0070e0 60%,#00cfff 100%);
        border-radius:16px; padding:2rem 2.5rem; margin-bottom:1.5rem;
        box-shadow:0 8px 32px rgba(0,112,224,0.35); }
.hero h1 { color:#fff; font-size:2.2rem; font-weight:800; margin:0 0 0.3rem 0; }
.hero p  { color:rgba(255,255,255,0.85); font-size:1rem; margin:0; }
.metric-card { background:rgba(255,255,255,0.04); border:1px solid rgba(0,207,255,0.15);
               border-radius:12px; padding:1rem 1.2rem; text-align:center; }
.metric-card .lbl { font-size:0.7rem; font-weight:600; color:#00cfff;
                    text-transform:uppercase; letter-spacing:.08em; margin-bottom:.3rem; }
.metric-card .val { font-size:1.55rem; font-weight:700; color:#fff; }
.sh { font-size:1rem; font-weight:700; color:#00cfff; border-left:3px solid #0070e0;
      padding-left:.7rem; margin:1.4rem 0 .8rem; text-transform:uppercase; letter-spacing:.05em; }
.info-box { background:rgba(0,112,224,0.12); border:1px solid rgba(0,112,224,0.3);
            border-radius:10px; padding:.9rem 1.2rem; color:#b3d4ff; font-size:.88rem; line-height:1.6; }
.badge { display:inline-block; background:linear-gradient(90deg,#003580,#0070e0);
         color:#fff; font-weight:700; font-size:.92rem; border-radius:20px;
         padding:.35rem 1.1rem; margin-top:.5rem; }
.stButton > button { background:linear-gradient(90deg,#0070e0,#00cfff) !important;
                     color:#fff !important; border:none !important; border-radius:8px !important;
                     font-weight:700 !important; letter-spacing:.04em !important; }
.stButton > button:hover { filter:brightness(1.15) !important;
                           box-shadow:0 4px 18px rgba(0,207,255,.4) !important; }
hr { border-color:rgba(0,112,224,0.2) !important; }
</style>
""", unsafe_allow_html=True)


# ─── MODEL LOADING (cached) ──────────────────────────────────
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


# ─── INFERENCE ───────────────────────────────────────────────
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


# ─── COMPARISON FIGURE ───────────────────────────────────────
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
    fig.suptitle("Attention U-Net — Flood Segmentation Result",
                 color="#fff", fontsize=13, fontweight="bold", y=1.02)
    fig.tight_layout()
    return fig


# ─── METRIC CARDS ────────────────────────────────────────────
def render_metric_cards(metrics):
    LABELS = {"iou":"IoU","dice":"Dice Score","precision":"Precision",
              "recall":"Recall","f1":"F1 Score","pixel_accuracy":"Pixel Accuracy"}
    cols = st.columns(len(metrics))
    for col, (k, v) in zip(cols, metrics.items()):
        with col:
            st.markdown(
                f'<div class="metric-card"><div class="lbl">{LABELS.get(k,k)}</div>'
                f'<div class="val">{v:.4f}</div></div>',
                unsafe_allow_html=True)


# ─── METRIC BAR CHART ────────────────────────────────────────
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


# ─── GROUND-TRUTH / PREDICTION VERIFICATION ─────────────────────────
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


# ─── SIDEBAR ─────────────────────────────────────────────────
def sidebar():
    st.sidebar.markdown("## ⚙️ Settings")
    opts = {}
    if os.path.exists(config.BEST_MODEL_PATH):
        opts["Best Model (weights/best_model.pth)"] = config.BEST_MODEL_PATH
    if os.path.exists(config.LAST_CHECKPOINT_PATH):
        opts["Last Checkpoint (checkpoints/last_checkpoint.pth)"] = config.LAST_CHECKPOINT_PATH
    if not opts:
        st.sidebar.error("No weights found. Run python train.py first.")
        st.stop()
    label       = st.sidebar.selectbox("Weights File", list(opts.keys()))
    weights     = opts[label]
    threshold   = st.sidebar.slider("Prediction Threshold", 0.1, 0.9,
                                     float(config.PREDICTION_THRESHOLD), 0.05)
    device_str  = "cuda" if torch.cuda.is_available() else "cpu"
    gpu_label   = "🟢 GPU (CUDA)" if device_str == "cuda" else "🟡 CPU"
    st.sidebar.markdown(f"**Device:** `{gpu_label}`")
    st.sidebar.markdown("---")
    st.sidebar.markdown(
        "**Architecture**\n- Attention U-Net\n- Encoder: [64,128,256,512]\n"
        "- Bottleneck: 1024\n- Input: 512×512 RGB\n- Output: Binary mask")
    st.sidebar.markdown("---")
    st.sidebar.caption("© 2025 Flood Segmentation · Attention U-Net")
    return weights, threshold, device_str


# ─── LOAD IMAGE BYTES ────────────────────────────────────────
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


# ─── MAIN ────────────────────────────────────────────────────
def main():
    # Hero
    st.markdown("""
    <div class="hero">
      <h1>🌊 FloodSeg — Attention U-Net</h1>
      <p>Production-ready flood segmentation in satellite imagery &nbsp;·&nbsp;
         Upload an image to detect flooded regions in real time.</p>
    </div>""", unsafe_allow_html=True)

    weights, threshold, device_str = sidebar()

    with st.spinner("⚡ Loading Attention U-Net…"):
        try:
            model, device = load_model_cached(weights, device_str)
        except Exception as e:
            st.error(f"❌ Failed to load model: {e}")
            st.stop()

    # Upload columns
    c1, c2 = st.columns(2, gap="large")
    with c1:
        st.markdown('<div class="sh">📤 Upload Satellite Image</div>', unsafe_allow_html=True)
        up_img = st.file_uploader("Satellite image", ["png","jpg","jpeg","tif","tiff"],
                                   key="img", label_visibility="collapsed")
        if up_img:
            image_rgb = decode_image(up_img)
            st.image(image_rgb, caption="Uploaded Image", use_container_width=True)

    with c2:
        st.markdown('<div class="sh">🗺️ Ground Truth Mask (Optional)</div>', unsafe_allow_html=True)
        up_gt = st.file_uploader("Ground truth mask", ["png","jpg","jpeg","tif","tiff"],
                                  key="gt", label_visibility="collapsed")
        gt_binary = None
        if up_gt:
            gt_gray   = decode_image(up_gt, grayscale=True)
            gt_binary = (gt_gray > 0).astype(np.float32)
            st.image((gt_binary * 255).astype(np.uint8), caption="Ground Truth",
                     use_container_width=True, clamp=True)
            st.markdown('<div class="info-box">✔ Ground truth loaded — metrics shown after prediction.</div>',
                        unsafe_allow_html=True)

    st.markdown("---")
    go = st.button("🚀 Run Flood Segmentation", use_container_width=True)

    if go:
        if up_img is None:
            st.warning("⚠️ Please upload a satellite image first.")
            return

        with st.spinner("🔍 Analysing image…"):
            prob_map, binary_mask, orig_disp, elapsed_ms = run_inference(
                image_rgb, model, device, threshold)

        flood_pct = (binary_mask > 0).sum() / binary_mask.size * 100
        st.markdown(
            f'<div class="badge">⚡ Inference: {elapsed_ms:.1f} ms &nbsp;|&nbsp; '
            f'Flood coverage: {flood_pct:.2f}%</div><br>',
            unsafe_allow_html=True)

        # Small prediction summary cards (visible even without GT)
        mc1, mc2, mc3 = st.columns([1,1,1])
        with mc1:
            st.markdown(f"<div class='metric-card'><div class='lbl'>Flood Coverage</div><div class='val'>{flood_pct:.2f}%</div></div>", unsafe_allow_html=True)
        with mc2:
            st.markdown(f"<div class='metric-card'><div class='lbl'>Inference Time</div><div class='val'>{elapsed_ms:.1f} ms</div></div>", unsafe_allow_html=True)
        with mc3:
            st.markdown(f"<div class='metric-card'><div class='lbl'>Model Input</div><div class='val'>{config.IMAGE_WIDTH}×{config.IMAGE_HEIGHT}</div></div>", unsafe_allow_html=True)

        # ── Results figure
        st.markdown('<div class="sh">📊 Prediction Results</div>', unsafe_allow_html=True)
        ov_img = overlay_mask(orig_disp, binary_mask, alpha=0.45, color=(0, 100, 255))
        fig    = make_figure(orig_disp, prob_map, binary_mask, ov_img)
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

        # ── 4-panel individual views
        st.markdown('<div class="sh">🖼️ Individual Views</div>', unsafe_allow_html=True)
        pc1, pc2, pc3, pc4 = st.columns(4)
        with pc1: st.image(orig_disp,   caption="Original",       use_container_width=True)
        with pc2:
            prob_u8    = (prob_map * 255).astype(np.uint8)
            prob_color = cv2.applyColorMap(prob_u8, cv2.COLORMAP_JET)
            prob_color = cv2.cvtColor(prob_color, cv2.COLOR_BGR2RGB)
            st.image(prob_color, caption="Probability Map",        use_container_width=True)
        with pc3: st.image(binary_mask, caption="Binary Mask",     use_container_width=True, clamp=True)
        with pc4: st.image(ov_img,      caption="Flood Overlay",   use_container_width=True)

        # ── Metrics (if GT provided)
        if gt_binary is not None:
            st.markdown('<div class="sh">📈 Evaluation Metrics</div>', unsafe_allow_html=True)
            ph, pw   = binary_mask.shape
            gt_r     = cv2.resize(gt_binary, (pw, ph), interpolation=cv2.INTER_NEAREST)

            # Attempt quick verification that GT belongs to the uploaded image
            verify_status, verify_details = verify_gt_match(binary_mask, gt_r)
            # If inconclusive or mismatch, show the required clear warning
            warning_text = (
                "Evaluation metrics (Dice, IoU, Precision, Recall, F1, Pixel Accuracy) "
                "are only valid when the uploaded ground truth mask belongs to the same satellite image."
            )
            if verify_status != "match":
                st.warning(warning_text)

            p_tensor = torch.from_numpy(prob_map).unsqueeze(0).unsqueeze(0)
            g_tensor = torch.from_numpy(gt_r.astype(np.float32)).unsqueeze(0).unsqueeze(0)
            metrics  = compute_all_metrics(p_tensor, g_tensor, threshold=threshold)

            # Render compact metric cards
            render_metric_cards(metrics)
            st.markdown("<br>", unsafe_allow_html=True)

            # One-line explanations for each metric
            explanations = {
                "dice": "Overlap harmonic mean — 1.0 is perfect segmentation.",
                "iou": "Intersection over Union (Jaccard) — measures set overlap.",
                "precision": "How many predicted flood pixels are correct.",
                "recall": "How many true flood pixels were recovered.",
                "f1": "Harmonic mean of Precision and Recall.",
                "pixel_accuracy": "Fraction of pixels correctly classified."
            }
            cols_ex = st.columns(len(metrics))
            for col, (k, v) in zip(cols_ex, metrics.items()):
                with col:
                    st.markdown(f"<div style='font-size:0.82rem;color:#bcdff9;margin-top:.35rem'>{explanations.get(k,'')}</div>", unsafe_allow_html=True)

            chart = render_metric_chart(metrics)
            st.pyplot(chart, use_container_width=True)
            plt.close(chart)

        # ── Download
        st.markdown('<div class="sh">💾 Download</div>', unsafe_allow_html=True)
        dc1, dc2, _ = st.columns([1, 1, 2])

        with dc1:
            buf = io.BytesIO()
            Image.fromarray(binary_mask, mode="L").save(buf, format="PNG")
            buf.seek(0)
            st.download_button("⬇️ Binary Mask", buf, "flood_mask.png", "image/png",
                               use_container_width=True)
        with dc2:
            buf2 = io.BytesIO()
            Image.fromarray(ov_img).save(buf2, format="PNG")
            buf2.seek(0)
            st.download_button("⬇️ Flood Overlay", buf2, "flood_overlay.png", "image/png",
                               use_container_width=True)
        # Probability map download
        dc3, dc4 = st.columns([1,1])
        with dc3:
            buf3 = io.BytesIO()
            # save heatmap visualization
            prob_u8 = (prob_map * 255).astype(np.uint8)
            prob_color = cv2.applyColorMap(prob_u8, cv2.COLORMAP_JET)
            prob_color = cv2.cvtColor(prob_color, cv2.COLOR_BGR2RGB)
            Image.fromarray(prob_color).save(buf3, format="PNG")
            buf3.seek(0)
            st.download_button("⬇️ Probability Map", buf3, "probability_map.png", "image/png",
                               use_container_width=True)
        with dc4:
            buf4 = io.BytesIO()
            # raw float map as npy
            np.save(buf4, prob_map)
            buf4.seek(0)
            st.download_button("⬇️ Prob Map (.npy)", buf4, "prob_map.npy", "application/octet-stream",
                               use_container_width=True)

        # ── Summary
        device_label = "GPU (CUDA)" if device_str == "cuda" else "CPU"
        st.markdown(f"""<br><div class="info-box">
            <strong>📋 Prediction Summary</strong><br>
            • Image size: {image_rgb.shape[1]}×{image_rgb.shape[0]} px
              → Model input: {config.IMAGE_WIDTH}×{config.IMAGE_HEIGHT} px<br>
            • Threshold: {threshold:.2f} &nbsp;|&nbsp; Device: {device_label}<br>
            • Flood pixels: {(binary_mask > 0).sum():,} / {binary_mask.size:,} ({flood_pct:.2f}%)<br>
            • Inference time: {elapsed_ms:.1f} ms
        </div>""", unsafe_allow_html=True)

    elif up_img is None:
        st.markdown("""
        <div class="info-box" style="text-align:center;padding:2.5rem 1rem;">
          <div style="font-size:3rem;">🛰️</div>
          <div style="font-size:1.1rem;font-weight:600;color:#00cfff;margin:.6rem 0;">
            Upload a Satellite Image to Begin
          </div>
          <div style="color:#7aa0c0;font-size:.88rem;">
            Supported: PNG, JPG, JPEG, TIF, TIFF<br>
            The model segments flooded regions and displays the probability map,
            binary mask, and overlay.<br>
            Optionally upload a ground truth mask to evaluate prediction quality.
          </div>
        </div>""", unsafe_allow_html=True)


if __name__ == "__main__":
    main()
