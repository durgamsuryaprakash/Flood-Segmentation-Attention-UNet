# 🎤 Viva Questions & Answers
## Flood Segmentation Using Attention U-Net

---

## SECTION A: PROJECT FUNDAMENTALS

**Q1. What is the main objective of this project?**

> The objective is to perform **binary semantic segmentation** of satellite imagery to classify every pixel as either *flood* or *non-flood*. This helps disaster management agencies rapidly assess flood extent after events like hurricanes, enabling faster emergency response and resource allocation.

---

**Q2. What is semantic segmentation? How is it different from object detection?**

> - **Object Detection** identifies *where* objects are using bounding boxes (coarse localization)
> - **Semantic Segmentation** classifies *every pixel* in the image into a class (dense prediction)
> - **Instance Segmentation** goes further — separates individual instances of the same class
>
> For flood mapping, we need pixel-level precision to accurately measure flooded area, so segmentation is the right approach.

---

**Q3. What is the FloodNet dataset?**

> FloodNet is a high-resolution aerial imagery dataset captured by UAVs (drones) after **Hurricane Harvey (2017)** in Texas. Key properties:
> - ~3,000+ labeled image-mask pairs
> - ~4000×3000 pixel resolution
> - Annotations: 10 classes (we use binary: flood vs. non-flood)
> - Released by Stony Brook University (Rahnemoonfar et al., 2021)

---

**Q4. Why was the FloodNet dataset chosen?**

> - Specifically designed for post-flood disaster understanding
> - High-resolution UAV imagery gives pixel-level detail
> - Publicly available benchmark — results are reproducible and comparable
> - Realistic challenging conditions: shadows, cloud cover, debris

---

**Q5. What preprocessing steps are applied to the images?**

> 1. **Resize** to 512×512 (standardize input dimensions)
> 2. **Color conversion**: BGR (OpenCV) → RGB
> 3. **Mask binarization**: any non-zero pixel → flood (1), else non-flood (0)
> 4. **Data augmentation** (training only): flips, rotation, brightness/contrast, noise, elastic deformation
> 5. **Normalization**: ImageNet mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]
> 6. **Tensor conversion**: NumPy array → PyTorch tensor [C, H, W]

---

## SECTION B: ARCHITECTURE QUESTIONS

**Q6. What is U-Net? Explain its architecture.**

> U-Net (Ronneberger et al., 2015) is an encoder-decoder architecture with skip connections:
> - **Encoder**: Series of convolutional + pooling blocks that extract features while reducing spatial resolution
> - **Bottleneck**: Deepest layer with most abstract semantic features
> - **Decoder**: Upsampling + convolution blocks that reconstruct spatial resolution
> - **Skip Connections**: Feature maps from each encoder stage are concatenated with corresponding decoder stage → preserves fine spatial details
>
> The architecture looks like a "U" shape — hence the name.

---

**Q7. What is Attention U-Net and how does it differ from standard U-Net?**

> **Standard U-Net** passes all encoder features through skip connections to the decoder — including irrelevant background regions.
>
> **Attention U-Net** adds **attention gates** on each skip connection:
> - Computes a soft attention coefficient α ∈ (0,1) per spatial location
> - α is close to 1 for flood-relevant regions, close to 0 for background
> - Gates the skip connection features: `attended_features = x × α`
>
> Result: decoder receives only relevant features, reducing false positives and improving boundary delineation.

---

**Q8. Explain the Attention Gate mechanism in detail.**

> The attention gate takes two inputs:
> - **g** (gating signal): from decoder — carries semantic context ("what is flood-like?")
> - **x** (skip signal): from encoder — carries spatial details
>
> Computation:
> ```
> q_att = ReLU(Wg·g + Wx·x + b)
> α = Sigmoid(Wψ·q_att + bψ)
> output = x · α
> ```
>
> - Wg, Wx are 1×1 convolutions
> - Wψ produces a single-channel spatial attention map
> - α selectively weights each spatial position of x
> - Implemented as a soft attention (differentiable, end-to-end trainable)

---

**Q9. Why use skip connections?**

> During encoding (downsampling), fine spatial details (edges, boundaries, textures) are progressively lost while semantic information is gained. Skip connections:
> - Provide the decoder with high-resolution feature maps from the encoder
> - Allow the model to combine coarse semantic features (where is flood?) with fine spatial features (exact boundary of flood?)
> - Solve the "vanishing gradient" problem by creating shortcut paths for gradient flow

---

**Q10. What are DoubleConv blocks?**

> Each encoder and decoder stage uses two consecutive 3×3 convolutions, each followed by Batch Normalization and ReLU:
> ```
> Conv2d(3×3) → BatchNorm → ReLU → Conv2d(3×3) → BatchNorm → ReLU
> ```
> - Double convolution allows learning more complex features
> - Batch Normalization stabilizes training
> - ReLU introduces non-linearity

---

**Q11. How many parameters does the Attention U-Net have?**

> Approximately **34.9 million parameters** with the default configuration:
> - Encoder features: [64, 128, 256, 512]
> - Bottleneck: 1024
> - All parameters are trainable
>
> This is manageable on modern GPUs (4–8GB VRAM) with batch size 4.

---

**Q12. Why use transposed convolution for upsampling in the decoder?**

> **ConvTranspose2d** (learnable upsampling) is used instead of fixed bilinear upsampling because:
> - It learns optimal upsampling weights from data
> - Preserves gradient flow better during backpropagation
> - Can learn to restore spatial structure more accurately
>
> Alternative: bilinear interpolation + conv2d (less parameters, sometimes preferred)

---

## SECTION C: LOSS FUNCTIONS & METRICS

**Q13. What is Dice Loss and why is it used?**

> **Dice Loss** = 1 - Dice Coefficient
>
> Dice Coefficient = 2|P∩G| / (|P| + |G|)
>
> Used because:
> 1. **Class imbalance handling**: Flood pixels are sparse; BCE would be dominated by non-flood pixels. Dice directly optimises the overlap metric.
> 2. **Scale invariant**: Measures relative overlap, not absolute pixel counts
> 3. **Directly related to evaluation metric**: We evaluate by Dice Score, so optimising Dice Loss is natural

---

**Q14. What is the combined Dice + BCE loss? Why combine them?**

> L_combined = 0.5 × L_Dice + 0.5 × L_BCE
>
> **Dice Loss** advantages:
> - Handles class imbalance
> - Direct metric optimization
>
> **BCE Loss** advantages:
> - Per-pixel gradient — doesn't require global statistics
> - More stable training at pixel boundaries
>
> **Combined**: Gets benefits of both. BCE provides stable pixel-wise gradients during early training; Dice ensures the final segmentation maximizes overlap.

---

**Q15. Explain IoU (Intersection over Union).**

> IoU = |Predicted ∩ Ground Truth| / |Predicted ∪ Ground Truth|
>
> = TP / (TP + FP + FN)
>
> - Range: [0, 1], higher is better
> - Also called Jaccard Index
> - Standard metric for segmentation benchmarks
> - IoU of 0.82 means 82% overlap between prediction and ground truth

---

**Q16. What is Dice Score? How is it related to F1?**

> Dice Score = 2TP / (2TP + FP + FN) = 2|P∩G| / (|P| + |G|)
>
> This is **identical to the F1 Score** in binary classification:
> F1 = 2 × Precision × Recall / (Precision + Recall)
>
> - Dice is the primary metric for medical/remote sensing segmentation
> - Ranges [0, 1]; higher is better
> - Less sensitive to class imbalance than pixel accuracy

---

**Q17. Why is pixel accuracy not sufficient as the only metric?**

> In flood datasets, if 90% of pixels are non-flood (background), a model predicting "all non-flood" achieves 90% pixel accuracy — but zero flood detection!
>
> IoU and Dice capture the actual segmentation quality because they're based on TP, FP, FN — not TN. They penalize both missed floods (FN) and false alarms (FP).

---

**Q18. What does Precision tell us? When would you prioritize it?**

> Precision = TP / (TP + FP) = "Of all predicted floods, how many are really flooded?"
>
> Prioritize Precision when **false alarms are costly** — e.g., evacuating people unnecessarily would waste resources and erode public trust.

---

**Q19. What does Recall tell us? When would you prioritize it?**

> Recall = TP / (TP + FN) = "Of all real floods, how many did we detect?"
>
> Prioritize Recall in disaster scenarios — **missing a real flood** (FN) could mean leaving people trapped without rescue. A missed flood is worse than a false alarm.

---

## SECTION D: TRAINING TECHNIQUES

**Q20. What is AdamW optimizer? Why use it over Adam?**

> AdamW is Adam with **decoupled weight decay regularization**:
> - Adam: weight decay is applied to the gradient update (mixed with adaptive learning rate)
> - AdamW: weight decay is applied directly to weights, independently
>
> AdamW provides better regularization and often better generalization for transformer and CNN models.

---

**Q21. Explain CosineAnnealingLR scheduler.**

> The learning rate follows a cosine curve from `lr_max` down to `eta_min`:
>
> lr(t) = eta_min + 0.5 × (lr_max - eta_min) × (1 + cos(π × t/T_max))
>
> Benefits:
> - Starts high (fast escape from poor local minima)
> - Gradually decays (fine-grained convergence)
> - Avoids abrupt step drops (smooth optimization landscape)

---

**Q22. What is Mixed Precision Training (AMP)?**

> Uses `float16` (half precision) for forward pass and loss computation, `float32` for gradient accumulation and weight updates.
>
> Benefits:
> - **2× speedup** on modern GPUs with Tensor Cores
> - **~50% less GPU memory** → larger batch sizes possible
> - Automatic loss scaling prevents numerical underflow in float16
>
> Implemented with `torch.cuda.amp.autocast()` and `GradScaler()`

---

**Q23. What is gradient clipping and why is it needed?**

> Gradient clipping limits gradient norm to a maximum value (1.0):
> ```python
> torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
> ```
>
> Prevents **exploding gradients** — when loss landscape has sharp cliffs, gradients can become very large, causing instability. Clipping keeps the optimization stable.

---

**Q24. Explain Early Stopping.**

> Monitor validation loss after each epoch. If validation loss doesn't improve by `min_delta` for `patience` consecutive epochs → stop training.
>
> Benefits:
> - Prevents overfitting (training too long)
> - Saves computation time
> - Automatically selects the best generalization point
>
> Configuration: `patience=20` means training stops after 20 epochs without improvement.

---

**Q25. What is Batch Normalization? Why is it used in this project?**

> BatchNorm normalizes activations across the batch dimension:
> x_norm = (x - μ_batch) / (σ_batch + ε) × γ + β
>
> Where γ, β are learnable parameters.
>
> Benefits for this project:
> - Allows higher learning rates
> - Reduces internal covariate shift
> - Acts as regularization (reduces need for dropout)
> - Stabilizes training of deep U-Net architecture

---

## SECTION E: DATA AUGMENTATION

**Q26. Why is data augmentation critical for satellite image segmentation?**

> 1. **Limited labeled data**: Labeling satellite images is expensive
> 2. **Viewpoint variation**: UAV captures images from varying angles
> 3. **Weather variation**: Different illumination, shadows, clouds
> 4. **Seasonal variation**: Same area looks different across seasons
> 5. **Prevents overfitting**: Forces model to learn robust features
>
> Augmentation artificially increases dataset diversity, improving generalization.

---

**Q27. Explain Elastic Transform augmentation.**

> Elastic transform applies random displacement fields to smoothly deform images:
> - Simulates natural deformations in flood boundaries
> - Useful for training models on non-rigid structures (water bodies have irregular boundaries)
> - Albumentations implementation: `A.ElasticTransform()`

---

**Q28. What is Coarse Dropout augmentation? How does it help?**

> Randomly masks rectangular patches of the image with zeros during training. 
> - Forces model to rely on context rather than specific pixels
> - Improves robustness to occluded/corrupted image regions
> - Simulates cloud cover or sensor noise in satellite images

---

## SECTION F: IMPLEMENTATION DETAILS

**Q29. How does the inference pipeline work?**

> 1. Load trained model weights (`.pth` file)
> 2. Read input satellite image (any size)
> 3. Apply validation transforms (resize + normalize)
> 4. Forward pass through Attention U-Net → raw logits [1, 1, H, W]
> 5. Apply sigmoid → probability map [0, 1]
> 6. Apply threshold (default 0.5) → binary mask {0, 1}
> 7. Save mask + overlay visualization

---

**Q30. What is the role of Sigmoid activation in the output?**

> The model outputs raw **logits** (unbounded values). Sigmoid maps logits to probability [0, 1]:
>
> σ(x) = 1 / (1 + e^{-x})
>
> - Values > 0.5 → flood (after thresholding)
> - Values ≤ 0.5 → non-flood
>
> Note: During training, `BCEWithLogitsLoss` applies sigmoid internally (numerically stable). Explicit sigmoid is used only at inference time.

---

**Q31. What happens if GPU is not available? How does the code handle this?**

> ```python
> DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
> ```
>
> The code automatically detects GPU availability:
> - If GPU: mixed precision (AMP) enabled, faster training
> - If CPU: AMP disabled, all computations in float32
> - All tensors moved to the correct device with `.to(device)`
> - NUM_WORKERS set to 0 on Windows (multiprocessing limitation)

---

**Q32. How does checkpoint saving/resuming work?**

> **Saving:**
> ```python
> state = {
>     "epoch": epoch,
>     "model_state_dict": model.state_dict(),
>     "optimizer_state_dict": optimizer.state_dict(),
>     "scheduler_state_dict": scheduler.state_dict(),
>     "best_val_loss": best_val_loss,
> }
> torch.save(state, filepath)
> ```
>
> **Resuming:**
> ```python
> checkpoint = torch.load(filepath)
> model.load_state_dict(checkpoint["model_state_dict"])
> optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
> start_epoch = checkpoint["epoch"] + 1
> ```
>
> `python train.py --resume` automatically resumes from the last checkpoint.

---

**Q33. How does the dataset handle mismatched image/mask counts?**

> The `FloodNetDataset` class:
> 1. Collects all image files, sorts them alphabetically
> 2. Collects all mask files, sorts them alphabetically
> 3. Pairs them by sorted order (image[0] → mask[0], etc.)
> 4. Raises `RuntimeError` if counts don't match
>
> **Requirement**: Image and mask filenames must correspond 1-to-1 when sorted alphabetically.

---

## SECTION G: DEEP LEARNING CONCEPTS

**Q34. What is the vanishing gradient problem? How does U-Net address it?**

> In very deep networks, gradients become exponentially small as they propagate backward through many layers → early layers learn very slowly.
>
> U-Net addresses this with **skip connections** that create direct gradient paths from loss to encoder layers — similar to ResNet residual connections. This allows stable training of the deep architecture.

---

**Q35. Explain the role of MaxPooling in the encoder.**

> MaxPooling2D(2,2) halves the spatial dimensions while keeping the channel with maximum activation:
> - **Spatial reduction**: 512×512 → 256→128→64→32
> - **Translation invariance**: Small shifts in input produce same output
> - **Feature hierarchy**: Forces model to learn increasingly abstract features
> - **Efficiency**: Reduces computation in deeper layers

---

**Q36. What is Kaiming (He) weight initialization? Why use it?**

> Kaiming initialization sets weights from a normal distribution scaled by √(2/fan_in):
>
> W ~ N(0, √(2/n_in))
>
> Designed for **ReLU activations** — ensures variance of activations remains constant across layers, preventing vanishing/exploding activations at initialization. This leads to faster convergence.

---

**Q37. What is Transfer Learning? Why is it not used in this project?**

> Transfer learning uses weights pretrained on large datasets (e.g., ImageNet) to initialize the model instead of random initialization.
>
> In this project, we use Kaiming initialization from scratch because:
> 1. Satellite images differ significantly from natural RGB images (different textures, no clear objects)
> 2. We want to demonstrate complete architecture learning
> 3. ImageNet pretrained encoders can be integrated for production improvement

---

**Q38. What is the difference between precision and recall trade-off in flood detection?**

> - **High Precision, Low Recall**: Few false alarms, but miss many real floods → acceptable when emergency resources are extremely limited
> - **High Recall, Low Precision**: Detect all real floods but generate many false alarms → acceptable when missing a flood is catastrophic
> - **F1/Dice**: Balance between the two
>
> For humanitarian applications, **higher recall** is typically preferred (we don't want to miss any flooded region).

---

**Q39. What would you change to improve the model further?**

> 1. **Swin Transformer encoder** instead of ResNet-style encoder for better global context
> 2. **Pre-trained EfficientNet/ResNet backbone** via transfer learning
> 3. **Test-Time Augmentation (TTA)**: Average predictions over multiple augmented versions
> 4. **Deep supervision**: Add auxiliary loss at intermediate decoder stages
> 5. **Focal Loss**: Handle class imbalance more aggressively
> 6. **Multi-scale input**: Process images at multiple resolutions and fuse predictions
> 7. **Ensemble models**: Average predictions from multiple runs

---

**Q40. What are the computational requirements to run this project?**

> **Minimum (CPU training):**
> - RAM: 8 GB
> - Training time: ~2-5 hours per epoch (very slow)
>
> **Recommended (GPU training):**
> - GPU: NVIDIA with ≥4 GB VRAM (GTX 1660, RTX 2060+)
> - GPU RAM: 8 GB for batch_size=4 at 512×512
> - Training time: ~3-8 minutes per epoch
> - Total training: ~5-10 hours for 100 epochs
>
> **Production inference:**
> - Single image: ~0.1s on GPU, ~2s on CPU
> - Can be optimised with TensorRT for real-time deployment

---

## BONUS QUESTIONS

**Q41. How would you deploy this model in a real disaster management system?**

> 1. **REST API**: Wrap inference in FastAPI/Flask endpoint
> 2. **Containerization**: Docker image for reproducible deployment
> 3. **Cloud**: Deploy on AWS/GCP/Azure with autoscaling
> 4. **Optimization**: TensorRT/ONNX conversion for faster inference
> 5. **Data pipeline**: Connect to satellite image providers (Sentinel-2, Planet Labs)
> 6. **Dashboard**: Real-time flood map visualization on web dashboard

---

**Q42. How would you handle images larger than 512×512?**

> Two strategies:
> 1. **Sliding Window / Patch-based**: Divide image into 512×512 patches with overlap, predict each patch, stitch results together (with weighted blending in overlap regions)
> 2. **Multi-scale**: Resize to 512×512 for global prediction, then use high-res patches for refinement
>
> The patch approach is preferred for very high-resolution imagery (4000×3000 UAV images).

---

**Q43. What is the significance of the ImageNet normalization values?**

> `mean=[0.485, 0.456, 0.406]`, `std=[0.229, 0.224, 0.225]` are computed from the ImageNet dataset (1.2M natural images).
>
> Using these for satellite images is a common convention because:
> - Most deep learning frameworks assume ImageNet-normalized inputs
> - Pretrained weights (if used) expect these statistics
> - Works reasonably well even without pretrained weights
>
> For production, computing mean/std from the FloodNet dataset itself would be more accurate.

---

**Q44. Explain the TensorBoard integration in this project.**

> TensorBoard visualizes:
> - Training/validation loss curves per epoch
> - IoU and Dice Score evolution
> - Learning rate schedule
>
> Implementation: `SummaryWriter` logs scalars after each epoch.
>
> Launch: `tensorboard --logdir logs/tensorboard`
> Then open: `http://localhost:6006` in browser

---

*End of Viva Q&A*
*Prepared for: Flood Segmentation Using Attention U-Net — Project Demonstration*
