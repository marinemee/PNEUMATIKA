# Automated Pneumonia Detection and Localization in Chest X-Rays: Literature Review

## 1. Introduction to Pneumonia Detection and Localization

Pneumonia is an acute infection of the lung parenchyma whose radiographic manifestations can include focal or multifocal opacities, consolidation, air-space infiltrates, and diffuse abnormalities. Chest X-ray (CXR) is inexpensive and widely available, but interpretation is difficult: appearances overlap with COVID-19, tuberculosis, atelectasis, edema, pleural disease, devices, and normal anatomical variation. Automated analysis therefore has two related but distinct objectives. **Detection/classification** predicts whether pneumonia is present, sometimes with subtype or severity labels. **Localization** identifies the image region supporting the prediction, usually as a bounding box, segmentation, heat map, or abnormality difference map.

The reviewed literature spans supervised object detection [1], weakly supervised image classification with CAM localization [2], weakly supervised abnormal-to-normal translation [3], radiomics-guided attention [4], differentiable ROI proposal networks [5], saliency benchmarking [6], interpretable and human-in-the-loop classification [7], and uncertainty-aware semi-supervised classification [8]. Two studies are broader benchmarks rather than pneumonia-specific systems: MedSAM is a general medical-image segmentation foundation model [9], and the cross-attention model uses pneumonia localization plus report-derived attributes [10]. Results are not directly interchangeable because datasets, labels, tasks, and evaluation metrics differ substantially.

A central methodological distinction is supervision. Bounding-box-supervised detectors [1] learn explicit lesion geometry, whereas weakly supervised systems [2–5,10] train mainly from image-level labels, reports, or abnormal/normal images and use boxes only for evaluation or auxiliary comparison. Saliency benchmarking [6] shows why high classification performance does not guarantee clinically useful localization. Across the field, reported limitations include noisy labels, class imbalance, limited external validation, domain shift, coarse or non-specific explanations, and high computational cost.

## 2. Review of Existing Studies

### 2.1 Wu et al.: RSNA anchor-free pneumonia detection and localization [1]

**Study type and task.** This is a direct pneumonia study using supervised chest-X-ray object detection. The model predicts pneumonia bounding boxes without predefined anchor boxes, using centroid and scale predictions; evaluation is based on overlap with radiologist boxes, not pure image-level classification.

**Dataset, sample size and classes.** The RSNA Pneumonia Detection Challenge dataset contains three detection categories: normal lung, abnormal lung without pneumonia, and lung images with pneumonia. The paper reports 6,012 patients with at least one pneumonia condition; total image count, exact class totals, patient-level split, and train/validation/test counts are NR. Cases were collected by 18 radiologists from 16 institutions, with mean labeler experience of 10.6 years. The dataset was used for training and testing.

**Preprocessing.** The authors describe denoising/image enhancement, horizontal and vertical flips, mirroring, random luminance changes, and random cropping. The original image can be expanded fourfold by flipping and eightfold through mirroring plus horizontal/vertical flips. Exact denoising algorithm, resizing, normalization, crop dimensions, augmentation probabilities, and split protocol are NR.

**Model and training.** The detector is anchor-free with a five-layer backbone (B1–B5), a five-level feature pyramid with strides 8, 16, 32, 64, and 128, and classification/centroid and localization/scale heads. ResNet-50 is the experimental backbone. Each head uses a 3×3 convolution followed by two 1×1 convolutions. Focal loss is used for center prediction and Smooth L1 loss for scale. A selection mechanism chooses the largest-stride prediction satisfying layer-specific box-size constraints. NMS IoU is 0.5, centroid confidence threshold is 0.1, Adam starts at learning rate 0.001 and is reduced tenfold every 100 cycles, and batch size is 1. Training cycles/epochs and other hyperparameters are NR. Implementation used PyTorch/Python and one RTX 2080 Ti.

**Metrics and results.** AP uses IoU > 0.5 matching; no small objects were present, so AP_S was not used. The reported ablation sequence (Ours/Ours+DA/Ours+DA+FL) was AP 48.6/50.2/51.5, AP_M 22.4/25.4/27.6, AP_L 55.1/57.0/58.9, AR_10 96.1/96.1/96.6, AR_M 89.6/90.1/92.6, and AR_L 96.3/96.8/98.9. The best Ours+DA+FL model achieved AP 51.5, AP_M 27.6, AP_L 58.9, AR_10 96.6, AR_M 92.6, and AR_L 98.9. It outperformed the listed SSD (AP 25.2), Faster R-CNN (36.5), RetinaNet (45.8), FCOS (48.6), and NYNet (49.1) comparisons. These are detector metrics, not pneumonia sensitivity/specificity.

**Explainability and findings.** No formal explainability method or evaluation is reported (NR). Figure 4 shows predicted red and ground-truth white boxes, which is a detection visualization rather than an explanation method. Augmentation increased AP from 48.6 to 50.2, and focal loss increased it to 51.5. Qualitative examples showed good overlap in two images and poorer detection in two others, possibly due to a lighter-appearing left image.

**Limitations and future work.** The authors do not provide a separately labeled limitations section. They state that the framework needs validation on more datasets and applications and that transfer of augmentation and loss improvements to tumor, spontaneous brain-hemorrhage, and blood-vessel detection requires testing. Dataset-wide image totals, split details, and external validation are NR and remain important methodological gaps.

### 2.2 Guo et al.: weak-label multicenter pneumonia classification with CAM localization [2]

**Study type and task.** This direct pneumonia study performs weakly supervised binary pneumonia-versus-normal classification and uses CAM to localize lesions without lesion-level labels during training. Subgroup analyses cover bacterial, non-COVID viral, and COVID-19 pneumonia.

**Dataset, sample size and classes.** Cohort 1 is the Kermany chest-X-ray dataset: 5,856 JPEG images comprising 1,493 viral-pneumonia, 2,780 bacterial-pneumonia, and 1,583 normal images. The 8:1:1 split is training 4,686 (1,195 viral, 2,224 bacterial, 1,267 normal), validation 585 (149, 278, 158), and test 585 (149, 278, 158). Cohort 2 is the independent RAIG validation set with 3,900 images: 1,300 COVID-19 pneumonia, 1,300 other viral pneumonia, and 1,300 normal; it has no bacterial cases.

**Preprocessing.** Images were converted to PNG or JPEG, resized to 224×224, augmented by horizontal flip, vertical flip, and rotation, and normalized to [0,1]. Low-quality or unreadable scans were screened out. Lung segmentation, artifact removal, and other intensity processing are NR.

**Model and training.** The primary classifier is ImageNet-pretrained ResNet-34, fine-tuned with the final layer changed to two neurons. Global average pooling produces CAMs from weighted last-convolution feature maps. Training uses cross-entropy/softmax, SGD with weight decay 0.0001 and momentum 0.9, 100 epochs, batch size 128, learning rate 0.0001, and two NVIDIA TITAN XP GPUs; training took 19 hours. VGGNet, GoogLeNet, MobileNet, DenseNet, and EfficientNet were also compared, but full detailed metrics are NR.

**Metrics and results.** Cohort 1 training achieved AUC 0.9998 (95% CI 0.9997–0.9999), accuracy 99.34%, sensitivity 99.36%, and specificity 99.37%; validation AUC 0.9979 (0.9961–0.9993), accuracy 98.46%, sensitivity 98.59%, specificity 98.10%; test AUC 0.9949 (0.9910–0.9981), accuracy 98.29%, sensitivity 99.29%, and specificity 95.57%. The supported test-specificity value is 95.57%; a Discussion sentence reports 95.87%, an apparent typographical inconsistency. External RAIG performance was AUC 0.9835 (0.9806–0.9864), accuracy 94.62%, sensitivity 92.35%, and specificity 99.15%. Test accuracy was 94.63% for viral pneumonia and 98.92% for bacterial pneumonia (P=0.0095); external accuracy was 98.54% for other viral pneumonia and 83.54% for COVID-19 (P<0.0001). Mean CAM/doctor annotation IoU was 0.82. Three reproduced comparison methods achieved external accuracies of 87.82%, 82.33%, and 85.79%.

**Explainability and findings.** CAM heat maps provide weak localization. Six external-test images were shown qualitatively; 20 randomly selected images were annotated by chest-radiology experts for IoU assessment. The model focused more on lesion than normal regions, but deep learning remains otherwise a black box. The study demonstrates strong internal and external classification but a meaningful drop for COVID-19.

**Limitations and future work.** The authors identify public-only training/testing, no actual hospital-institution validation, absent bacterial cases in cohort 2, insufficient quantitative localization analysis, and a fixed CAM threshold that can deviate across images. Prospective evaluation, reader studies, demographic subgroup analysis, and deployment assessment are NR. Future work includes hospital data collection, comparison with doctor-marked regions, and learning the CAM threshold.

### 2.3 Keshavamurthy et al.: GAN-based weakly supervised localization [3]

**Study type and task.** This direct pneumonia localization study formulates the task as abnormal-to-pseudo-normal image translation. The generator creates a hypothetical normal CXR; subtracting it from the input yields a pixel-wise abnormality map. Training uses no location annotations and is evaluated against radiologist bounding-box masks.

**Dataset, sample size and classes.** The data are a subset of RSNA Pneumonia Detection Challenge/NIH ChestX-ray data: 14,184 frontal CXRs, 5,659 pneumonia-positive and 8,525 normal (the normal count is arithmetic from the reported total and positive count). Six board-certified radiologists annotated pneumonia boxes. Training is unpaired, with 65% train, 15% validation, and 20% held-out test. Finer subtypes, demographics, and external validation are NR.

**Preprocessing.** Original 1024×1024 images were resampled to 512×512. Registration variants used mutual-information affine registration to an exemplary normal image, ITK gradient descent, 200 maximum iterations, a three-level pyramid, and linear interpolation; boxes were transformed accordingly. Lung cropping, augmentation, and standardized intensity normalization are NR. Adam used learning rate 0.001, gradients accumulated over four batches of eight (effective batch size 32), and validation-based early stopping/epoch selection.

**Model and training.** A conditional Wasserstein GAN uses a fully convolutional U-Net generator with a pixel-wise difference map and an FCN critic. The generator has 3×3 convolutions, 2×2 max pooling, ReLU, filters 16–128, skip connections, and a final 1×1 layer. The critic uses 3×3 convolutions, pooling, ReLU, a 1×1 convolution, and global average pooling, with filters up to 256. Losses include Wasserstein gradient penalty, minimality L1, optional identity loss, optional affine-registration prior, and comparison-only bounding-box-mask loss. Training used a Tesla P100 and took approximately 40 hours per session.

**Metrics and results.** The best imreg+identity model achieved pixel ROC AUC 0.77, sensitivity 0.74, specificity 0.77, geometric mean 0.75, accuracy 0.76, F1 0.43, median NCC 0.35, and MI 0.09. Detection rate was 85% at maximum pixel FPR 0.25 and exceeded 80% at FPR 0.18. Abnormality-level FROC maximum TPR was 0.75 at 0.5 false-positive detections/image. Plain WGAN had sensitivity 0.66, specificity 0.75, accuracy 0.74, F1 0.36, NCC 0.26, and MI 0.05. CAM had sensitivity 0.40, specificity 0.82, accuracy 0.76, and F1 0.32. RetinaNet with box supervision performed better at lower pixel FPR, although exact headline AUC/DR values are NR.

**Explainability and findings.** The difference map is an interpretable visual abnormality signal. Qualitative examples cover focal, diffuse, mild, patchy, tilted, occluded, normal, and device cases. Maps were more complete and less hole-like than CAM, but they also responded to infusion ports, ECG leads, pacemakers, and other non-pneumonia abnormalities.

**Limitations and future work.** False positives occur near mild opacity and the diaphragm/lower lung boundary; false negatives occur in bright lungs without discernible boundaries. Bounding boxes are imperfect proxies for irregular pixel boundaries, and inter-radiologist variability affects labels. CXR interpretation also depends on clinical context unavailable to the model. F1 remains low, the approach trails box-supervised RetinaNet, and it is not pneumonia-specific. Future work includes deformable registration, organ and disease-texture priors, pixel-level ground truth, and extension to pneumothorax, emphysema, and COVID-19.

### 2.4 Han et al.: radiomics-guided global-local Transformer [4]

**Study type and task.** This is a broader weakly supervised eight-disease pathology localization/classification study that includes pneumonia. It uses whole-image labels only for training, generates attention boxes, and evaluates both localization and multilabel classification.

**Dataset, sample size and classes.** NIH ChestX-ray14 contains 112,120 CXRs from 30,805 patients with 14 report-mined disease labels. Experiments use eight diseases with radiologist boxes: atelectasis, cardiomegaly, effusion, infiltration, mass, nodule, pneumonia, and pneumothorax. The remaining six diffuse diseases are binned into No Findings. There are 880 box-annotated images for localization evaluation only. Non-box images are split patient-disjoint 70%/10%/20%; exact counts are NR.

**Preprocessing.** Training images are downscaled to 224×224, ImageNet-normalized, and randomly horizontally flipped. Evaluation resizes to 256×256 and center-crops to 224×224. Self-attention is thresholded at 0.1, followed by maximum filtering, five dilations, connected components, and disease-prior rectangular box generation. PyRadiomics 3.0.1 extracts 107 features (18 first-order, 14 shape, 73 gray-level). No spatial resampling, discretization, rescaling, normalization, wavelet, or Laplacian-of-Gaussian filter is used in PyRadiomics.

**Model and training.** RGT has a six-layer Progressive-Sampling ViT global branch and a two-layer radiomics Transformer branch. A BYOA feedback loop extracts pathology boxes from CLS self-attention, then radiomics from the original image. Cross-attention exchanges global and local information. Focal classification loss is combined with an NT-Xent-style cross-view contrastive loss. Batch size is 128, training is 50 epochs with five-epoch warm-up, cosine schedule, initial learning rate 0.004, and weight decay 0.05.

**Metrics and results.** Mean localization IoU-accuracy at thresholds 0.1–0.7 was 0.591, 0.424, 0.283, 0.173, 0.090, 0.041, and 0.015, compared with 0.569, 0.371, 0.221, 0.115, 0.061, 0.029, and 0.011 for the reference and 0.553, 0.385, 0.181, 0.056, 0.034, 0.010, and 0.001 for ViT. At IoU 0.5, pneumonia localization was 0.12 versus 0.03 for the reference. Pneumonia classification AUC was 0.79±0.01; mean AUC across eight diseases was 0.839, 0.011 above the prior 0.828. The 10-image usability study had two radiologists agree with RGT classification on all images, but no formal usability metric was reported.

**Explainability and findings.** CLS attention heatmaps and generated boxes provide spatial evidence, while radiomics supply semantically meaningful features. RGT generally had fewer extraneous pixels than ViT. Native self-attention is coarse, so the explanation is not fully fine-grained.

**Limitations and future work.** The authors identify coarse self-attention and fixed disease-specific box sizes, which make diffuse versus localized pneumonia difficult to distinguish. Multiple disease locations may also be reduced to one marked ground-truth region. Future work includes Anchors, LIME, SHAP, or deep Taylor saliency, finer diffuse/localized labels, and an unsupervised module for disease-specific box dimensions.

### 2.5 Müller et al.: differentiable ROI proposal networks [5]

**Study type and task.** This broader weakly supervised multilabel object-detection study covers eight thoracic diseases including pneumonia. Training uses image-level labels; boxes are used for validation/test evaluation.

**Dataset, sample size and classes.** ChestXray-8/CXR8 contains 108,948 images from the NIH Clinical Center, eight disease classes (atelectasis, cardiomegaly, effusion, infiltration, mass, nodule, pneumonia, pneumothorax), and No Finding. Labels were automatically mined with external F1=0.90. The localization subset has 984 boxes on 882 unique-patient images; half is validation and half held-out test. Exact split counts, frequencies, demographics, and separate training counts are NR.

**Preprocessing.** Images are resized to 224×224 and normalized using training-set mean and standard deviation. Training uses random color jitter and Gaussian blur, each with probability 0.5; validation/test have no augmentation. DenseNet121 is ImageNet-pretrained. AdamW uses learning rate 1.5×10^-4, weight decay 10^-6, gradient clipping 1.0, batch size 128, up to 50,000 iterations, patience 10,000, and validation-mAP checkpointing.

**Model and training.** WSRPN uses DenseNet121, a patch branch with 2-D cosine positional encodings and LogSumExp pooling, and an ROI branch with K=10 learned ROI tokens, cross-attention, predicted centers/sizes, differentiable Gaussian soft ROI pooling, noisy-OR aggregation, and patch–ROI consistency. Loss combines multilabel BCE, supervised contrastive loss, and KL consistency. Some attention widths and low-level hyperparameters are NR.

**Metrics and results.** Overall RoDeO was classification 31.7±2.4%, localization 44.1±1.6%, shape 29.4±1.0%, total 34.0±1.3%. AP@0.3 was 9.44±0.90%, AP@0.5 6.34±0.86%, and loc-accuracy 0.78±0.00/@0.3 and 0.77±0.00/@0.5. CheXNet baseline total RoDeO was 17.3±0.5%, AP@0.3 8.45±0.92%, AP@0.5 1.13±0.33%, and loc-accuracy 0.59/0.55. WSRPN total RoDeO for pneumonia was 0.0±0.0%, showing poor classification despite localization improvements. Performance declined for multi-box cases (RoDeO 36.4±1.6 single-box versus 23.7±1.5 multi-box). The overall improvement over baselines was significant at p<0.001.

**Explainability and findings.** Explicit ROI centers, sizes, and boxes provide spatial localization, but there is no separate clinician-rated explanation study or explanation-faithfulness metric (NR). WSRPN improved localization/shape for all diseases but was worse for pneumonia and infiltration classification. Boxes could be too large, too small, or have incorrect aspect ratios.

**Limitations and future work.** Misclassification, especially pneumonia, limits clinical use; boxes are inaccurate for small nodules and subjective disease extent. Noisy labels and correlated diseases cause confusion, and multiple boxes are difficult. Future work includes stronger classification, multimodal language integration, text-based contrastive learning, semi-supervised box use, and other weak supervision from text/anatomy.

### 2.6 Saporta et al.: saliency-method benchmark [6]

**Study type and task.** This is a benchmark/general pathology paper, not a direct pneumonia detector. It evaluates post-hoc saliency localization for multilabel CXR classification against expert pixel segmentations and human benchmarks. Pneumonia is excluded from localization because it is a clinical rather than radiological diagnosis.

**Dataset, sample size and classes.** CheXpert contains 224,316 CXRs from 65,240 patients with 14 observations. Localization uses 234 validation CXRs/200 patients and 668 holdout test CXRs/500 patients. Ten radiological findings are evaluated: airspace opacity, atelectasis, cardiomegaly, consolidation, edema, enlarged cardiomediastinum, lung lesion, pleural effusion, pneumothorax, and support devices. Fracture, pleural other, pneumonia, and No Finding are excluded from this localization analysis.

**Preprocessing and model.** Images are resized to 320×320 and normalized using CheXpert training mean/standard deviation. Saliency maps are resized, min–max normalized, Otsu-binarized, or thresholded with validation-tuned 0.2–0.8 schemes. Occlusion uses a 40-pixel window and stride. DenseNet121, ResNet152, and Inception-v4 classifiers use cross-entropy and Adam; seven methods are compared: Grad-CAM, Grad-CAM++, integrated gradients, Eigen-CAM, DeepLIFT, LRP, and occlusion. CheXpert uncertainty-label strategies include ignore, zeros, ones, and three-class.

**Metrics and results.** Primary metrics are mIoU and hit rate/pointing-game accuracy, with bootstrap 95% CIs; precision, recall, and specificity are also reported. Grad-CAM+DenseNet121 is generally strongest, but all seven methods are significantly below human localization overall. DenseNet121 Grad-CAM mIoU includes cardiomegaly 0.452, consolidation 0.408, edema 0.362, pneumothorax 0.213, and support devices 0.163. Hit rates include cardiomegaly 0.903, consolidation 0.738, edema 0.746, pneumothorax 0.392, and support devices 0.355. Mean mIoU was 24.0% worse than human benchmark and hit rate 29.4% worse. Larger lesions improve IoU, while elongation and irregular shape worsen it. High AUROC does not ensure localization: support devices had AUROC 0.969 but mIoU 0.163.

**Explainability, limitations and future work.** Saliency is the explanation method, but coarse maps often merge instances, exceed anatomy, and include non-pathological regions. The study identifies prevalence, location distribution, segmentation-versus-box evaluation, calibration, absence evidence, and model-versus-saliency attribution as limitations. Future work includes segmentation-supervised models using CheXlocalize, counterfactual explanations, calibration studies, better attribution of failures, and clinical user-trust research. Its relevance to pneumonia is methodological: it warns against equating classification with localization.

### 2.7 Sheu et al.: XAI-ICP interpretable pneumonia classification [7]

**Study type and task.** This direct pneumonia study presents an interpretable, human-in-the-loop system for binary normal/infected and four-class severity classification, plus quadrant-level infiltrate, cardiomegaly, and effusion outputs.

**Dataset, sample size and classes.** NIH Open CXR (112,120 images) is used for pretraining, VinDr Open (18,000 images) for transfer learning, and private TCVGH data (2,301 images) for evaluation/training. The experiment reviews 2,031 VinDr images; 331 corrupted images are discarded, leaving 1,700 high-quality VinDr plus 601 TCVGH images. Four severity classes are normal, slight, moderate, severe; binary class 1 combines the infected severity levels. Outputs include four infiltrate quadrants, cardiomegaly, and left/right or combined effusion. Domain details beyond those reported are NR.

**Preprocessing and model.** The pipeline applies quality filtering, grayscale conversion, resizing, thoracic/rib-cage segmentation, Z-score normalization, augmentation, quadrant division, and human feedback. Augmentation includes rotation 30°, width/height shifts 0.30, zoom 0.30, random cropping, color-space augmentation, and horizontal flipping. The model is an NIH-pretrained DenseNet121 with global average pooling and dense softmax output; ResNet152 v2 is also compared. Adam starts at 10^-5, with validation-loss reduction and early stopping.

**Metrics and results.** Metrics include precision, recall, F1, accuracy, AUC/ROC, confusion matrices, and XAI score. Headline TCVGH accuracy is 92.14%; transfer learning reaches 93.29% and AUC 95.43% (without transfer AUC 93.57%). Transfer-learning section AUC ranges from 0.89 to 0.98; binary infiltrate-bottom-left accuracy is 0.94/AUC 0.98, cardiomegaly 0.93/AUC 0.96, and combined effusion 0.92/AUC 0.93. The XAI score is described as at least 90%. Precision, recall, and F1 lag despite high accuracy because symptomatic and category-positive cases are sparse.

**Explainability and findings.** SHAP highlights features and localizes infection; the system exposes section severity, category scores, confidence differences, quality validity, thresholds, and feedback. Grad-CAM is a comparison. The authors describe SHAP as more precise after preprocessing and present a human-in-the-loop open-box design.

**Limitations and future work.** There is no separately titled limitations section. Explicit constraints include class imbalance, few effusion/cardiomegaly positives, discarded corrupted images, exclusion of ICU/extreme cases, examiner training needs, and lagging precision/recall/F1. The conclusion’s suitability for ICU patients conflicts with the methodology’s ICU exclusion. Future work emphasizes responsible AI, privacy by design, resistance to perturbation/fake data, feedback-driven updating, sparse-category handling, and international adaptation.

### 2.8 Mahin et al.: interpretable uncertainty-aware semi-supervised learning [8]

**Study type and task.** This direct pneumonia study compares supervised MobileNet variants with FixMatch, FlexMatch, and FreeMatch for binary normal/pneumonia and four-class COVID-19/normal/pneumonia/tuberculosis classification. It adds Grad-CAM, Monte Carlo dropout, test-time augmentation, and calibration.

**Dataset, sample size and classes.** Binary experiments use a pediatric Mendeley dataset with 5,863 images; experimental sampling retains 1,300 normal and 1,300 pneumonia images, split 2,080/260/260. Original counts are normal 1,341 and pneumonia 3,875. Multiclass experiments merge public datasets into 7,135 images with COVID-19, normal, pneumonia, and tuberculosis; controlled sampling retains 460 COVID-19, 1,300 normal, 1,300 pneumonia, and 650 tuberculosis (3,710), with training oversampled to 1,140 per class. Final split is 3,070/320/320. The 10%, 20%, and 30% label partitions are explicitly reported; all remaining counts are NR.

**Preprocessing and model.** Images are resized to 224×224, grayscale is converted to three-channel RGB, and MobileNet preprocessing is applied. Supervised augmentation uses ±15° rotation, 0.05 shifts, zoom 0.10, shear 0.05, and no flips. SSL weak/strong transformations include smaller rotations, ShiftScaleRotate, brightness/contrast, CLAHE, blur, and random resized crop. MobileNet, MobileNetV2, MobileNetV3Small, and MobileNetV3Large replace the ImageNet head with pooling, 512/256 dense layers, batch normalization, dropout, and sigmoid/softmax outputs. MobileNetV3Small uses 116.9M FLOPs, 1,575 MB memory, and 0.11 seconds inference versus MobileNet’s 1,147M FLOPs, 2,048 MB, and 0.23 seconds.

**Metrics and results.** Supervised binary accuracy/precision/recall/F1 were MobileNet 0.98/0.99/0.98/0.98, MobileNetV2 0.97/0.97/0.97/0.97, MobileNetV3Small 0.97 throughout, and MobileNetV3Large 0.95 throughout. Supervised multiclass MobileNet reached 0.97 throughout; MobileNetV3Small 0.95; V3Large 0.90/0.93/0.90/0.90; V2 0.79/0.85/0.79/0.78. FreeMatch binary at 10/20/30% labels achieved 0.95/0.95/0.95/0.95, 0.97 throughout, and 0.95 throughout; multiclass achieved 0.88/0.89/0.88/0.88, 0.93/0.93/0.93/0.92, and 0.97 throughout. FreeMatch reports AUC 1.00 for both tasks. Binary ECE is 0.0163 and multiclass ECE 0.0187. At entropy threshold 0.30, binary certain/uncertain accuracy is 98.48%/82.14% and multiclass 99.3%/85.7%.

**Explainability and findings.** Grad-CAM heatmaps focus on lung regions in positive cases and minimally activate normal cases. MC Dropout uncertainty, entropy referral, TTA, and ECE provide reliability assessment. The paper’s strongest finding is that FreeMatch can maintain high performance with limited labels, although the multiclass benefit of adding COVID-19/TB is not causally isolated.

**Limitations and future work.** All experiments use public benchmarks without external multicenter validation. COVID-19/TB contributions are not isolated, the multiclass validation set has only 80 images per class, and visual similarity creates pseudo-label uncertainty. Future work includes controlled ablation, external/multicenter testing, multimodal clinical data, and more advanced self-supervised or Transformer architectures.

### 2.9 Ma et al.: MedSAM general medical-image segmentation benchmark [9]

**Study type and task.** This is a benchmark/foundation-model paper rather than a pneumonia-specific detector. It evaluates promptable segmentation across modalities, including chest X-ray, using bounding-box prompts; it is relevant to future pneumonia lesion segmentation and localization.

**Dataset, sample size and classes.** The curated public dataset contains 1,570,263 image-mask pairs across 10 modalities, more than 30 cancer types, diverse anatomy, pathology, and protocols. Modalities include CT, MR, CXR, dermoscopy, endoscopy, ultrasound, mammography, OCT, fundus, and pathology. Internal split is 80/10/10; 86 internal and 60 external tasks are evaluated. A human annotation study uses 733 tumor slices from 10 CT cases. Exact CXR subset size and pneumonia class count are NR.

**Preprocessing and model.** Inputs are converted to PNG/NIfTI as appropriate, CT windows are applied, other modalities are clipped to 0.5th–99.5th percentiles, and inputs are resized to 1024×1024×3. CT/MR slices repeat channels; masks use nearest-neighbor interpolation. No augmentation is used. MedSAM uses a ViT-Base image encoder, prompt encoder, and lightweight mask decoder; the prompt encoder is frozen. It has 89,670,912 trainable image-encoder parameters and 4,058,340 decoder parameters. Training uses Dice plus BCE, AdamW, batch size 160, 20 A100 GPUs, and 150 epochs.

**Metrics and results.** Primary metrics are Dice and normalized surface distance at tolerance 2. Across 86 internal and 60 external tasks, MedSAM generally ranks first and generalizes better than SAM and specialist U-Net/DeepLabV3+. For nasopharynx cancer, median DSC is 87.8% (IQR 85.0–91.4%), improving on SAM by 52.3 points. A right-kidney MR example reports SAM 90.1%, U-Net 85.3%, DeepLabV3+ 86.4%; MedSAM’s value is NR for that example. Annotation time fell by 82.37% and 82.95% for two radiologists.

**Explainability, limitations and future work.** Formal explainability is NR; overlays and decoder confidence are not validated explanations. Author-stated limitations are modality imbalance, dominated by CT/MRI/endoscopy, and difficulty with branching vessel-like structures and ambiguous boxes. Future work includes under-represented modalities, intricate structures, and biological-image segmentation. Pneumonia-specific performance is NR, so the paper should not be treated as evidence that MedSAM is a best-performing pneumonia model.

### 2.10 Bhalodia et al.: cross-attention between CXR and reports [10]

**Study type and task.** This weakly supervised direct pneumonia localization study uses medical-report attributes during training, then performs image-only inference. It jointly localizes pneumonia, classifies report-derived attributes, and estimates qualitative COVID-19 severity.

**Dataset, sample size and classes.** MIMIC-CXR is reported as 473,064 CXRs, 206,754 reports, and 63,478 patients. Pneumonia cases with at least one extracted attribute yield 11,308 samples split 90/5/5. A radiologist annotates 169 held-out MIMIC images. RetinaNet training uses RSNA data with 2,560 pneumonia boxes; external ChestX-ray-8 evaluation uses 120 pneumonia boxes. A COVID-19 dataset contains 951 images, with a 94-image severity subset rated 0–8 by three experts. The fixed attribute vocabulary is reported as 22 keywords in the main paper but 21 in the supplement; both statements are retained.

**Preprocessing and model.** Reports are processed by a modified disease-label extractor; Word2Vec is trained on the report corpus. Image resizing, normalization, and augmentation are NR. A frozen ResNet-50 RetinaNet supplies ROI scores, features, and geometry. Learned ROI weighting, a multilabel attribute classifier, bidirectional cross-attention, BCE, and triplet loss combine text and image information. Supplementary settings include Adam, learning rate 0.0001, weight decay 0.0005, batch size 10, 185 epochs/early stopping, margin 0.8, and equal BCE/triplet scaling.

**Metrics and results.** MIMIC IoU@0.25/0.50/0.75 is 0.529/0.428/0.123 for the full model, compared with RetinaNet 0.493/0.369/0.071, CAM 0.521/0.212/0.015, and Grad-CAM 0.545/0.178/0.029. On ChestX-ray-8, the full model is 0.507/0.439/0.114 versus RetinaNet 0.492/0.430/0.115. Attribute accuracy is 95.6% and AUC 0.84. COVID severity correlations are severe Pearson 0.82±0.001, Spearman 0.84±0.005, R² 0.59±0.09, MAE 0.14±0.02, MSE 0.032±0.008; mild Pearson −0.75±0.003, Spearman −0.84±0.02, R² 0.56±0.04, MAE 0.15±0.01, MSE 0.035±0.005.

**Explainability and findings.** ROI attention and report-attribute cross-attention provide grounded localization and qualitative image/report explanations. CAM and Grad-CAM are comparisons. No formal human interpretability study or dedicated explainability metric is reported (NR). Text improves localization over the fixed detector baseline at moderate/high IoU on MIMIC.

**Limitations and future work.** No author-stated limitations or future-work program is provided (NR). The study reports cross-center/scanner variation and restricted vocabulary, but does not label them as limitations. Reviewer criticisms are not treated as author claims.

## 3. Comparative Analysis

### 3.1 Datasets and supervision

The most recurrent dataset family is NIH-derived data: NIH ChestX-ray14/CXR8 is used by RGT [4], WSRPN [5], XAI-ICP pretraining [7], and GAN work through the RSNA/NIH relationship [3]. RSNA is central to supervised detection [1], GAN localization [3], and the fixed RetinaNet component in [10]. Kermany pediatric data support [2] and [8]. CheXpert is used in [6], and MIMIC-CXR in [10]. Dataset frequency should not be confused with comparability: labels range from report-mined image-level observations to expert pneumonia boxes, segmentation masks, and report-derived attributes.

Supervision increases from image-level labels [2,4–8] and report-derived weak labels [10], to box-supervised detection [1], while [3] uses unpaired abnormal/normal images. The strongest localization claims must therefore be qualified by supervision level.

### 3.2 Preprocessing

Most classifiers resize to 224×224 and use ImageNet or [0,1] normalization [2,4,5,8]. Augmentation includes flips, rotation, crop, luminance, color jitter, blur, and contrast changes. Detection [1] emphasizes augmentation and enhancement but leaves several details NR. GAN [3] uses 512×512 resampling and optional registration. RGT [4] adds attention-to-box processing and 107 radiomics features. XAI-ICP [7] adds quality filtering, thoracic segmentation, quadrant decomposition, and human feedback. MedSAM [9] uses modality-aware windowing/intensity scaling and 1024×1024 prompts. Report-grounded [10] has detailed text preprocessing but image preprocessing is NR.

### 3.3 Architectures and performance

Architecture selection follows task. The anchor-free ResNet-50 detector [1] reports AP 51.5 and AR_L 98.9, the strongest directly comparable detection result within its RSNA experiment. The ResNet-34 CAM classifier [2] reports test AUC 0.9949 and external AUC 0.9835, but classification AUC cannot be compared directly with detector AP. GAN localization [3] is weaker in headline discrimination (AUC 0.77, F1 0.43) but requires no lesion labels and produces interpretable difference maps. RGT [4] yields pneumonia AUC 0.79 and IoU-0.5 localization accuracy 0.12 in a broad eight-disease setting. WSRPN [5] improves overall weakly supervised localization but has pneumonia RoDeO total 0.0%, emphasizing the difficulty of pneumonia classification under noisy multilabel supervision. XAI-ICP [7] reports transfer-learning AUC up to 0.98 by category, while FreeMatch [8] reaches 97% binary and multiclass accuracy under selected low-label settings. The report-grounded model [10] reaches MIMIC IoU@0.5 0.428 and attribute AUC 0.84.

### 3.4 Computational complexity

Only [8] reports direct deployment cost: MobileNetV3Small uses 116.9M FLOPs, 1,575 MB memory, and 0.11 seconds inference; MobileNet uses 1,147M FLOPs, 2,048 MB, and 0.23 seconds. [1] uses one RTX 2080 Ti with batch size 1; [2] uses two TITAN XP GPUs and 19 hours; [3] uses a Tesla P100 and approximately 40 hours per session; [9] trains on 20 A100 GPUs with batch size 160. Hardware/training cost for [4–7,10] is NR or incompletely reported. Thus, performance comparisons should include hardware and latency, not only accuracy.

### 3.5 Explainability and limitations

CAM/Grad-CAM [2,6–8] are easy to deploy but can be coarse, non-specific, and disconnected from true lesion boundaries. Difference maps [3] are visually intuitive but respond to devices and anatomy. RGT [4] uses radiomics to make attention semantically richer, WSRPN [5] predicts explicit ROIs, and [10] grounds attention in report attributes. Nevertheless, only [2] reports a mean CAM/doctor IoU of 0.82, and [6] demonstrates that saliency remains substantially below human segmentation. Across studies, external validation, label quality, clinical subgroups, calibration, and prospective reader impact remain insufficient.

### 3.6 Concise comparison table

| Study | Dataset / supervision | Architecture and task | Key performance | Explainability/localization | Main limitation |
|---|---|---|---|---|---|
| Wu et al. [1] | RSNA; pneumonia boxes, supervised | Anchor-free ResNet-50 detector | AP 51.5; AR_L 98.9 | Predicted boxes; formal XAI NR | Dataset totals/splits and external validation NR |
| Guo et al. [2] | Kermany + RAIG; image labels, CAM post hoc | ResNet-34 binary classifier | Test AUC 0.9949; external AUC 0.9835; IoU 0.82 | CAM with expert IoU | Public-only data; fixed threshold; limited localization sample |
| Keshavamurthy et al. [3] | RSNA/NIH; unpaired abnormal/normal | Conditional WGAN localization | AUC 0.77; F1 0.43; DR 85% | Difference/abnormality map | Non-pneumonia device responses; trails box supervision |
| Han et al. [4] | NIH ChestX-ray14; image labels | Radiomics-guided Transformer | Pneumonia AUC 0.79; IoU@0.5 0.12 | Attention boxes + radiomics | Coarse attention; fixed box sizes |
| Müller et al. [5] | CXR8; image labels | DenseNet121 WSRPN | Overall RoDeO 34.0%; AP@0.5 6.34%; pneumonia RoDeO 0.0% | Differentiable ROIs | Noisy labels; poor pneumonia classification; multi-box failures |
| Saporta et al. [6] | CheXpert; saliency benchmark | CNNs + seven saliency methods | Human benchmark exceeds saliency; support-device mIoU 0.163 | Saliency maps | Pneumonia excluded; model/saliency failure confounded |
| Sheu et al. [7] | NIH/VinDr/TCVGH; transfer learning | DenseNet121 + SHAP | Transfer accuracy 93.29%; AUC 95.43% | SHAP, feedback, section outputs | Imbalance; ICU exclusion inconsistency; precision/recall lag |
| Mahin et al. [8] | Pediatric pneumonia + 4-class merged data | MobileNet + SSL | FreeMatch up to 97%; 116.9M FLOPs | Grad-CAM, MC dropout, ECE | Public benchmarks; no external multicenter validation |
| Ma et al. [9] | 1.57M heterogeneous masks; prompts | MedSAM segmentation foundation model | External nasopharynx DSC 87.8%; CXR pneumonia NR | Prompted masks/confidence; formal XAI NR | Modality imbalance; branching structures |
| Bhalodia et al. [10] | MIMIC/RSNA/CXR8 + reports | RetinaNet + report cross-attention | MIMIC IoU@0.5 0.428; attribute AUC 0.84 | Report-grounded ROI attention | Author-stated limitations/future work NR |

## 4. Identification of Future Work Direction

### 4.1 Dataset quality, label noise, and representative sampling

Future studies should build patient-level, multicenter, geographically diverse cohorts with explicit acquisition metadata, consistent pneumonia definitions, and independent expert adjudication. Report-mined labels in NIH/CXR8 and weak labels in [5] have substantial noise; public pediatric and COVID/TB datasets may overrepresent particular ages, scanners, or disease eras. Dataset cards should report patient counts, image counts, class frequencies, view position, hospital/site, demographic groups, and exact split rules. No patient should cross train/test partitions. Prospective and external evaluation should be mandatory rather than optional.

### 4.2 Imbalance and rare subtypes

Pneumonia, bacterial/viral subtypes, COVID-19, and localized findings are unevenly represented. Class-weighted focal losses [1], balanced sampling, calibrated thresholds, hard-negative mining, and uncertainty-aware abstention [8] are promising, but must be evaluated with sensitivity, specificity, macro-F1, PR-AUC, calibration, and subgroup confidence intervals. Oversampling must occur after patient-level splitting. Rare categories such as effusion and cardiomegaly in [7] and pneumonia/infiltration in [5] require targeted data collection, not only synthetic duplication.

### 4.3 Generalization and clinical utility

High internal AUCs [2,7] and accuracy [8] may reflect dataset shortcuts. External multicenter validation should test hospital, scanner, view, age, sex, race/ethnicity, disease severity, device presence, and prevalence shift. Evaluation should include reader studies, time-to-decision, sensitivity at clinically relevant false-positive rates, calibration, referral/abstention utility, and prospective workflow impact. Models should be tested on clinically difficult mimics and serial images, because radiologists use symptoms, history, laboratory data, and prior studies.

### 4.4 Computational efficiency and deployment

The field should report parameter count, FLOPs, memory, latency, energy, training hardware, batch size, and throughput using standardized hardware. Lightweight architectures such as MobileNetV3Small [8] are attractive for edge or low-resource deployment, but pruning, quantization, knowledge distillation, and efficient attention should be assessed without sacrificing localization or calibration. Large foundation models [9] may be useful as frozen encoders or teacher models, while compact student models can support real-time triage.

### 4.5 Explainability and faithful localization

Future explanations should be evaluated against pixel masks, boxes, radiologist points, and counterfactual tests rather than shown only qualitatively. The saliency benchmark [6] demonstrates that a plausible heat map can still be inaccurate. Recommended studies should compare CAM, attention, difference maps, radiomics, report grounding, and segmentation heads on the same patient-disjoint test set, with mIoU/Dice, hit rate, boundary metrics, deletion/insertion faithfulness, calibration, and clinician usefulness. Explanations should distinguish pneumonia from devices, ribs, diaphragm, and other abnormalities.

### 4.6 Localization and multiclass challenges

Pneumonia can be diffuse, multifocal, subtle, or co-occurring with other disease. Fixed-size boxes [4] and single-ROI assumptions [5] are inadequate. Future models should support multiple lesions, variable-size boxes, pixel segmentation, uncertainty on boundaries, and explicit “not pneumonia” alternatives. Report and anatomy supervision [10] can improve grounding, while semi-supervised segmentation can exploit sparse masks. Label ontologies should distinguish clinical pneumonia from radiological patterns such as airspace opacity or consolidation, and should permit multiple simultaneous diagnoses.

### 4.7 Recommended integrated direction

The strongest future direction is a patient-disjoint, multicenter, multimodal system that combines a computationally efficient image encoder with a segmentation/localization head, report or clinical-context supervision, uncertainty-aware calibration, and external validation. Training can use abundant image/report labels, a smaller high-quality box/mask subset, and semi-supervised consistency. A foundation encoder such as MedSAM [9] may initialize localization, while compact distillation can make deployment practical. This direction is recommended because it addresses the central gap across the literature: models can classify well, localize imperfectly, and generalize uncertainly.

## 5. Answers to the Four Required Questions

### 5.1 What is the most commonly used dataset, and why?

The most commonly recurring dataset family is the **NIH ChestX-ray collection and its CXR8/ChestX-ray14 derivatives**, appearing directly in [4], [5], [6]’s related benchmark ecosystem, [7] for pretraining, and in the RSNA/NIH lineage used by [3]. RSNA is also highly recurrent for pneumonia-specific localization [1,3,10]. The NIH/RSNA family is popular because it is large, publicly accessible, includes many disease labels, and has expert bounding-box subsets that support weakly supervised localization evaluation. However, “most commonly used” does not mean “best”: labels can be report-mined or weak, disease prevalence is uneven, and patient/site shift remains a concern.

### 5.2 Which is the best-performing model?

There is no single best model across tasks. For **supervised pneumonia bounding-box detection on RSNA**, Wu et al.’s anchor-free detector with augmentation and focal loss is best within its reported comparison, with AP 51.5 and AR_L 98.9 [1]. For **binary pneumonia classification**, Guo et al.’s ResNet-34 reports the highest directly stated test AUC among the reviewed direct studies (0.9949 internal test; 0.9835 external RAIG) [2], while Mahin et al.’s FreeMatch reaches 97% accuracy under a selected 20%-labeled binary setting [8]. For **weakly supervised report-grounded localization**, Bhalodia et al. reports MIMIC IoU@0.5 0.428 [10], whereas the GAN reports AUC 0.77 and 85% detection rate [3] under different definitions. For **general segmentation**, MedSAM is strongest across its broad external benchmark, but pneumonia-specific CXR results are NR [9]. These qualifications are necessary because AP, AUC, IoU, RoDeO, accuracy, and DSC measure different tasks.

### 5.3 What are the major limitations?

The major limitations are: (1) dataset shift and inadequate external validation; (2) noisy or weak labels and incomplete localization ground truth; (3) class and subtype imbalance; (4) shortcut learning from devices, site, acquisition, or report artifacts; (5) poor localization faithfulness despite high classification performance; (6) difficulty with diffuse, multifocal, subtle, and multiple lesions; (7) computational and reproducibility gaps; and (8) limited prospective clinical, reader, calibration, and subgroup evidence. The saliency benchmark [6] especially shows that classification performance and localization quality can diverge, while [5] shows that a method can improve overall localization yet fail for pneumonia classification.

### 5.4 What future improvement is recommended, and why?

A **multicenter, patient-disjoint, multimodal, uncertainty-calibrated semi-supervised model with explicit segmentation/localization and report/clinical-context supervision** is recommended. It should combine abundant weak image/report labels with a smaller expert box/mask set, support multiple variable-size lesions, use a compact deployable encoder, and be assessed with external subgroup validation, calibration, clinically meaningful localization metrics, and reader studies. This is the most defensible improvement because it simultaneously addresses label scarcity, imbalance, generalization, explainability, localization, and deployment cost—the recurring weaknesses identified across [1–10].

## 6. References

[1] L. Wu *et al.*, “Pneumonia detection based on RSNA dataset and anchor-free deep learning detector,” *Scientific Reports*, vol. 14, art. no. 1929, Jan. 2024, doi: [10.1038/s41598-024-52156-7](https://doi.org/10.1038/s41598-024-52156-7). Publisher: https://www.nature.com/articles/s41598-024-52156-7.

[2] K. Guo *et al.*, “Diagnosis and detection of pneumonia using weak-label based on X-ray images: a multi-center study,” *BMC Medical Imaging*, vol. 23, no. 1, art. no. 209, Dec. 2023, doi: [10.1186/s12880-023-01174-4](https://doi.org/10.1186/s12880-023-01174-4). Publisher: https://link.springer.com/article/10.1186/s12880-023-01174-4.

[3] K. N. Keshavamurthy, C. Eickhoff, and K. Juluru, “Weakly supervised pneumonia localization in chest X-rays using generative adversarial networks,” *Medical Physics*, vol. 48, no. 11, pp. 7154–7171, Nov. 2021, doi: [10.1002/mp.15185](https://doi.org/10.1002/mp.15185). Publisher: https://aapm.onlinelibrary.wiley.com/doi/10.1002/mp.15185.

[4] Y. Han *et al.*, “Radiomics-guided global-local Transformer for weakly supervised pathology localization in chest X-rays,” *IEEE Transactions on Medical Imaging*, vol. 42, no. 3, pp. 750–761, Mar. 2023, doi: [10.1109/TMI.2022.3217218](https://doi.org/10.1109/TMI.2022.3217218). Publisher: https://ieeexplore.ieee.org/document/9930800/.

[5] P. Müller, F. Meissen, G. Kaissis, and D. Rueckert, “Weakly supervised object detection in chest X-rays with differentiable ROI proposal networks and soft ROI pooling,” *IEEE Transactions on Medical Imaging*, vol. 44, no. 1, pp. 221–231, Jan. 2025, doi: [10.1109/TMI.2024.3435015](https://doi.org/10.1109/TMI.2024.3435015). Publisher: https://ieeexplore.ieee.org/document/10613874.

[6] A. Saporta *et al.*, “Benchmarking saliency methods for chest X-ray interpretation,” *Nature Machine Intelligence*, vol. 4, no. 10, pp. 867–878, Oct. 2022, doi: [10.1038/s42256-022-00536-x](https://doi.org/10.1038/s42256-022-00536-x). Publisher: https://www.nature.com/articles/s42256-022-00536-x.

[7] R.-K. Sheu *et al.*, “Interpretable classification of pneumonia infection using eXplainable AI (XAI-ICP),” *IEEE Access*, vol. 11, pp. 28896–28919, Mar. 2023, doi: [10.1109/ACCESS.2023.3255403](https://doi.org/10.1109/ACCESS.2023.3255403). Publisher: https://ieeexplore.ieee.org/document/10065420/.

[8] S. M. Mahin *et al.*, “From pneumonia to multi-disease: Interpretable and uncertainty-aware semi-supervised learning strategies for chest X-ray classification,” *IEEE Access*, vol. 14, pp. 127532–127551, 2026, doi: [10.1109/ACCESS.2026.3722370](https://doi.org/10.1109/ACCESS.2026.3722370). Publisher: https://ieeexplore.ieee.org/document/11647019.

[9] J. Ma *et al.*, “Segment anything in medical images,” *Nature Communications*, vol. 15, art. no. 654, Jan. 2024, doi: [10.1038/s41467-024-44824-z](https://doi.org/10.1038/s41467-024-44824-z). Publisher: https://www.nature.com/articles/s41467-024-44824-z.

[10] R. Bhalodia *et al.*, “Improving pneumonia localization via cross-attention on medical images and reports,” in *Medical Image Computing and Computer Assisted Intervention – MICCAI 2021*, Lecture Notes in Computer Science, vol. 12902, pp. 571–581, Springer, 2021, doi: [10.1007/978-3-030-87196-3_53](https://doi.org/10.1007/978-3-030-87196-3_53). Publisher: https://link.springer.com/chapter/10.1007/978-3-030-87196-3_53.

### Scope and reporting note

All numerical values and methodological details in this review are restricted to the verified records supplied for this assignment. Details not reported in those records are marked **NR**. Direct pneumonia studies are identified explicitly; benchmark, segmentation, and general pathology papers are not presented as direct evidence of pneumonia performance. Internal inconsistencies in source records, such as [2]’s test-specificity wording and [8]’s metadata/narrative discrepancies, are retained as caveats rather than silently reconciled.