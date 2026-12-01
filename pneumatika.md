# Automated Pneumonia Detection and Localization in Chest X-Rays: Literature Review

## 1. Introduction to Pneumonia Detection and Localization

Pneumonia is an acute infection of the lung parenchyma. On chest radiographs, it may appear as focal or multifocal opacity, consolidation, air-space infiltrates, or diffuse abnormalities. Chest X-ray (CXR) is widely available and relatively inexpensive, making it important for timely assessment, particularly where access to advanced imaging is limited. Yet radiographic appearances overlap with other diseases and normal variation, and subtle or multifocal findings can be difficult to identify. Delayed or missed recognition can therefore affect the timely clinical evaluation and management of patients. Automated systems could support early triage by identifying suspicious studies consistently and directing attention to relevant image regions; they are intended as decision support, not a replacement for clinical diagnosis.

Automated pneumonia analysis has two related goals. **Detection or classification** estimates whether pneumonia is present and may assign subtype or severity labels. **Localization** indicates where an abnormality appears, using boxes, segmentation masks, saliency maps, or abnormality maps. Localization is important because a positive class score alone does not show whether the model focused on lung pathology or on incidental cues such as devices or acquisition artifacts. This review covers the ten original pneumonia/CXR studies and benchmarks, adds the 2026 RSNA-based pneumonia preprint [15], and includes four broader medical-segmentation studies [11]–[14]. The broader segmentation papers inform annotation-efficient methods and model design, but they do not establish pneumonia performance unless a pneumonia-specific CXR result is reported. Results across the papers are not directly interchangeable because datasets, labels, supervision, and metrics differ.

## 2. Review of Existing Studies

### 2.1 Wu et al.: RSNA anchor-free pneumonia detection and localization [1]

This is a supervised CXR object-detection study. It uses the RSNA Pneumonia Detection Challenge, which distinguishes normal, abnormal without pneumonia, and pneumonia images. The paper reports 6,012 patients with at least one pneumonia condition; total image count and exact split counts are NR. Boxes were labeled by 18 radiologists from 16 institutions. Preprocessing/augmentation includes denoising or enhancement, flips, mirroring, luminance changes, and random crops; exact resizing and normalization are NR. The model is an anchor-free ResNet-50 detector with a five-level feature pyramid and classification/centroid and scale heads. It uses focal loss and Smooth L1 loss, Adam, batch size 1, and an RTX 2080 Ti. The best augmentation-plus-focal-loss configuration reports AP 51.5 and AR_L 98.9 at IoU 0.5. Predicted-box overlays are shown, but formal explainability is NR. The authors call for testing on more datasets and tasks; external validation and detailed split reporting are absent [1].

### 2.2 Guo et al.: weak-label pneumonia classification with CAM localization [2]

Guo et al. train a binary pneumonia-versus-normal classifier using image labels, then use class activation mapping (CAM) for weak localization. The internal Kermany cohort contains 5,856 images: 1,493 viral pneumonia, 2,780 bacterial pneumonia, and 1,583 normal, split 8:1:1. An external RAIG cohort has 3,900 images, balanced across COVID-19 pneumonia, other viral pneumonia, and normal. Images are resized to 224 × 224, normalized to [0,1], and augmented with flips and rotations. An ImageNet-pretrained ResNet-34 is fine-tuned with SGD for 100 epochs. Internal test AUC is 0.9949; external AUC is 0.9835, with external accuracy 94.62%. Mean CAM/doctor annotation IoU is 0.82 on 20 assessed images. The authors report weaker COVID-19 accuracy externally and note public-only data, limited localization quantification, and a fixed CAM threshold as limitations. Hospital-based prospective testing and a learned threshold are proposed [2].

### 2.3 Keshavamurthy et al.: GAN-based weakly supervised localization [3]

This direct pneumonia-localization study learns an abnormal-to-pseudo-normal translation from unpaired images and uses their pixel difference as an abnormality map. The RSNA/NIH subset contains 14,184 frontal CXRs, including 5,659 pneumonia-positive images; six radiologists annotated boxes. Images are resampled from 1024 × 1024 to 512 × 512, with optional mutual-information affine registration. A conditional Wasserstein GAN uses a U-Net generator and fully convolutional critic, with Wasserstein, minimality, and optional identity/registration losses. The best registration-plus-identity model reports pixel AUC 0.77, F1 0.43, and detection rate 85% at maximum pixel FPR 0.25. The difference map is visually interpretable but also responds to devices and non-pneumonia abnormalities. False positives near the diaphragm and false negatives in low-contrast cases are reported; the method trails box-supervised detection. Future work includes deformable registration, priors, pixel-level labels, and other diseases [3].

### 2.4 Han et al.: radiomics-guided global-local Transformer [4]

Han et al. present a weakly supervised multilabel localization/classification system for eight CXR findings, including pneumonia. NIH ChestX-ray14 contains 112,120 images from 30,805 patients; 880 box-annotated images are reserved for localization evaluation, while training uses image-level labels and patient-disjoint 70/10/20 splits. Images are resized to 224 × 224 and ImageNet-normalized; PyRadiomics extracts 107 features. The Radiomics-guided Global-Local Transformer combines a progressive-sampling ViT branch with a radiomics Transformer and generates boxes from attention. Pneumonia classification AUC is 0.79; pneumonia localization accuracy at IoU 0.5 is 0.12. Attention maps and boxes offer spatial evidence, but attention is coarse. Fixed disease-specific box sizes and difficulty distinguishing diffuse from localized disease are acknowledged. Proposed work includes more flexible boxes and finer disease labels [4].

### 2.5 Müller et al.: differentiable ROI proposal networks [5]

This weakly supervised multilabel detection study covers eight thoracic diseases, including pneumonia, using image-level labels for training and boxes for evaluation. ChestXray-8 contains 108,948 NIH images; its localization subset has 984 boxes across 882 unique-patient images. Images are resized to 224 × 224 and normalized; training uses color jitter and Gaussian blur. A DenseNet121 backbone feeds a patch branch and a differentiable ROI branch with learned ROI tokens, soft pooling, noisy-OR aggregation, and consistency losses. The overall RoDeO score is 34.0%, AP@0.5 is 6.34%, but pneumonia-specific total RoDeO is 0.0%, showing the gap between overall localization and pneumonia performance. Explicit ROI boxes provide localization; clinician-rated explanation quality is NR. Noisy labels, disease co-occurrence, inaccurate box shapes, small lesions, and multi-box cases are challenges. The authors propose stronger classification and multimodal/text-based supervision [5].

### 2.6 Saporta et al.: saliency-method benchmark [6]

This is a general CXR explainability benchmark rather than a pneumonia detector; pneumonia is excluded from its localization labels because it is a clinical rather than radiological diagnosis. It uses CheXpert (224,316 CXRs from 65,240 patients), with expert pixel annotations for ten findings. Images are resized to 320 × 320; DenseNet121, ResNet152, and Inception-v4 classifiers are tested with seven attribution methods, including Grad-CAM, integrated gradients, DeepLIFT, LRP, and occlusion. Grad-CAM with DenseNet121 is often strongest among the tested methods, but all methods fall below human localization. Support devices achieve AUROC 0.969 but mIoU 0.163, illustrating that good classification does not ensure faithful localization. Saliency maps may merge instances or extend beyond pathology. The authors recommend segmentation-supervised and counterfactual explanations, calibration work, and clinical studies of user trust [6].

### 2.7 Sheu et al.: XAI-ICP interpretable pneumonia classification [7]

XAI-ICP combines pneumonia classification with severity and quadrant-level outputs for infiltrates, cardiomegaly, and effusion. Data include NIH Open CXR (112,120 images), VinDr Open (18,000), and private TCVGH data (2,301); the study reports 1,700 retained VinDr and 601 TCVGH images after excluding corrupted scans. Preprocessing includes grayscale conversion, resizing, thoracic segmentation, Z-score normalization, augmentation, and quadrant division. An NIH-pretrained DenseNet121 is the principal model; SHAP supplies feature explanations, with Grad-CAM as a comparison. Transfer learning reports 93.29% accuracy and 95.43% AUC; the paper’s XAI score is described as at least 90%. Class imbalance and low precision/recall/F1 despite high accuracy are concerns. ICU/extreme cases were excluded, which limits generalization and conflicts with a broad claim of ICU suitability. Future directions include robust feedback updates, privacy, and international adaptation [7].

### 2.8 Mahin et al.: uncertainty-aware semi-supervised CXR classification [8]

This study compares supervised MobileNet variants with FixMatch, FlexMatch, and FreeMatch for binary normal/pneumonia and four-class COVID-19/normal/pneumonia/tuberculosis classification. The binary pediatric dataset has 5,863 images, with a balanced 2,600-image sample; the merged multiclass data contain 7,135 images before controlled sampling. Images are resized to 224 × 224, grayscale is converted to RGB, and weak/strong augmentations support semi-supervised learning. The systems include MobileNet-family backbones, Grad-CAM, Monte Carlo dropout, test-time augmentation, entropy referral, and calibration. FreeMatch reports up to 97% accuracy in selected low-label settings and ECE below 0.02. The high reported AUC (1.00) needs cautious interpretation given small validation sets and no external multicenter testing. The authors note pseudo-label uncertainty and lack of controlled isolation of COVID-19/TB effects; external validation and more controlled ablations are needed [8].

### 2.9 Ma et al.: MedSAM general medical-image segmentation [9]

MedSAM is a promptable medical-image segmentation foundation model, not a pneumonia-specific system. Its training corpus contains 1,570,263 image-mask pairs across ten modalities; the CXR pneumonia subset size and pneumonia-specific results are NR. Inputs are modality-normalized and resized to 1024 × 1024 × 3. The model uses a ViT-Base image encoder, prompt encoder, and mask decoder, trained with Dice plus BCE on 20 A100 GPUs. Across 86 internal and 60 external tasks it generally outperforms SAM and specialist baselines; a nasopharynx example reports median DSC 87.8%. Pneumonia-specific performance is not reported, so this is evidence for broad segmentation transfer, not a claim of CXR pneumonia accuracy. Modality imbalance and complex branching structures are limitations; the authors propose broader modality coverage and better handling of intricate anatomy [9].

### 2.10 Bhalodia et al.: CXR-report cross-attention for pneumonia localization [10]

This weakly supervised pneumonia-localization model uses report-derived attributes during training and image-only inference. MIMIC-CXR is reported as 473,064 images, 206,754 reports, and 63,478 patients; 11,308 pneumonia cases with extracted attributes are split 90/5/5. Additional evaluation uses RSNA boxes, ChestX-ray-8, and a COVID-19 severity subset. Report text is processed into a fixed keyword vocabulary and Word2Vec representations; image preprocessing is NR. A frozen ResNet-50 RetinaNet is combined with ROI weighting, attribute classification, and bidirectional cross-attention. On MIMIC, IoU@0.5 is 0.428 versus 0.369 for RetinaNet; attribute AUC is 0.84. Report-grounded attention provides localization evidence, but a formal clinician explainability study is NR. The paper notes scanner/site variation and a restricted vocabulary; a separate author limitations program is NR [10].

### 2.11 Wei and Huang: WeakMed box-supervised medical segmentation [11]

WeakMed is a general weakly supervised segmentation method intended to reduce reliance on pixel masks and limit box-shaped prediction bias. It evaluates SUN-SEG, Nuclei, WBC, ISIC, Chest X-ray, REFUGE, Spleen, LiTS, and KiTS across six modalities. Boxes are generated from available masks for training, with masks held out for evaluation; per-dataset counts and detailed split sizes are NR. Images are resized to 352 × 352. The method adds differentiable Mask-to-Box supervision and a multi-scale Scale Consistency loss to standard segmentation backbones (PVTv2-B2 and Res2Net-50); both modules are training-only. On SUN-SEG test, the PVT version reports Dice 85.9 and IoU 79.0, versus 77.7/66.0 for its BoxSup baseline. Across eight additional datasets, reported average Dice/IoU is 90.9/84.7. The paper does not present a separate XAI method; the segmentation output is the task result. It is relevant to CXR segmentation methodology, but does not establish a pneumonia-specific result. Box quality, thin/irregular objects, and large foregrounds remain limitations; suggested work includes sparse supervision, shape priors, and uncertainty [11].

### 2.12 Yu et al.: SimpleUNet for efficient medical segmentation [12]

SimpleUNet is a fully supervised 2D binary segmentation architecture designed to reduce U-Net parameters by selecting only part of the skip features, controlling width across stages, and adaptively fusing skip and decoder features. It is tested on a 2,936-image merged breast dataset (BUSI, DatasetB, BrEaST, BUS-BRA), ISIC 2017/2018, and KVASIR-SEG, with images generally resized to 256 × 256 and augmented using flips, scaling, CLAHE, and color jitter. Training uses AdamW for 200 epochs, five repetitions, and batch size 16 by default. The detailed comparison table lists a 0.016 parameter-count value (described by the authors as 16K parameters) with MBD mDice/mIoU 82.93/71.25; a larger SimpleUNet4+EECA48 variant is listed at 0.47 in that table and reports 85.70/75.47 on MBD and 85.72 mDice on KVASIR. Measured latency is reported, but low parameter count does not always mean lower computation or latency. The work does not report a separate explainability method; it focuses on efficiency. Its experiments are binary and 2D, and the authors identify multiclass, multicenter, and 3D validation as future work. The abstract describes a 0.67 MB model and scores of 85.76/75.60, which differ slightly from the detailed table’s reported configuration and result [12].

### 2.13 Kimbowa et al.: XTinyU-Net initialization-time model selection [13]

XTinyU-Net selects a compact dataset-specific U-Net width without training every candidate. The study uses BUS-BRA, EchoNet-Dynamic, ISIC 2018, FiVES, ACDC, and BraTS2020 under default dataset splits and nnU-Net preprocessing/training settings. The authors create ten channel-capped variants and use the root-mean-square Jacobian of model outputs with respect to a small sample of unlabeled images to detect a capacity-collapse boundary. The chosen network is still trained on labeled masks; “training-free” refers only to selection. Results are averaged over three runs. On BUS-BRA, XTinyU-Net achieves Dice 90.64 with 20.39k parameters and 0.92 GFLOPs, versus nnU-Net’s 89.90 with 33.47M parameters and 62.40 GFLOPs. This is a general medical segmentation study, not pneumonia evidence, and no separate XAI evaluation is reported. The paper reports robustness to initialization and sample count, but selection depends on representative unlabeled inputs and a width-scaled U-Net family; prospective validation and device-level latency are NR [13].

### 2.14 Huang et al.: AdwU-Net adaptive depth-and-width search [14]

AdwU-Net is a general 3D medical-image segmentation and architecture-search study, not a pneumonia detector. It evaluates ten Medical Segmentation Decathlon (MSD) tasks using the nnU-Net preprocessing pipeline and five-fold cross-validation. Its differentiable search uses adaptive blocks to select the number of convolutional layers and channels at each U-Net resolution stage, sharing weights across candidate options to limit search cost. On the MSD leaderboard, the authors report an overall average Dice score of 0.7803 and the best result in six of ten tasks among the compared methods; on the prostate subset, five-fold average Dice is 0.7738 versus 0.7544 for the 3D nnU-Net baseline, with the reported improvement statistically significant. Architecture search took two days on one 32-GB NVIDIA V100, followed by retraining of the selected architecture. The paper supports task-specific U-Net capacity selection across varied 3D segmentation tasks, but contains no CXR or pneumonia experiment and no clinical explainability evaluation. Its relevance here is methodological rather than direct evidence for pneumonia localization [14].

### 2.15 Singh: segmentation-derived pneumonia detection on RSNA [15]

Singh’s 2026 arXiv preprint trains a U-Net to segment suspected pneumonia and derives image-level detection from whether its predicted mask contains positive pixels. It uses 26,684 RSNA frontal CXRs, including 6,012 positive images, and converts radiologist-drawn rectangular boxes into binary pixel masks. Images are resized to 128 × 128; the final model uses 16 initial filters, dropout of 0.2, and focal loss with α = 0.25 and γ = 2 to address severe pixel-level imbalance. On the 2,668-image held-out test set, the model reports pixel-level F1 of 0.45 and image-level detection precision 0.71, recall 0.52, F1 0.60, and specificity 0.91. The mask provides a spatial output, but it is trained against rectangular box-derived targets rather than expert pixel masks. Crucially, the study does not compare its segmentation-first model with a detection-only classifier, so it shows a working detector but does not establish that segmentation training improves detection. Low resolution, modest sensitivity, limited training runs, and the absence of repeated-run variability estimates are acknowledged limitations [15].

## 3. Comparative Analysis

### 3.1 Datasets and supervision

NIH-derived collections are the most recurrent CXR data family: ChestX-ray14/CXR8 supports [4], [5], and pretraining in [7]; the RSNA/NIH family appears in [1] and [3]. Kermany supports [2] and [8], while CheXpert [6] and MIMIC-CXR [10] add separate large benchmarks. Singh [15] also uses RSNA, but converts boxes to approximate pixel masks; this is not equivalent to expert pixel-level segmentation. AdwU-Net [14] broadens the architecture-search evidence across 3D MSD tasks, but has no CXR evaluation. These datasets and methods differ in source and label type: report-mined image labels, expert boxes, box-derived masks, pixel masks, and report-derived attributes are not interchangeable. The segmentation studies broaden methodological coverage but do not replace pneumonia-specific, multicenter validation. None of the reviewed designs alone demonstrates prospective site-level generalization [1]–[15].

### 3.2 Preprocessing and model architecture

CXR classifiers commonly resize to 224 × 224 and normalize to [0,1] or ImageNet statistics [2], [4], [5], [8]. Other pipelines use 512 × 512 resampling and registration for GAN localization [3], thoracic segmentation and quadrant division for XAI-ICP [7], or modality-dependent preprocessing at 1024 × 1024 for MedSAM [9]. Singh [15] uses 128 × 128 inputs and box-derived masks, while AdwU-Net [14] searches depth and width in a 3D U-Net within the nnU-Net pipeline. Among the other segmentation additions, WeakMed resizes images to 352 × 352 and adds box-consistency losses; SimpleUNet typically resizes to 256 × 256 and changes skip-feature selection and fusion; XTinyU-Net largely inherits dataset-specific nnU-Net preprocessing. Architecture follows task: detection heads predict boxes [1], CAM and saliency methods expose classifier regions [2], [6], weakly supervised ROI and attention systems predict localized regions [4], [5], [10], while [11]–[14] focus on segmentation methods and model design.

### 3.3 Performance and explainability

No single metric ranks all systems. The supervised RSNA detector [1] reports AP 51.5; the CAM classifier [2] reports internal test AUC 0.9949 and external AUC 0.9835; the report-grounded model [10] reports MIMIC IoU@0.5 0.428. Singh [15] reports test image-level F1 0.60 and pixel-level F1 0.45, but its pixel targets are derived from boxes and are not comparable to expert-mask segmentation results. These metrics measure different tasks and datasets. The saliency benchmark [6] shows why classification AUC cannot substitute for localization quality. Among the general segmentation studies, AdwU-Net reports an overall MSD Dice score of 0.7803 across diverse 3D tasks, WeakMed reports SUN-SEG Dice/IoU of 85.9/79.0, SimpleUNet reports compact-model scores on non-CXR tasks, and XTinyU-Net reports efficiency across six non-pneumonia tasks. None establishes a pneumonia-specific CXR segmentation benchmark result. CAM, Grad-CAM, SHAP, attention maps, report-grounded ROIs, and difference maps offer distinct forms of spatial evidence, but validation against expert regions remains limited across the pneumonia literature [1]–[15].

### 3.4 Computational complexity and limitations

Direct deployment cost is inconsistently reported. Mahin et al. [8] compare MobileNet FLOPs, memory, and inference time; SimpleUNet [12] reports parameters, GMACs, and latency; XTinyU-Net [13] reports parameters and FLOPs. AdwU-Net [14] reports a two-GPU-day architecture search on one V100, but standardized deployment latency and energy are NR. Many pneumonia-focused studies likewise omit standardized inference cost. Key limitations include noisy labels, imbalance, weak external testing, shortcut cues, coarse saliency, multiple or diffuse lesions, and limited reader studies. Singh [15] adds low input resolution, box-mask approximation, low detection recall, and no direct detection-only comparator; AdwU-Net’s results do not establish transfer to CXR. The other segmentation papers also rely on box quality, have limited task scope, or depend on representative inputs for architecture selection. Efficiency and explainability should therefore be evaluated together with segmentation quality and clinical utility.

### 3.5 Mandatory comparison table

| Study | Dataset / task | Model and preprocessing | Key result | Explainability / localization | Main limitation |
|---|---|---|---|---|---|
| Wu et al. [1] | RSNA; supervised pneumonia boxes | Anchor-free ResNet-50; augmentation details partly NR | AP 51.5; AR_L 98.9 | Predicted boxes; formal XAI NR | Split/external validation details NR |
| Guo et al. [2] | Kermany + RAIG; pneumonia classification | ResNet-34; 224 × 224, flips/rotations | Internal AUC 0.9949; external 0.9835 | CAM; mean expert IoU 0.82 on 20 images | Public-only data; threshold and localization sample limits |
| Keshavamurthy et al. [3] | RSNA/NIH; weak pneumonia localization | Conditional WGAN; resampled/registered CXR | AUC 0.77; F1 0.43 | Abnormality difference map | Device false positives; trails box supervision |
| Han et al. [4] | NIH ChestX-ray14; 8-class localization | Radiomics-guided Transformer; 224 × 224 | Pneumonia AUC 0.79; IoU@0.5 0.12 | Attention boxes + radiomics | Coarse attention and fixed boxes |
| Müller et al. [5] | CXR8; weakly supervised detection | DenseNet121 + differentiable ROIs; 224 × 224 | Overall RoDeO 34.0%; pneumonia RoDeO 0.0% | Predicted ROIs | Pneumonia classification and multi-box issues |
| Saporta et al. [6] | CheXpert; saliency benchmark (pneumonia excluded) | CNNs + 7 saliency methods; 320 × 320 | Saliency below human localization | Grad-CAM, IG, DeepLIFT, LRP, occlusion | Explanations often coarse and non-specific |
| Sheu et al. [7] | NIH/VinDr/TCVGH; classification/severity | DenseNet121 + transfer learning | Accuracy 93.29%; AUC 95.43% | SHAP, Grad-CAM, human feedback | Imbalance; ICU exclusion inconsistency |
| Mahin et al. [8] | Pediatric CXR + 4-class merged data | MobileNet + semi-supervised learning; 224 × 224 | FreeMatch up to 97% accuracy | Grad-CAM, MC dropout, ECE | No external multicenter validation |
| Ma et al. [9] | 1.57M multi-modal masks; general segmentation | MedSAM ViT-Base; prompt-based | Nasopharynx median DSC 87.8%; CXR pneumonia NR | Prompted masks; formal XAI NR | Modality imbalance and complex structures |
| Bhalodia et al. [10] | MIMIC/RSNA/CXR8 + reports; pneumonia localization | RetinaNet + report cross-attention | MIMIC IoU@0.5 0.428 | Report-grounded ROI attention | Limited vocabulary; author limitations NR |
| Wei & Huang [11] | 9 datasets/6 modalities; box-supervised segmentation | M2B + scale consistency; 352 × 352 | SUN-SEG test Dice/IoU 85.9/79.0 | Segmentation masks | Boxes generated from masks; irregular-object difficulty |
| Yu et al. [12] | MBD, ISIC, KVASIR; 2D binary segmentation | SimpleUNet; selected skip features, fixed width | Table value 0.016 (authors: 16k params), MBD 82.93/71.25; table value 0.47 variant 85.70/75.47 | No separate XAI | Binary 2D scope; abstract/table discrepancy |
| Kimbowa et al. [13] | 6 datasets; dataset-adaptive U-Net segmentation | Jacobian-based width selection + nnU-Net training | BUS-BRA Dice 90.64 with 20.39k params | Segmentation output; no dedicated XAI | Selection/domain dependence; clinical CXR evidence NR |
| Huang et al. [14] | 10 MSD tasks; 3D general medical segmentation | AdwU-Net differentiable depth/width search; nnU-Net pipeline | Overall MSD Dice 0.7803; 6/10 task bests reported | Segmentation masks; no dedicated XAI | No CXR/pneumonia evaluation; search cost is 2 GPU-days |
| Singh [15] | RSNA; box-supervised segmentation-derived detection | 128 × 128 U-Net; focal loss, dropout; boxes converted to masks | Test pixel F1 0.45; detection F1 0.60, recall 0.52 | Predicted mask; no expert pixel-mask comparison | No detection-only baseline; low sensitivity; single-run variability |

## 4. Identification of Future Work Direction

### 4.1 Dataset quality, class imbalance, and generalization

Future pneumonia studies should use patient-disjoint, multicenter cohorts with clear acquisition, demographic, view-position, disease-subtype, and split metadata. External site testing should be routine, not optional. Report-mined and weak labels should be checked against expert adjudication, and class imbalance should be addressed with balanced sampling or suitable losses without leaking patients across splits. The RSNA-based preprint [15] should be extended with external testing and evaluated against genuine expert masks where available, since its box-derived targets cannot establish precise lesion contours. Performance should include sensitivity, specificity, macro-F1, PR-AUC, calibration, and subgroup confidence intervals, not accuracy alone [1]–[10], [15].

### 4.2 Computational cost and model design

Reports should standardize parameter count, FLOPs, memory, latency, energy, throughput, and hardware. SimpleUNet and XTinyU-Net show routes to compact models, while AdwU-Net [14] searches task-specific U-Net depth and width; its two-GPU-day search cost illustrates why end-to-end search and deployment costs should be measured. A common study should compare compact and searched model families on the same CXR benchmark and report deployment latency. Architecture selection should also be evaluated by total savings, including search, sensitivity screening, and final training [12]–[14].

### 4.3 Explainability, localization, and multiclass challenges

Explanations should be tested against expert boxes or masks and evaluated for faithfulness and clinical usefulness, rather than judged from attractive overlays. Models should distinguish pneumonia from devices, ribs, diaphragm, and co-occurring disease, while supporting diffuse, multifocal, and irregular regions. Fixed-size or single-region assumptions are inadequate for many CXRs. More flexible multi-lesion segmentation, boundary uncertainty, report/anatomy grounding, and explicit alternative diagnoses should be explored [3]–[6], [10], [11].

### 4.4 Recommended Integrated Direction

**Recommendation:** A patient-disjoint RSNA study using a lightweight U-Net [17] for weakly supervised pneumonia segmentation from bounding boxes, measuring stagewise channel sensitivity, comparing uniform reduction with one nonuniform U-Net, and testing a box-aware loss against plain rectangle pseudo-masks [16].

**Research question:** How can a lightweight U-Net be designed through forward stagewise channel-capacity analysis to perform weakly supervised pneumonia segmentation from RSNA bounding boxes, while keeping box coverage and outside-box leakage within tolerance of the full-width baseline at much lower computational cost?

**Why we should work on this:**
    Boxes are cheap, masks are expensive: learning localization from boxes makes screening   affordable where radiologists are scarce.
    Small models are deployable: finding the minimum useful capacity enables low-resource and edge deployment.
    RSNA work stops at detection: no one asks how small a segmentation model can get before localization fails.
    Uniform shrinking may waste capacity: stagewise sensitivity tells us where channels actually matter.
    Weak labels may need different capacity: this has never been checked, so the answer is both practical and scientific.
    
XTinyU-Net [13] uses initialization-time sensitivity on unlabeled images to select U-Net width, then trains the selected model with labeled masks. SimpleUNet [12] reduces U-Net complexity for fully supervised segmentation. Singh [15] converts RSNA bounding boxes into rectangular masks to train a U-Net and derive image-level detection, but does not study stagewise capacity selection or compare box-aware loss with rectangle-mask supervision. In the literature reviewed through 1 December 2026, we found no study combining RSNA box supervision with stagewise channel-capacity analysis, uniform-versus-nonuniform width reduction, and that loss comparison.

## 5. Answers to the Four Required Questions

### 5.1 What is the most commonly used dataset, and why?

The NIH ChestX-ray family and its CXR8/ChestX-ray14 derivatives recur most often among the reviewed CXR studies, appearing in [3]–[5], [7], and [10] or their related evaluation pipelines. RSNA is also prominent in pneumonia box detection and localization [1], [3], [10]. These datasets are popular because they are large, accessible, and have disease labels or localization annotations. Frequency does not mean superiority: report-mined labels, class imbalance, and site shift remain important concerns. The three newly added general segmentation papers do not change the most-used pneumonia CXR dataset conclusion.

### 5.2 Which is the best-performing model?

There is no single best model across tasks. For supervised RSNA pneumonia box detection, Wu et al.’s anchor-free detector reports AP 51.5 and AR_L 98.9 [1]. For binary pneumonia classification, Guo et al.’s ResNet-34 reports test AUC 0.9949 and external AUC 0.9835 [2]. For report-grounded weak pneumonia localization, Bhalodia et al. report MIMIC IoU@0.5 0.428 [10]. These numbers answer different questions and cannot be ranked as one leaderboard. Among the added segmentation papers, WeakMed is strongest only within its reported box-supervised segmentation benchmark; its CXR result is not reported as pneumonia-specific [11].

### 5.3 What are the major limitations of current systems?

Major limitations include weak or noisy labels, class imbalance, insufficient external validation, possible shortcut learning, coarse or unfaithful localization, difficulty with diffuse or multiple lesions, inconsistent reporting of splits and computational cost, and too few prospective reader or clinical utility studies. The new segmentation papers add limitations around synthetic box generation for evaluation [11], binary 2D validation and the distinction between model size and latency [12], and the need for representative unlabeled inputs and final labeled training [13].

### 5.4 What future improvement is recommended, and why?
The recommended improvement is a patient-disjoint RSNA study of a lightweight U-Net for weakly supervised pneumonia localization from bounding boxes. The study will measure stagewise channel sensitivity, compare uniform channel reduction with sensitivity-guided nonuniform reduction, and evaluate a box-aware loss against rectangle pseudo-mask supervision. Localization quality, pseudo-mask agreement, and computational efficiency will be evaluated separately because the RSNA dataset provides bounding boxes rather than true pixel-level pneumonia masks.
This direction is relevant because it addresses two important limitations in existing systems: unreliable or imprecise localization from weak annotations and the high computational cost of deep-learning models. It also provides a practical approach for developing smaller models suitable for low-resource deployment.
Proposed research question: **How can a lightweight U-Net preserve box-consistent pneumonia localization while substantially reducing computational cost on the RSNA chest-X-ray dataset?**

## 6. References

[1] L. Wu *et al*., “Pneumonia detection based on RSNA dataset and anchor-free deep learning detector,” *Scientific Reports*, vol. 14, Art. no. 1929, 2024, doi: [10.1038/s41598-024-52156-7](https://doi.org/10.1038/s41598-024-52156-7).

[2] K. Guo *et al*., “Diagnosis and detection of pneumonia using weak-label based on X-ray images: A multi-center study,” *BMC Medical Imaging*, vol. 23, Art. no. 209, 2023, doi: [10.1186/s12880-023-01174-4](https://doi.org/10.1186/s12880-023-01174-4).

[3] K. N. Keshavamurthy, C. Eickhoff, and K. Juluru, “Weakly supervised pneumonia localization in chest X-rays using generative adversarial networks,” *Medical Physics*, vol. 48, no. 11, pp. 7154–7171, 2021, doi: [10.1002/mp.15185](https://doi.org/10.1002/mp.15185).

[4] Y. Han *et al*., “Radiomics-guided global-local Transformer for weakly supervised pathology localization in chest X-rays,” *IEEE Transactions on Medical Imaging*, vol. 42, no. 3, pp. 750–761, 2023, doi: [10.1109/TMI.2022.3217218](https://doi.org/10.1109/TMI.2022.3217218).

[5] P. Müller, F. Meissen, G. Kaissis, and D. Rueckert, “Weakly supervised object detection in chest X-rays with differentiable ROI proposal networks and soft ROI pooling,” *IEEE Transactions on Medical Imaging*, vol. 44, no. 1, pp. 221–231, 2025, doi: [10.1109/TMI.2024.3435015](https://doi.org/10.1109/TMI.2024.3435015).

[6] A. Saporta *et al*., “Benchmarking saliency methods for chest X-ray interpretation,” *Nature Machine Intelligence*, vol. 4, no. 10, pp. 867–878, 2022, doi: [10.1038/s42256-022-00536-x](https://doi.org/10.1038/s42256-022-00536-x).

[7] R.-K. Sheu *et al*., “Interpretable classification of pneumonia infection using eXplainable AI (XAI-ICP),” *IEEE Access*, vol. 11, pp. 28896–28919, 2023, doi: [10.1109/ACCESS.2023.3255403](https://doi.org/10.1109/ACCESS.2023.3255403).

[8] S. M. Mahin *et al*., “From pneumonia to multi-disease: Interpretable and uncertainty-aware semi-supervised learning strategies for chest X-ray classification,” *IEEE Access*, vol. 14, pp. 127532–127551, 2026, doi: [10.1109/ACCESS.2026.3722370](https://doi.org/10.1109/ACCESS.2026.3722370).

[9] J. Ma *et al*., “Segment anything in medical images,” *Nature Communications*, vol. 15, Art. no. 654, 2024, doi: [10.1038/s41467-024-44824-z](https://doi.org/10.1038/s41467-024-44824-z).

[10] R. Bhalodia *et al*., “Improving pneumonia localization via cross-attention on medical images and reports,” in *Medical Image Computing and Computer Assisted Intervention—MICCAI 2021*, Lecture Notes in Computer Science, vol. 12902, pp. 571–581, Springer, 2021, doi: [10.1007/978-3-030-87196-3_53](https://doi.org/10.1007/978-3-030-87196-3_53).

[11] J. Wei and H. Huang, “Rethinking box supervision: Bias-free weakly supervised medical segmentation,” in *Proc. IEEE/CVF Conf. Computer Vision and Pattern Recognition (CVPR)*, 2026, pp. 8525–8534. DOI: NR in the accessible CVF record. [Online]. Available: [CVF Open Access](https://openaccess.thecvf.com/content/CVPR2026/papers/Wei_Rethinking_Box_Supervision_Bias-Free_Weakly_Supervised_Medical_Segmentation_CVPR_2026_paper.pdf).

[12] X. Yu *et al*., “Simple is what you need for efficient and accurate medical image segmentation,” *Expert Systems with Applications*, vol. 304, Art. no. 130687, 2026, doi: [10.1016/j.eswa.2025.130687](https://doi.org/10.1016/j.eswa.2025.130687).

[13] A. Kimbowa, M. Heidari, D. Liu, and I. Hacihaliloglu, “XTinyU-Net: Training-free U-Net scaling via initialization-time sensitivity,” in *Medical Image Computing and Computer Assisted Intervention—MICCAI 2026*, Lecture Notes in Computer Science, vol. 16880, pp. 666–676, Springer, 2027, doi: [10.1007/978-3-032-38069-2_63](https://doi.org/10.1007/978-3-032-38069-2_63).



[14] Z. Huang, Z. Wang, Z. Yang, and L. Gu, “AdwU-Net: Adaptive Depth and Width U-Net for Medical Image Segmentation by Differentiable Neural Architecture Search,” in *Proceedings of the 5th International Conference on Medical Imaging with Deep Learning*, Proceedings of Machine Learning Research, vol. 172, pp. 576–589, 2022. [Online]. Available: [PMLR](https://proceedings.mlr.press/v172/huang22b.html).

[15] M. Singh, “Pneumonia Detection on Chest X-Rays Derived from a U-Net Segmentation Model,” *arXiv preprint* arXiv:2611.09943, 2026. [Online]. Available: [arXiv](https://arxiv.org/abs/2611.09943).


## supporting papers
[16] H. Kervadec, J. Dolz, S. Wang, E. Granger, and I. Ben Ayed, “Bounding boxes for weakly supervised segmentation: Global constraints get close to full supervision,” in *Proc. 3rd Conf. Medical Imaging with Deep Learning*, Proceedings of Machine Learning Research, vol. 121, pp. 365–381, 2020. [Online]. Available: [PMLR](https://proceedings.mlr.press/v121/kervadec20a.html).

[17] O. Ronneberger, P. Fischer, and T. Brox, “U-Net: Convolutional networks for biomedical image segmentation,” in *Medical Image Computing and Computer-Assisted Intervention—MICCAI 2015*, Lecture Notes in Computer Science, vol. 9351, pp. 234–241, Springer, 2015, doi: [10.1007/978-3-319-24574-4_28](https://doi.org/10.1007/978-3-319-24574-4_28).

# dataset
[i] Radiological Society of North America, “2018 RSNA Pneumonia Detection Challenge: Dataset Description.” [Online]. Available: [RSNA](https://www.rsna.org/artificial-intelligence/ai-image-challenge/rsna-pneumonia-detection-challenge-2018). [Accessed: Nov. 28, 2026].

[ii] Stanford Center for Artificial Intelligence in Medicine and Imaging, “CheXlocalize: Radiologist-annotated segmentation dataset.” [Online]. Available: [Stanford AIMI](https://aimi.stanford.edu/datasets/chexlocalize). Dataset DOI: [10.71718/hap9-kn94](https://doi.org/10.71718/hap9-kn94). [Accessed: Nov. 28, 2026].
