# Automated Pneumonia Detection, Localization and Explainable AI-Based Screening System: A Scientific Literature Review

## Executive Summary
This report presents a comprehensive scientific literature review on automated pneumonia detection, localization, and explainable AI (XAI) screening systems using chest radiographs. Pneumonia remains a significant global health challenge, and deep learning (DL) has emerged as a powerful tool for assisting radiologists in its diagnosis. This review evaluates various methodologies, ranging from convolutional neural networks (CNNs) to Vision Transformers (ViTs) and hybrid architectures, emphasizing the transition from simple classification to weakly supervised localization and clinically interpretable decision support. By analyzing ten core studies and additional supporting literature, the report identifies the RSNA Pneumonia Detection Challenge dataset as the primary benchmark. Key findings highlight that while state-of-the-art models achieve accuracies exceeding 95% and AUC values above 0.99, challenges remain in generalizability, anatomical consistency of explanations, and clinical calibration.

## Table of Contents
1. [Introduction to Pneumonia Detection and Localization](#1-introduction-to-pneumonia-detection-and-localization)
2. [Review of Existing Studies](#2-review-of-existing-studies)
3. [Comparative Analysis](#3-comparative-analysis)
4. [Future Work Direction](#4-future-work-direction)
5. [Answers to Required Questions](#5-answers-to-required-questions)
6. [References](#6-references)

---

## 1. Introduction to Pneumonia Detection and Localization
Pneumonia is a lung infection characterized by inflammation of the air sacs, which can fill with fluid or pus, appearing as opacities on chest radiographs (CXRs). Early diagnosis is critical for effective treatment, yet interpreting CXRs requires significant expertise and is subject to intra-observer variability. Automation in pneumonia detection aims to provide decision support by flagging suspicious regions and providing quantitative assessments.

Localization refers to the identification of specific regions of interest (ROI) where pneumonia is present, often using bounding boxes or heatmaps. Traditional object detection requires pixel-level or box-level annotations, which are labor-intensive to produce. Consequently, recent research focuses on weakly supervised localization, where image-level labels are used to infer lesion locations through techniques like Class Activation Mapping (CAM). Furthermore, the "black-box" nature of deep learning necessitates Explainable AI (XAI) to ensure that models focus on clinically relevant features rather than shortcuts, thereby building trust in medical settings [1], [5], [10].

---

## 2. Review of Existing Studies

### 2.1. Weak-Label Based Detection and Localization
Guo et al. [1] developed a diagnostic model using ResNet34 for the classification and localization of pneumonia lesions. Utilizing two datasets (one with 5,856 images and another with COVID-19/pneumonia cases), the system employed Class Activation Maps (CAM) for weak supervision. The model achieved a high AUC of 0.9949 and 98.29% accuracy on the test set, with external validation AUC reaching 0.9835. The study demonstrates that deep learning can accurately locate lesions even with limited annotation information [1].

### 2.2. Anchor-Free Deep Learning Detector
Wu et al. [26] proposed an anchor-free detection framework specifically for the RSNA Pneumonia Detection Challenge dataset. Unlike traditional detectors that rely on predefined anchor boxes, this method simplifies the detection process for lung opacities. The system emphasizes data augmentation to improve robustness. While specific numerical accuracy for classification was not the primary metric, the anchor-free approach aims to reduce computational complexity while maintaining localization precision [26].

### 2.3. Generative Adversarial Networks for Localization
Keshavamurthy et al. [27] explored weakly supervised localization using Generative Adversarial Networks (GANs). This approach leverages the generative capabilities of GANs to identify abnormalities without requiring extensive bounding box annotations. By learning the distribution of normal lung images, the model can highlight deviations corresponding to pneumonia-associated opacities, offering an alternative to standard discriminative localization techniques [27].

### 2.4. Radiomics-Guided Global-Local Transformer
The study described in [29] introduces a Radiomics-Guided Global-Local Transformer for weakly supervised pathology localization. This architecture combines the global context modeling of Transformers with local feature extraction guided by radiomic signatures. By integrating radiomics, the model ensures that the attention mechanisms are aligned with clinically significant textural and geometric properties of pneumonia opacities, improving the reliability of the localization [29].

### 2.5. Differentiable ROI Proposal Networks
Müller et al. [31] presented a weakly supervised object detection framework utilizing differentiable ROI proposal networks and soft ROI pooling. This methodology allows for the end-to-end training of detection models using only image-level labels. By making the ROI selection process differentiable, the model can refine its internal representation of lung opacities, leading to improved detection performance without the need for manual bounding box labels during training [31].

### 2.6. Segment Anything in Medical Images (MedSAM)
Ma et al. [30] introduced MedSAM, a foundation model for medical image segmentation. While not specific to pneumonia classification, MedSAM provides a robust framework for masking lung regions, which is a critical preprocessing step for pneumonia detection. Joseph et al. [9] subsequently utilized MedSAM-guided Transformer frameworks to enhance U-Net segmentation, achieving an AUROC of 0.973. This highlights the importance of precise anatomical segmentation in reducing "false-positive" signals from outside the lung fields [9], [30].

### 2.7. Cross-Attention Fusion of Images and Reports
Bhalodia et al. [28] improved pneumonia localization by employing cross-attention mechanisms between medical images and their corresponding radiology reports. This multi-modal approach leverages the descriptive power of clinical text to guide the visual attention of the deep learning model. By correlating linguistic cues with radiographic features, the system achieves more accurate and clinically consistent localization of pneumonia-associated opacities [28].

### 2.8. HybridCATNet: CNN-Transformer Framework
Abdullah et al. [10] developed HybridCATNet, which integrates CNN local encoding with Transformer global context modeling. The system uses a 9-channel early multi-channel fusion strategy, including U-Net lung segmentation and edge enhancement. It achieved a 10-fold cross-validation accuracy of 96.93% and an AUC of 0.9953. For explainability, it integrates Grad-CAM and SHAP, though the authors noted limitations in its binary formulation and the potential vulnerability of frozen segmentation modules [10].

### 2.9. LungX: Hybrid EfficientNet-ViT
Yerzhanuly [11] proposed LungX, a hybrid architecture combining EfficientNet, CBAM attention, and Vision Transformers. Evaluated on 20,000 images from RSNA and CheXpert, it achieved an accuracy of 86.5% and an AUC of 0.943. The model uses interpretable attention maps for lesion localization, demonstrating a 6.7% AUC improvement over standard EfficientNet-B0 baselines [11].

### 2.10. Beyond Accuracy: Generalization and XAI
Trînc et al. [22] evaluated ResNet50, InceptionV3, and Xception for binary pneumonia classification. While these models achieved near 100% accuracy on standard splits, performance dropped to 94-95% on combined validation sets. The study found that models often focused outside lung regions, emphasizing the need for rigorous preprocessing (segmentation, orientation correction) and interpretability-driven evaluation to ensure models are "correct for the right reasons" [22].

---

## 3. Comparative Analysis

The table below compares the methodologies, datasets, and performance of the reviewed studies.

| Study | Dataset | Preprocessing | Architecture | Performance Metrics | Limitations |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Guo et al. [1] | Public (5,856 images + COVID) | NR | ResNet34 + CAM | Accuracy 98.29%, AUC 0.9949 | NR |
| Wu et al. [26] | RSNA Challenge | Data Augmentation | Anchor-Free Detector | AP 52.9%, AR 97.5% [6] | NR |
| Keshavamurthy [27] | Chest X-rays | NR | GAN-based Localization | NR | NR |
| TMI 2023 [29] | Chest X-rays | Radiomics Guidance | Global-Local Transformer | NR | NR |
| Müller et al. [31] | Chest X-rays | NR | Soft ROI Pooling | NR | NR |
| Joseph et al. [9] | RSNA & NIH (n=28,526) | MedSAM-guided | Transformer U-Net | AUROC 0.973, ECE 0.008 | clinically inappropriate overconfidence |
| Bhalodia et al. [28] | Medical Images + Reports | NR | Cross-Attention | NR | NR |
| Abdullah et al. [10] | Kermany + RSNA (8,478) | U-Net Segment, 9-ch Fusion | HybridCATNet | Accuracy 96.93%, AUC 0.9953 | Binary scope; Retrospective |
| Yerzhanuly [11] | RSNA + CheXpert (20k) | NR | Hybrid EfficientNet-ViT | Accuracy 86.5%, AUC 0.943 | Multi-center validation needed |
| Trînc et al. [22] | Mooney + RSNA | Lung Segmentation | ResNet, Inception, Xception | Validation Acc 94-95% | Attention outside lung regions |
| Trivedi et al. [12] | Multiclass Datasets | ADCGAN Augmentation | SCViT-CheXNet | Accuracy 99% | NR |
| Salkade et al. [16] | Paul Mooney (5,863) | CLAHE, Edge Detect | Customized CNN | Accuracy 93.75%, F1 95.15% | ROI not extracted separately |
| Gahlot et al. [19] | NR | NR | Self-Attention + VGG16 | Accuracy 96.3%, AUC 0.972 | Global feature dependency |
| Tariq et al. [20] | Public (5,856) | Lung region pre-processing | XAI model | Accuracy 94.2%, AUC 0.97 | External validation needed |

*Note: NR indicates Not Reported in the source material.*

---

## 4. Future Work Direction
Based on the limitations identified in current systems, several directions for future research are recommended:
- **Prospective Clinical Evaluation:** Most studies rely on retrospective datasets. Future research should involve multi-center prospective trials to assess real-world diagnostic utility and impact on clinical workflows [10], [20], [23].
- **Integration of Multi-Modal Data:** Combining radiographic images with clinical text (reports) or knowledge graphs can improve localization accuracy and reasoning [24], [28].
- **Robustness to Population Shift:** Models must be tested on diverse populations and scanner types to ensure generalizability, as current models show performance drops on independent validation sets [22], [23].
- **Advanced XAI Metrics:** Moving beyond visual heatmaps, research should focus on quantitative evaluation of explanation consistency and fidelity to ensure models focus on pathologically relevant areas [14], [18], [23].
- **Handling Multi-Label Complexity:** Expanding models from binary classification to multi-label differential diagnosis is necessary for complex clinical scenarios where pneumonia may coexist with other pathologies [10], [24].

---

## 5. Answers to the Required Questions

### (1) Most commonly used dataset and why?
The most commonly used dataset is the **RSNA Pneumonia Detection Challenge** dataset (often sourced from Kaggle). It is cited by the majority of the reviewed papers [1], [6], [9], [10], [11], [14], [15], [17], [18], [21], [22], [24], [26]. It is preferred because it provides high-quality expert-annotated bounding boxes for localization, contains a large number of samples (~26,000 images), and serves as a standardized benchmark for comparing detection and localization algorithms in the research community.

### (2) Best-performing model?
The **HybridCATNet** [10] and the diagnostic model by **Guo et al.** [1] are among the top performers for binary classification. HybridCATNet achieved a 10-fold cross-validation accuracy of **96.93%** and an AUC of **0.9953**. Guo et al. reported a test accuracy of **98.29%** and AUC of **0.9949**. For multiclass detection, the **SCViT-CheXNet** [12] reported an accuracy of **99%**, although direct comparison is difficult due to varying dataset compositions.

### (3) Major limitations of current systems?
The major limitations identified include:
- **Generalization Gaps:** Models often achieve high accuracy on benchmark datasets but struggle with population shifts or institutional variations [22], [23].
- **"Right for the Wrong Reasons":** XAI analyses reveal that some models focus on artifacts or regions outside the lungs rather than actual pathological signs [22].
- **Binary Over-simplification:** Many systems use a binary "pneumonia vs. normal" framework, which is insufficient for clinical differential diagnosis [10].
- **Overconfidence:** Some models provide overconfident predictions that are not well-calibrated for clinical safety [9], [25].

### (4) Recommended future improvement and why?
The primary recommended improvement is the **integration of symbolic clinical knowledge (Knowledge Graphs) and multi-modal data (radiology reports)** with deep learning architectures. This is recommended because pure visual feature learning often misses subtle context and can lead to uninterpretable reasoning. Incorporating medical domain knowledge ensures that the model's decision-making process aligns with established clinical guidelines, thereby increasing physician trust and diagnostic reliability [24], [28].

---

## 6. References
[1] Diagnosis and detection of pneumonia using weak-label based on X-ray images: a multi-center study
[2] Weakly Supervised Pneumonia Localization from Chest X-Rays Using Deep Neural Network and Grad-CAM Explanations
[3] AI-Assisted Pneumonia Detection, Localisation and Report Generation from Chest X-rays
[4] Explainable Pneumonia Detection from Chest X-Ray Images Using a ResNet-50 Based Deep Learning Framework
[5] Chest X-ray Analysis for Pneumonia and Tuberculosis Detection using CNNs and Vision Transformers with Explainable AI
[6] Pneumonia X‐ray detection with anchor‐free detection framework and data augmentation
[7] Identification of Pneumonia in Chest X-Ray Images Using Generative and Explainable AI Methods
[8] High-Accuracy Pneumonia Detection using Swin Transformer and Explainable AI
[9] Calibrated pneumonia detection in chest X-rays via cross-attention fusion of foundation model features and lung-masked representations
[10] HybridCATNet: an explainable CNN–Transformer framework with early multi-channel fusion and uncertainty estimation for pneumonia detection from chest X-rays
[11] LungX: A Hybrid EfficientNet-Vision Transformer Architecture with Multi-Scale Attention for Accurate Pneumonia Detection
[12] Hybrid Separable Conv-ViT–CheXNet with Explainable Localization for Pneumonia Diagnosis
[13] PneuXAI-Net: Real-Time Explainable Deep Learning Framework For Multi-Class Pneumonia Detection Using Chest X-Rays
[14] Comparative Analysis of Visual Explainable AI Techniques for Chest X-ray Classification
[15] Hybrid Attention- Based Grad- CAM with Gan-Augmented Training for Interpretable Medical Image Classification for Pneumonia Detection
[16] An Efficient Hypertuned DNN Based Approach for Pneumonia Detection
[17] PneumoScan: A Deep Learning Method for Identifying Pneumonia in Chest X-Rays
[18] Explainable Deep Learning for Clinically Trustworthy Pneumonia Detection from Chest Radiographs
[19] Reducing False-Negative Risk in Automated Pneumonia Screening Using Attention-Guided Deep Learning
[20] An Explainable AI-Based Deep Learning Approach for Pneumonia Classification Using Chest X-Rays
[22] Beyond Accuracy: An Explainable AI Approach to Chest X-Ray Pneumonia Detection
[23] Performance-interpretability trade-offs and generalization in deep learning for pneumonia detection: A benchmarking study
[24] Med-ViX-Ray: Enhancing explainable chest X-ray analysis with clinical knowledge graphs
[26] Pneumonia detection based on RSNA dataset and anchor-free deep learning detector
[27] Weakly supervised pneumonia localization in chest X-rays using generative adversarial networks.
[28] Improving Pneumonia Localization via Cross-Attention on Medical Images and Reports
[29] Radiomics-Guided Global-Local Transformer for Weakly Supervised Pathology Localization in Chest X-Rays
[30] Segment anything in medical images
[31] Weakly supervised object detection in chest X-Rays with differentiable ROI proposal networks and soft ROI pooling

## References

[1]K. Guo, J. Cheng, K. Li, L. Wang, Y. Lv, and D. Cao, “Diagnosis and detection of pneumonia using weak-label based on X-ray images: a multi-center study,” BMC Medical Imaging, vol. 23, Dec. 2023, doi: 10.1186/s12880-023-01174-4.

[2]K. Shahi and A. Bagale, “Weakly Supervised Pneumonia Localization from Chest X-Rays Using Deep Neural Network and Grad-CAM Explanations,” vol. abs/2511.00456, Nov. 2025, doi: 10.54364/jaiai.2024.1126.

[3]F. Boiardi, A. D. Lain, and J. M. Posma, “AI-Assisted Pneumonia Detection, Localisation and Report Generation from Chest X-rays,” medRxiv, Mar. 2026, doi: 10.64898/2026.03.20.26348879.

[4]G. Sitam and A. C. Katuwal, “Explainable Pneumonia Detection from Chest X-Ray Images Using a ResNet-50 Based Deep Learning Framework,” Journal of advance college of engineering and management, vol. 12, pp. 89–104, May 2026, doi: 10.3126/jacem.v12i01.93909.

[5]M. S. M. Rafi, M. S. Ali, M. M. Hossen, S. Z. R. Sneha, and M. S. Arefin, “Chest X-ray Analysis for Pneumonia and Tuberculosis Detection using CNNs and Vision Transformers with Explainable AI,” pp. 1–6, Oct. 2025, doi: 10.1109/compas67506.2025.11381721.

[6]N. Yan and Y. Tao, “Pneumonia X‐ray detection with anchor‐free detection framework and data augmentation,” International Journal of Imaging Systems and Technology, vol. 33, no. 4, pp. 1235–1246, Feb. 2023, doi: 10.1002/ima.22860.

[7]G. Appasami, N. Savarimuthu, and K. Bakiya, “Identification of Pneumonia in Chest X-Ray Images Using Generative and Explainable AI Methods,” Advances in computational intelligence and robotics book series, pp. 79–108, July 2026, doi: 10.4018/979-8-2600-2701-1.ch003.

[8]G. A. Muthulingam, K. Ponnuchamy, S. J. Devi, Y. Meghana, O. Amarnadh, and S. A. K. U. Umoor, “High-Accuracy Pneumonia Detection using Swin Transformer and Explainable AI,” pp. 1–5, Nov. 2025, doi: 10.1109/gcwcn66157.2025.11448399.

[9]H. Joseph and A. J, “Calibrated pneumonia detection in chest X-rays via cross-attention fusion of foundation model features and lung-masked representations,” Research on Biomedical Engineering, vol. 42, no. 2, Apr. 2026, doi: 10.1007/s42600-026-00474-2.

[10]Abdullah et al., “HybridCATNet: an explainable CNN–Transformer framework with early multi-channel fusion and uncertainty estimation for pneumonia detection from chest X-rays,” Frontiers in digital health, vol. 8, pp. 1769444–1769444, July 2026, doi: 10.3389/fdgth.2026.1769444.

[11]M. Yerzhanuly, “LungX: A Hybrid EfficientNet-Vision Transformer Architecture with Multi-Scale Attention for Accurate Pneumonia Detection,” arXiv.org, vol. abs/2511.18425, Nov. 2025, doi: 10.48550/arxiv.2511.18425.

[12]K. N. Trivedi and C. B. Thacker, “Hybrid Separable Conv-ViT–CheXNet with Explainable Localization for Pneumonia Diagnosis,” Journal of Electronics, Electromedical Engineering, and Medical Informatics, vol. 8, no. 2, pp. 473–489, Feb. 2026, doi: 10.35882/jeeemi.v8i2.1262.

[13]Mr.K.Srikanth, B. Sharmila, P. M. Lakshmi, D. R. Abhishek, P. Veerababu, and S. J. V. Somesh, “PneuXAI-Net: Real-Time Explainable Deep Learning Framework For Multi-Class Pneumonia Detection Using Chest X-Rays,” Jan. 2026, doi: 10.5281/zenodo.19592844.

[14]A. Anjana, “Comparative Analysis of Visual Explainable AI Techniques for Chest X-ray Classification,” Jan. 2026, doi: 10.5281/zenodo.19505602.

[15]M. D and Subhashree. M, “Hybrid Attention- Based Grad- CAM with Gan-Augmented Training for Interpretable Medical Image Classification for Pneumonia Detection,” pp. 1–5, June 2026, doi: 10.1109/icscan66520.2026.11588418.

[16]S. A. Salkade and S. Rathi, “An Efficient Hypertuned DNN Based Approach for Pneumonia Detection,” Indian journal of science and technology, vol. 17, no. 25, pp. 2667–2678, June 2024, doi: 10.17485/ijst/v17i25.1230.

[17]M. Mohanraj, Prabhu. S. Alwin, and K. C. Vibin, “PneumoScan: A Deep Learning Method for Identifying Pneumonia in Chest X-Rays,” pp. 1–6, Oct. 2025, doi: 10.1109/ssitcon66133.2025.11342036.

[18]A. Y. Abdelkafy, M. A. Shaaban, and A. E.-W. E. Ghonimi, “Explainable Deep Learning for Clinically Trustworthy Pneumonia Detection from Chest Radiographs,” pp. 1–7, May 2026, doi: 10.1109/iicc69623.2026.11581914.

[19]M. Gahlot and P. Ghosh, “Reducing False-Negative Risk in Automated Pneumonia Screening Using Attention-Guided Deep Learning,” vol. 18, no. 15s, pp. 41–53, Aug. 2026, doi: 10.70917/ijcisim-2026-4346.

[20]M. Tariq and F. Shah, “An Explainable AI-Based Deep Learning Approach for Pneumonia Classification Using Chest X-Rays,” Journal of Engineering and Computational Intelligence Review, Oct. 2026, doi: 10.63544/84fzr154.

[21]P. Rajput and S. K. Garg, “Explainable AI-Enhanced Machine Learning for Reliable Pneumonia Detection in Medical Imaging,” pp. 1262–1270, July 2026, doi: 10.1109/icicit69063.2026.11634009.

[22]E. Trînc, C. Ancuti, C. Stolojescu-Crisan, and V.-A. Niță, “Beyond Accuracy: An Explainable AI Approach to Chest X-Ray Pneumonia Detection,” pp. 253–262, Sept. 2025, doi: 10.1109/synasc69064.2025.00041.

[23]F. Gómez-Vela, A. L. López, F. Divina, and M. García-Torres, “Performance-interpretability trade-offs and generalization in deep learning for pneumonia detection: A benchmarking study,” Applied Intelligence, vol. 56, no. 14, Sept. 2026, doi: 10.1007/s10489-026-07398-5.

[24]M. Cieri and F. Palomba, “Med-ViX-Ray: Enhancing explainable chest X-ray analysis with clinical knowledge graphs,” Computer Methods and Programs in Biomedicine, vol. 280, pp. 109313–109313, Mar. 2026, doi: 10.1016/j.cmpb.2026.109313.

[25]F. Mallek, Z. Alghamdi, S. Guizani, and H. Hamam, “Diagnostic-Field Variational Intelligence for Trustworthy Pneumonia Screening: A UVIF-Based Framework for Explainable and Calibration-Aware Clinical Decision Support,” May 2026, doi: 10.20944/preprints202605.1557.v1.

[26]L. Wu et al., “Pneumonia detection based on RSNA dataset and anchor-free deep learning detector,” Dental science reports, vol. 14, Jan. 2024, doi: 10.1038/s41598-024-52156-7.

[27]K. N. Keshavamurthy, K. N. Keshavamurthy, C. Eickhoff, and K. Juluru, “Weakly supervised pneumonia localization in chest X-rays using generative adversarial networks.,” Medical Physics, vol. 48, no. 11, pp. 7154–7171, Aug. 2021, doi: 10.1002/MP.15185.

[28]R. Bhalodia et al., “Improving Pneumonia Localization via Cross-Attention on Medical Images and Reports,” arXiv: Image and Video Processing, Oct. 2021.

[29]“Radiomics-Guided Global-Local Transformer for Weakly Supervised Pathology Localization in Chest X-Rays,” IEEE Transactions on Medical Imaging, vol. 42, no. 3, pp. 750–761, Mar. 2023, doi: 10.1109/tmi.2022.3217218.

[30]“Segment Anything in Medical Images,” Apr. 2023, doi: 10.48550/arxiv.2304.12306.

[31]P. Müller, F. Meissen, G. Kaissis, and D. Rueckert, “Weakly Supervised Object Detection in Chest X-Rays with Differentiable ROI Proposal Networks and Soft ROI Pooling,” arXiv.org, vol. abs/2402.11985, Feb. 2024, doi: 10.48550/arxiv.2402.11985.
