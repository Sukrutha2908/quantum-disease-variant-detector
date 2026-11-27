# Quantum Computing Mini-Project – Abstract Format

---

### 1. Project Title:
**Quantum Disease Variant Detector: A Hybrid Quantum-Classical Machine Learning Platform for Genomic Pathogenicity Classification**

---

### 2. Problem Statement:
Identifying disease-related genetic variations (single nucleotide variants and polymorphisms) is a cornerstone of precision medicine, oncology, and genetic disease diagnosis. The human genome comprises over 3 billion base pairs with millions of polymorphic loci. Accurately analyzing and classifying variants as benign or pathogenic poses severe computational challenges due to high dimensionality, complex epistatic gene-gene interactions, and subtle non-linear regulatory dependencies (e.g., chromatin accessibility, evolutionary conservation, protein structural disruption). Conventional classical machine learning models often struggle to capture these non-linear correlations without suffering from the curse of dimensionality or overfitting. There is a strong scientific need to explore Quantum Machine Learning (QML) techniques—specifically Quantum Kernel Estimation and Variational Quantum Classifiers (VQC)—to project genomic feature vectors into high-dimensional quantum Hilbert spaces and evaluate whether quantum feature spaces provide superior boundary separation for classifying genetic variants.

---

### 3. Data Requirements and Sources:
* **Data Sources:**
  * **NCBI ClinVar Database:** Gold-standard curated repository of medically asserted human genomic variants and clinical significance classifications (Pathogenic, Likely Pathogenic, Benign, Likely Benign).
  * **gnomAD (Genome Aggregation Database):** Population-scale reference allele frequencies across diverse human ancestries.
  * **In-Silico Functional Scoring Databases:** Combined Annotation Dependent Depletion (CADD v1.6), SIFT (Sorting Intolerant From Tolerant), PolyPhen-2 (Polymorphism Phenotyping v2), and UCSC PhyloP 100-way vertebrate evolutionary conservation scores.
* **Data Features:**
  * Genomic identifiers: Chromosome (`chrom`), genomic coordinate (`pos`), reference allele (`ref`), alternate allele (`alt`), and affected gene (`gene`).
  * Molecular consequence: Missense, nonsense (`stop_gained`), frameshift, in-frame indel, splice-site donor/acceptor, and synonymous variants.
  * Quantitative in-silico pathogenicity metrics:
    * `cadd_phred` (0.0 to 45.0+): Integrated multi-annotation deleteriousness score.
    * `sift_score` (0.00 to 1.00): Amino acid tolerance score (scores $<0.05$ indicate deleteriousness).
    * `polyphen_score` (0.00 to 1.00): Structural damage prediction (scores $>0.85$ indicate damaging substitutions).
    * `phylop_score` ($-3.0$ to $+10.0$): Vertebrate conservation score reflecting evolutionary selection.
    * `gnomad_af` ($0.0$ to $1.0$): Population allele frequency (log-transformed).
* **Benchmark Curated Dataset:**
  * A balanced dataset of 600 clinically calibrated variants with ground-truth binary labels ($y \in \{0: \text{Benign}, 1: \text{Pathogenic}\}$), alongside established clinical benchmark presets (e.g., *BRCA1 c.5266dupC*, *TP53 p.R273H*, *CFTR p.Phe508del*, *LDLR p.D221G*, and benign polymorphisms in *BRCA1*, *TP53*, *CFTR*, *TTN*).

---

### 4. Proposed Solution Methodology:
The proposed solution implements a modular, hybrid quantum-classical pipeline:
1. **Genomic Preprocessing & Quantum Dimensionality Reduction:**
   * Feature engineering computes transition/transversion status ($Ts/Tv$), logarithmic transformation of allele frequencies ($-\log_{10}(\text{AF})$), and categorical consequence risk weightings.
   * Standard scaling is applied for classical models, followed by adaptive Principal Component Analysis (PCA) to map high-dimensional genomic feature vectors to $n$-qubit rotational phase angles bounded strictly within $[0, \pi]$.
2. **Quantum Feature Encoding ($ZZ$-Feature Map):**
   * Input phase angles $x \in [0, \pi]^n$ are embedded into a $2^n$-dimensional complex Hilbert space using the Havlíček $ZZ$-feature map:
     $$U_{\Phi(x)} = \exp\left(i \sum_{j=1}^n x_j Z_j + \sum_{j < k} (\pi - x_j)(\pi - x_k) Z_j Z_k\right)$$
   * First-order terms apply Hadamard gates and $R_y(x_j)$ single-qubit rotations, while second-order terms introduce entanglement via CNOT gates and parameterized $R_z(2(\pi - x_j)(\pi - x_k))$ rotations to capture epistatic interactions.
3. **Quantum Classifiers:**
   * **Variational Quantum Classifier (VQC):** Comprises the feature map $U_{\Phi(x)}$ followed by $L$ variational layers of parameterized rotations ($R_y(\theta)$, $R_z(\theta)$) and circular CNOT entanglement ladders. Measurement expectation values $\langle Z_0 \rangle$ are mapped to class probabilities via a sigmoid activation, optimized using the parameter-shift gradient rule.
   * **Quantum Support Vector Machine (QSVM):** Uses Quantum Kernel Estimation (QKE) to evaluate transition fidelity in Hilbert space:
     $$K(x_i, x_j) = |\langle \psi(x_i) | \psi(x_j) \rangle|^2 = |\langle 0 | U^\dagger_{\Phi(x_j)} U_{\Phi(x_i)} | 0 \rangle|^2$$
     The precomputed quantum Gram matrix is fed to a dual quadratic programming optimizer to construct maximum-margin separating hyperplanes.
4. **Classical Machine Learning Baselines & Benchmarking:**
   * Standard classical models—Support Vector Classifier (RBF kernel), Random Forest (100 trees), and Logistic Regression—are trained on identical data splits.
   * Performance is benchmarked using Accuracy, Precision, Recall/Sensitivity, Specificity, F1-Score, ROC-AUC, and latency.

---

### 5. Classical and Quantum Technology Involvement:
* **Classical Technology Involvement:**
  * Ingestion, parsing, and normalization of raw genomic coordinates and variant scores.
  * Feature scaling, categorical encoding, and adaptive PCA projection.
  * Classical model training, inference, and cross-validation (SVM, Random Forest, Logistic Regression).
  * Quadratic programming (dual optimization) for support vector weights given the quantum kernel matrix.
  * Classical gradient descent parameter updates (Adam/SGD) based on quantum expectation outputs.
  * Interactive user interface, dynamic Plotly visual rendering, and batch CSV export.
* **Quantum Technology Involvement:**
  * Multi-qubit statevector register initialization ($|0\rangle^{\otimes n}$) on quantum simulators.
  * Execution of quantum gates: Hadamard ($H$), Parameterized Single-Qubit Rotations ($R_y, R_z$), and Controlled-NOT ($CNOT$) entanglement ladders.
  * Unitary quantum state preparation mapping genomic data into quantum superpositions.
  * Quantum fidelity computation ($|\langle \psi_i | \psi_j \rangle|^2$) representing inner products in complex Hilbert space.
  * Quantum measurement expectation value extraction ($\langle \hat{Z} \rangle$) and individual qubit Bloch sphere vector calculations ($\langle \hat{X} \rangle, \langle \hat{Y} \rangle, \langle \hat{Z} \rangle$).

---

### 6. Proposed Technology Stack:
* **Core Language:** Python 3.13
* **Quantum Computing Framework:** PennyLane 0.45+ (with `default.qubit` and `pennylane-lightning` statevector simulator engines)
* **Classical Machine Learning & Statistics:** Scikit-Learn 1.8+, SciPy 1.17+
* **Data Processing & Analytics:** Pandas 2.3+, NumPy 2.4+
* **Web Application Framework:** Streamlit 1.58+
* **Interactive Visualization:** Plotly 7.1+ (Plotly Graph Objects & Express)
* **Automated Testing & QA:** Pytest 9.1+

---

### 7. Proposed System Architecture and Workflow:

```
+-----------------------------------------------------------------------------------------+
|                                    INPUT LAYER                                          |
|   - Manual Variant Parameters (Chrom, Pos, Ref, Alt, CADD, SIFT, PolyPhen, AF)         |
|   - Pre-loaded Clinical Presets (BRCA1, TP53, CFTR, LDLR, HBB) / Custom CSV Upload       |
+-----------------------------------------------------------------------------------------+
                                             |
                                             v
+-----------------------------------------------------------------------------------------+
|                             DATA PREPROCESSING PIPELINE                                 |
|   - Log Transformation: log_af = -log10(AF)                                             |
|   - Consequence Severity Mapping & Transition/Transversion Detection                    |
|   - Feature Standardization (Z-score) & Adaptive PCA Dimensionality Reduction           |
+-----------------------------------------------------------------------------------------+
                         /                                       \
                        v                                         v
+----------------------------------------+     +------------------------------------------+
|       QUANTUM ENCODING & QPU           |     |         CLASSICAL ML BASELINES           |
| - Angle & ZZ Feature Map U_Phi(x)      |     | - Support Vector Machine (RBF Kernel)    |
| - Variational Quantum Ansatz (Ry, Rz)  |     | - Random Forest Classifier (100 Trees)   |
| - Quantum Kernel Matrix K(xi, xj)      |     | - Logistic Regression                    |
| - Statevector & Bloch Vector Extraction|     |                                          |
| => Models: Quantum VQC & Quantum QSVM  |     |                                          |
+----------------------------------------+     +------------------------------------------+
                         \                                       /
                          v                                     v
+-----------------------------------------------------------------------------------------+
|                                ENSEMBLE CONSENSUS ENGINE                                |
|   - Pathogenicity Probability Aggregation & Risk Verdict Assignment                     |
|   - Metric Evaluation: Accuracy, Precision, Recall, Specificity, F1-Score, ROC-AUC      |
+-----------------------------------------------------------------------------------------+
                                             |
                                             v
+-----------------------------------------------------------------------------------------+
|                           INTERACTIVE STREAMLIT WEB DASHBOARD                           |
|   - Tab 1: Single Variant Pathogenicity Detector & Risk Badges                          |
|   - Tab 2: Quantum vs Classical Benchmark (ROC Curves, Radar Chart, Confusion Matrix)   |
|   - Tab 3: Quantum Circuit Schematic, Hilbert Statevector & Bloch Sphere Inspector      |
|   - Tab 4: ClinVar Benchmark Explorer & Batch CSV Inference/Download                    |
|   - Tab 5: Theory, Education Hub & Research Ethics Disclaimer                           |
+-----------------------------------------------------------------------------------------+
```

---

### 8. Expected Application Features and Outputs:
* **Interactive Single Variant Pathogenicity Detector:**
  * Intuitive input sliders and selectors for all genomic attributes, with 1-click clinical presets for validated disease mutations.
  * Real-time probabilistic classification cards comparing Quantum VQC, Quantum QSVM, Classical SVM, Random Forest, and Logistic Regression.
  * High-visibility consensus verdict badge (*Potentially Disease-Associated / Pathogenic* vs. *Benign / Likely Benign*).
* **Quantum Hilbert Space & Statevector Inspector:**
  * Visual ASCII circuit schematic showing exact quantum gate placements and phase rotations.
  * 16-basis computational state distribution ($|0000\rangle$ to $|1111\rangle$) displaying quantum superposition amplitudes for any query variant.
  * Multi-qubit Bloch vector expectation breakdown ($\langle X \rangle, \langle Y \rangle, \langle Z \rangle$) across all register wires.
  * 2D Quantum feature register projection mapping the query variant against benign and pathogenic data clusters.
* **Comparative Performance Benchmarking Dashboard:**
  * Side-by-side metric table highlighting best-performing models across Accuracy, Precision, Recall, Specificity, F1-Score, ROC-AUC, and inference latency.
  * Interactive multi-model ROC curves with exact AUC metrics.
  * Polar radar profile chart comparing model capability envelopes.
  * Side-by-side confusion matrix heatmaps showing false positive vs. false negative trade-offs.
* **Batch Genomic Variant Analysis & Export:**
  * Upload custom variant datasets in CSV format.
  * Rapid batch quantum kernel scoring and downloadable annotated CSV output.
* **Educational & Ethical Compliance:**
  * Guided explanations of quantum advantage in genomic epistasis.
  * Prominently displayed academic research disclaimer clarifying the tool's non-clinical, educational nature.
