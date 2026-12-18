# Genetic Report Parser and Research Analysis Helpers
import os
import re
import json
import io
import numpy as np
import pandas as pd

# Optional pypdf import with graceful fallback
try:
    import pypdf
    PYPDF_AVAILABLE = True
except ImportError:
    PYPDF_AVAILABLE = False


# ========================================================================= #
#                   CLINICAL PHARMACOGENOMICS KNOWLEDGE BASE                #
# ========================================================================= #
CLINICAL_KNOWLEDGE_BASE = {
    'BRCA1': {
        'gene_full_name': 'Breast Cancer Gene 1 (DNA Repair / Homologous Recombination)',
        'chromosome': '17',
        'disease_name': 'Hereditary Breast and Ovarian Cancer Syndrome (HBOC)',
        'inheritance': 'Autosomal Dominant',
        'penetrance': 'High (~70% lifetime risk for breast cancer; ~44% for ovarian cancer)',
        'organ_systems': ['Breast', 'Ovaries', 'Fallopian Tubes', 'Peritoneum', 'Pancreas', 'Prostate'],
        'pathophysiology': 'Disrupts double-strand DNA repair via homologous recombination (HR), leading to genomic instability and hypersensitivity to DNA double-strand crosslinking agents.',
        'prescribed_medicines': [
            {
                'name': 'Olaparib (Lynparza)',
                'class': 'Targeted PARP Inhibitor',
                'dosage': '300 mg orally twice daily',
                'indication': 'Adjuvant therapy for HER2-negative high-risk early breast cancer or germline BRCA-mutated advanced ovarian / metastatic breast cancer.',
                'mechanism': 'Induces synthetic lethality by trapping PARP on single-strand DNA breaks, forcing lethal collapse of replication forks in HR-deficient cells.'
            },
            {
                'name': 'Talazoparib (Talzenna)',
                'class': 'Potent PARP Inhibitor',
                'dosage': '1 mg orally once daily',
                'indication': 'Deleterious germline BRCA-mutated HER2-negative locally advanced or metastatic breast cancer.',
                'mechanism': 'High-potency catalytic inhibition and robust PARP-DNA trapping.'
            },
            {
                'name': 'Carboplatin / Cisplatin',
                'class': 'Platinum-Based Chemotherapy',
                'dosage': 'AUC 5-6 IV every 3 weeks (as prescribed by oncologist)',
                'indication': 'First-line neoadjuvant / metastatic setting for triple-negative or BRCA-deficient cancers.',
                'mechanism': 'Forms inter-strand DNA crosslinks that cannot be repaired by homologous recombination.'
            }
        ],
        'precautions': [
            'Annual bilateral breast MRI with contrast starting at age 25; alternate with annual mammography beginning at age 30 (screening every 6 months).',
            'Consider risk-reducing bilateral salpingo-oophorectomy (BSO) between ages 35 and 40 upon completion of childbearing (reduces ovarian cancer risk by 80-90%).',
            'Discuss risk-reducing bilateral mastectomy options with a surgical oncologist (reduces breast cancer risk by >90%).',
            'Avoid unopposed estrogen hormone replacement therapy (HRT) where possible.',
            'Maintain healthy BMI, engage in regular aerobic exercise, and restrict alcohol intake.',
            'Cascade genetic counseling and testing strongly advised for all first-degree relatives (50% inheritance risk).'
        ]
    },
    'TP53': {
        'gene_full_name': 'Tumor Protein p53 (The Guardian of the Genome)',
        'chromosome': '17',
        'disease_name': 'Li-Fraumeni Syndrome (LFS) / Multiple Early-Onset Malignancies',
        'inheritance': 'Autosomal Dominant',
        'penetrance': 'Very High (>90% lifetime cancer risk across lifetime; early childhood onset possible)',
        'organ_systems': ['Bone (Osteosarcoma)', 'Soft Tissue (Sarcoma)', 'Brain Tumors', 'Adrenocortical Carcinoma', 'Breast', 'Leukemia'],
        'pathophysiology': 'Loss of cell cycle G1/S checkpoint arrest and apoptosis following DNA damage, allowing uncontrolled proliferation of mutated cells.',
        'prescribed_medicines': [
            {
                'name': 'Targeted Protocol Therapies (e.g. WEE1 Inhibitors / Checkpoint Immunotherapy)',
                'class': 'Precision Oncology Regimen',
                'dosage': 'Per specialized clinical oncology protocol (e.g. Adavosertib trials)',
                'indication': 'Active LFS-associated malignancies under specialized cancer genetics center management.',
                'mechanism': 'Targets synthetic lethality vulnerabilities in p53-null cancer cell cycle checkpoints.'
            },
            {
                'name': 'Pembrolizumab (Keytruda)',
                'class': 'Anti-PD-1 Monoclonal Antibody',
                'dosage': '200 mg IV every 3 weeks or 400 mg every 6 weeks',
                'indication': 'Advanced solid tumors exhibiting high tumor mutational burden (TMB-H) or MSI-H secondary to p53 inactivation.',
                'mechanism': 'Restores anti-tumor T-cell mediated immune destruction.'
            }
        ],
        'precautions': [
            'CRITICAL CAUTION: Strictly avoid diagnostic and therapeutic ionizing radiation (CT scans, fluoroscopy, dental X-rays, radiotherapy) unless life-threatening; radiation strongly induces secondary primary malignancies in TP53 carriers.',
            'Undergo annual comprehensive whole-body MRI (WB-MRI) and brain MRI protocol (Toronto Protocol) starting in infancy or at diagnosis.',
            'Comprehensive clinical physical and dermatologic examination every 6 months.',
            'Colonoscopy and upper endoscopy every 2-3 years starting at age 25.',
            'High-index surveillance for acute symptoms: immediate evaluation for persistent bone pain, neurological changes, or abdominal masses.',
            'Urgent genetic counseling for all family members.'
        ]
    },
    'CFTR': {
        'gene_full_name': 'Cystic Fibrosis Transmembrane Conductance Regulator (Chloride Channel)',
        'chromosome': '7',
        'disease_name': 'Cystic Fibrosis (CF) / CFTR-Related Disorder',
        'inheritance': 'Autosomal Recessive',
        'penetrance': 'Complete in biallelic pathogenic mutations',
        'organ_systems': ['Lungs', 'Pancreas', 'Gastrointestinal Tract', 'Liver', 'Sweat Glands', 'Male Reproductive Tract'],
        'pathophysiology': 'Defective chloride and bicarbonate epithelial transport results in thick, inspissated viscous mucus, chronic endobronchial bacterial infections, bronchiectasis, and exocrine pancreatic insufficiency.',
        'prescribed_medicines': [
            {
                'name': 'Trikafta (Elexacaftor / Tezacaftor / Ivacaftor)',
                'class': 'Next-Gen CFTR Modulator Combination',
                'dosage': 'Morning: 2 tablets (Elexacaftor 100mg/Tezacaftor 50mg/Ivacaftor 75mg); Evening: 1 tablet (Ivacaftor 150mg) with fat-containing food',
                'indication': 'Patients with CF aged 2 years and older with at least one F508del mutation or responsive mutation.',
                'mechanism': 'Dual correctors facilitate CFTR protein cellular processing and cell-surface trafficking; potentiator augments channel open-probability.'
            },
            {
                'name': 'Dornase Alfa (Pulmozyme)',
                'class': 'Recombinant Human DNase Mucolytic',
                'dosage': '2.5 mg nebulized inhalation once daily',
                'indication': 'Management of cystic fibrosis to improve pulmonary function and reduce exacerbations.',
                'mechanism': 'Hydrolyzes extracellular DNA from degenerate neutrophils in pulmonary secretions, decreasing mucus viscoelasticity.'
            },
            {
                'name': 'Pancrelipase (Creon / Zenpep)',
                'class': 'Exocrine Pancreatic Enzyme Replacement',
                'dosage': 'Individualized per meal based on lipase units (e.g. 500-2,500 lipase units/kg/meal)',
                'indication': 'Exocrine pancreatic insufficiency in cystic fibrosis.',
                'mechanism': 'Delivers porcine-derived lipase, protease, and amylase directly to the duodenum for fat and nutrient absorption.'
            }
        ],
        'precautions': [
            'Perform daily airway clearance therapy (chest physiotherapy / oscillating positive expiratory pressure vest) twice daily.',
            'Strict airborne and contact infection control precautions against Pseudomonas aeruginosa and Burkholderia cepacia.',
            'Maintain high-calorie, high-fat diet with fat-soluble vitamin supplementation (Vitamins A, D, E, K).',
            'Monitor for CF-Related Diabetes (CFRD) with annual 2-hour oral glucose tolerance test (OGTT) starting at age 10.',
            'Ensure adequate salt supplementation and hydration during exercise and hot climate exposure.',
            'Annual pulmonary function testing (spirometry) and respiratory sputum cultures.'
        ]
    },
    'LDLR': {
        'gene_full_name': 'Low-Density Lipoprotein Receptor',
        'chromosome': '19',
        'disease_name': 'Familial Hypercholesterolemia (FH) / Premature Coronary Artery Disease',
        'inheritance': 'Autosomal Dominant',
        'penetrance': 'High (untreated men have ~50% risk of CAD by age 50; women ~30% by age 60)',
        'organ_systems': ['Cardiovascular System', 'Coronary Arteries', 'Aortic Root', 'Tendons (Xanthomas)', 'Eyes (Corneal Arcus)'],
        'pathophysiology': 'Impaired hepatic clearance of circulating low-density lipoprotein (LDL) particles causes lifelong severe hypercholesterolemia and accelerated coronary atherogenesis.',
        'prescribed_medicines': [
            {
                'name': 'Atorvastatin / Rosuvastatin',
                'class': 'High-Intensity HMG-CoA Reductase Inhibitor',
                'dosage': 'Atorvastatin 80 mg daily OR Rosuvastatin 40 mg daily at bedtime',
                'indication': 'First-line therapy for heterozygous and homozygous familial hypercholesterolemia.',
                'mechanism': 'Inhibits hepatic cholesterol biosynthesis, dramatically upregulating cell-surface LDL receptors and accelerating plasma LDL-C clearance.'
            },
            {
                'name': 'Ezetimibe (Zetia)',
                'class': 'Niemann-Pick C1-Like 1 (NPC1L1) Inhibitor',
                'dosage': '10 mg orally once daily',
                'indication': 'Combination therapy with high-intensity statin for additive LDL-C lowering.',
                'mechanism': 'Blocks dietary and biliary cholesterol absorption at the brush border of the small intestine.'
            },
            {
                'name': 'Evolocumab (Repatha) or Alirocumab (Praluent)',
                'class': 'PCSK9 Monoclonal Antibody',
                'dosage': '140 mg subcutaneous injection every 2 weeks or 420 mg monthly',
                'indication': 'Patients with FH requiring additional LDL-C lowering or statin intolerance.',
                'mechanism': 'Prevents PCSK9-mediated lysosomal degradation of LDL receptors, increasing receptor recycling by up to 20-fold.'
            }
        ],
        'precautions': [
            'Target LDL-C goal: < 70 mg/dL (< 1.8 mmol/L), or < 55 mg/dL if clinical cardiovascular disease or diabetes is present.',
            'Adhere to a strict Mediterranean or low-saturated-fat (< 7% total energy) and low-cholesterol (< 200 mg/day) diet.',
            'Baseline non-invasive cardiovascular assessment: Coronary Artery Calcium (CAC) CT score, CT coronary angiography, and carotid ultrasound.',
            'Zero tolerance for smoking or nicotine products (exponentially multiplies cardiovascular infarction risk).',
            'Screen all first-degree relatives via cascade lipid testing and targeted genetic sequencing from age 5.'
        ]
    },
    'HBB': {
        'gene_full_name': 'Hemoglobin Subunit Beta',
        'chromosome': '11',
        'disease_name': 'Sickle Cell Anemia / Beta-Thalassemia Major or Intermedia',
        'inheritance': 'Autosomal Recessive',
        'penetrance': 'High in homozygotes or compound heterozygotes (HbS/HbS, HbS/Beta-Thal)',
        'organ_systems': ['Blood & Bone Marrow', 'Spleen', 'Vascular Endothelium', 'Kidneys', 'Lungs', 'Bones & Joints'],
        'pathophysiology': 'A single nucleotide substitution (e.g. c.20A>T, p.Glu6Val) creates abnormal hemoglobin S (HbS) which polymerizes under deoxygenation, forming rigid sickled red cells that cause microvascular vaso-occlusion, tissue ischemia, and severe hemolytic anemia.',
        'prescribed_medicines': [
            {
                'name': 'Hydroxyurea (Hydrea / Siklos)',
                'class': 'Ribonucleotide Reductase Inhibitor / HbF Inducer',
                'dosage': '15-20 mg/kg orally once daily; titrate by 5 mg/kg every 8-12 weeks to maximum tolerated dose',
                'indication': 'Sickle cell disease patients aged 9 months and older to reduce frequency of vaso-occlusive pain crises and acute chest syndrome.',
                'mechanism': 'Stimulates production of protective fetal hemoglobin (HbF, alpha2-gamma2), which inhibits intracellular HbS polymerization.'
            },
            {
                'name': 'Voxelotor (Oxbryta)',
                'class': 'HbS Polymerization Inhibitor',
                'dosage': '1,500 mg orally once daily with or without food',
                'indication': 'Treatment of sickle cell disease in adults and pediatric patients 4 years and older.',
                'mechanism': 'Allosterically binds the N-terminal valine of the alpha chain of hemoglobin, increasing oxygen affinity and keeping HbS in the non-polymerizing oxygenated state.'
            },
            {
                'name': 'Crizanlizumab (Adakveo)',
                'class': 'P-Selectin Monoclonal Antibody',
                'dosage': '5 mg/kg IV infusion at week 0, week 2, and every 4 weeks thereafter',
                'indication': 'Reduction of vaso-occlusive crisis frequency in sickle cell disease.',
                'mechanism': 'Blocks endothelial and platelet P-selectin, preventing cellular adhesion in microvasculature.'
            }
        ],
        'precautions': [
            'Maintain aggressive hydration (minimum 2.5 - 3.5 liters/day) to prevent blood hyperviscosity and vaso-occlusion.',
            'Avoid rapid temperature drops, unpressurized aviation, and strenuous high-altitude exertion which precipitate sickling crises.',
            'Annual Transcranial Doppler (TCD) ultrasonography in pediatric patients aged 2-16 to identify stroke risk.',
            'Daily prophylactic oral penicillin V for pediatric patients up to age 5; mandatory full pneumococcal and meningococcal immunization.',
            'Prompt medical presentation for any fever >= 38.5C (101.3F) due to functional asplenia and risk of overwhelming encapsulated bacterial sepsis.'
        ]
    },
    'APOE': {
        'gene_full_name': 'Apolipoprotein E (Lipid & Amyloid-Beta Clearance)',
        'chromosome': '19',
        'disease_name': 'Late-Onset Alzheimer Disease Susceptibility / Type III Dysbetalipoproteinemia',
        'inheritance': 'Complex / Semi-Dominant Susceptibility Allele',
        'penetrance': 'Moderate (e4/e4 homozygotes have 12-15x risk; e3/e4 heterozygotes have 3-4x risk)',
        'organ_systems': ['Central Nervous System (Hippocampus, Cortex)', 'Cerebral Microvasculature', 'Cardiovascular System'],
        'pathophysiology': 'ApoE4 isoform binds with lower affinity to amyloid-beta (Abeta) and displays impaired blood-brain barrier transport, promoting neurotoxic oligomer accumulation, tau neurofibrillary tangles, and cerebrovascular amyloid angiopathy (CAA).',
        'prescribed_medicines': [
            {
                'name': 'Lecanemab (Leqembi) / Donanemab',
                'class': 'Anti-Amyloid-Beta Monoclonal Antibody',
                'dosage': '10 mg/kg IV infusion every 2 weeks (requires serial brain MRI monitoring)',
                'indication': 'Mild cognitive impairment (MCI) or mild dementia due to Alzheimer disease with confirmed amyloid pathology.',
                'mechanism': 'Selectively binds soluble Abeta protofibrils and clears cerebral parenchymal amyloid plaques.'
            },
            {
                'name': 'Donepezil / Memantine',
                'class': 'Cholinesterase Inhibitor / NMDA Receptor Antagonist',
                'dosage': 'Donepezil 5-10 mg daily at bedtime; Memantine 10 mg BID',
                'indication': 'Symptomatic management of cognitive and functional decline in diagnosed Alzheimer disease.',
                'mechanism': 'Augments central cholinergic neurotransmission and dampens pathological glutamate excitotoxicity.'
            }
        ],
        'precautions': [
            'CRITICAL ARIA MONITORING: APOE e4 carriers have significantly elevated rates of Amyloid-Related Imaging Abnormalities with edema (ARIA-E) and microhemorrhages (ARIA-H) during monoclonal antibody therapy; baseline and frequent serial brain MRI is mandatory.',
            'Cardiovascular health control: strict blood pressure management (< 120/80 mmHg) and lipid-lowering therapy.',
            'Adopt the MIND (Mediterranean-DASH Intervention for Neurodegenerative Delay) dietary pattern.',
            'Regular aerobic exercise (minimum 150 min/week) and structured cognitive reserve engagement.',
            'Treat obstructive sleep apnea aggressively; ensure 7-8 hours of restorative sleep to facilitate glymphatic brain clearance.'
        ]
    }
}


# ========================================================================= #
#                         PRE-LOADED CLINICAL REPORTS                       #
# ========================================================================= #
SAMPLE_CLINICAL_REPORTS = {
    'Sample 1: Oncology Panel - BRCA1 Pathogenic Mutation': {
        'patient_name': 'Eleanor Vance',
        'age': 38,
        'gender': 'Female',
        'sample_id': 'GEN-ONC-2026-8812',
        'ordering_physician': 'Dr. Marcus Holloway, MD (Surgical Oncology)',
        'indication': 'Family history of early-onset bilateral breast and ovarian adenocarcinoma.',
        'test_method': 'Next-Generation Sequencing (Targeted 84-Gene Hereditary Cancer Panel, 250x coverage)',
        'detected_gene': 'BRCA1',
        'variant_id': 'BRCA1:c.5266dupC',
        'chrom': '17',
        'pos': 43057062,
        'ref': 'T',
        'alt': 'TG',
        'consequence': 'frameshift_variant',
        'cadd_phred': 34.0,
        'sift_score': 0.00,
        'polyphen_score': 0.99,
        'phylop_score': 7.82,
        'gnomad_af': 0.00004,
        'clinical_significance': 'Not provided',
        'raw_text': """GENOMIC PATHOLOGY & PRECISION MEDICINE LABORATORY
CLINICAL MOLECULAR GENETICS REPORT

PATIENT INFORMATION:
Name: Eleanor Vance                     DOB: 14-MAY-1988 (Age: 38)
Gender: Female                          Specimen ID: GEN-ONC-2026-8812
Collection Date: 12-NOV-2026            Referring MD: Dr. Marcus Holloway, MD
Indication: Strong family history of premenopausal breast cancer (mother at 41, sister at 36).

TEST METHODOLOGY:
Targeted genomic enrichment and high-throughput sequencing of 84 hereditary cancer susceptibility genes 
utilizing Illumina NovaSeq platform (mean read depth 350x). Variant calling mapped against GRCh38.p14.

PRIMARY GENOMIC FINDING:
Gene: BRCA1
Chromosome: 17:43057062
REF: G | ALT: GG
Consequence: frameshift_variant
Variant Description: c.5266dupC (p.Gln1756Profs*74) - Founder insertion mutation in exon 20.
Zygosity: Heterozygous
Clinical significance: Not provided by this synthetic sample
gnomAD AF: 0.00004
Deleteriousness Metric: CADD Phred 34.0 (Top 0.05% deleterious in human genome)
SIFT Prediction: 0.00 (Damaging)
PolyPhen-2 Score: 0.99 (Probably Damaging)
PhyloP Evolutionary Score: 7.82 (High Conservation)

INTERPRETATION:
The heterozygous insertion c.5266dupC in the BRCA1 gene introduces a premature termination codon 74 
amino acids downstream, resulting in nonsense-mediated mRNA decay and total loss of the C-terminal 
BRCT homologous recombination repair domain. This synthetic sample is not a clinical classification. Verify any real result against the testing laboratory and current clinical sources.
"""
    },
    'Sample 2: Cancer Predisposition - TP53 Li-Fraumeni Variant': {
        'patient_name': 'Julian Reynolds',
        'age': 29,
        'gender': 'Male',
        'sample_id': 'GEN-P53-2026-4401',
        'ordering_physician': 'Dr. Samantha Bennett, MD (Clinical Genetics)',
        'indication': 'Personal history of osteosarcoma at age 14; mother diagnosed with premenopausal breast cancer.',
        'test_method': 'Targeted High-Depth Whole Exome Sequencing (WES)',
        'detected_gene': 'TP53',
        'variant_id': 'TP53:c.818G>A (p.R273H)',
        'chrom': '17',
        'pos': 7673802,
        'ref': 'G',
        'alt': 'A',
        'consequence': 'missense_variant',
        'cadd_phred': 32.5,
        'sift_score': 0.00,
        'polyphen_score': 0.98,
        'phylop_score': 8.95,
        'gnomad_af': 0.000008,
        'clinical_significance': 'Pathogenic',
        'raw_text': """PRECISION GENOMIC DIAGNOSTICS INSTITUTE
GERMLINE MOLECULAR GENETICS REPORT

PATIENT: Julian Reynolds                DOB: 02-AUG-1997 (Age: 29)
Specimen ID: GEN-P53-2026-4401          Sex: Male
Ordering Physician: Dr. Samantha Bennett, MD
Clinical History: Personal history of adolescent osteosarcoma; maternal lineage cancer clustering.

GENETIC FINDINGS:
Gene: TP53
Transcript: NM_000546.6
Variant: c.818G>A (p.Arg273His)
Chromosome: 17:7673802
REF: G | ALT: A
Consequence: missense_variant
Classification: PATHOGENIC (Li-Fraumeni Syndrome)
gnomAD AF: 0.000008
CADD Phred: 32.5 | SIFT: 0.00 | PolyPhen-2: 0.98 | PhyloP: 8.95

CLINICAL IMPLICATION:
The p.R273H missense substitution disrupts the DNA-contact binding surface of p53, completely abrogating
transcriptional activation of downstream p21 and apoptotic targets. Confirms Li-Fraumeni Syndrome diagnosis.
Ionizing radiation therapy and unnecessary radiographic imaging must be avoided.
"""
    },
    'Sample 3: Pediatric Pulmonology - CFTR F508del Cystic Fibrosis': {
        'patient_name': 'Liam O\'Connor',
        'age': 6,
        'gender': 'Male',
        'sample_id': 'GEN-CF-2026-9021',
        'ordering_physician': 'Dr. Rachel Chen, MD (Pediatric Pulmonology)',
        'indication': 'Recurrent pseudomonas bronchopneumonia, bronchiectasis, failure to thrive.',
        'test_method': 'Full CFTR Gene Sanger Sequencing & Deletion/Duplication MLPA',
        'detected_gene': 'CFTR',
        'variant_id': 'CFTR:c.1521_1523delCTT',
        'chrom': '7',
        'pos': 117559590,
        'ref': 'ATCT',
        'alt': 'A',
        'consequence': 'inframe_deletion',
        'cadd_phred': 28.6,
        'sift_score': 0.01,
        'polyphen_score': 0.92,
        'phylop_score': 6.84,
        'gnomad_af': 0.0125,
        'clinical_significance': 'Pathogenic',
        'raw_text': """NATIONAL GENOMICS CENTER FOR RARE DISEASES
CYSTIC FIBROSIS GENETIC SCREENING REPORT

Patient: Liam O'Connor                  DOB: 10-JAN-2020 (Age: 6)
Specimen ID: GEN-CF-2026-9021           Sex: Male
Physician: Dr. Rachel Chen, MD (Pediatric Pulmonology)
Sweat Chloride Test: 94 mmol/L (Severely Elevated, Positive > 60 mmol/L)

GENETIC RESULTS:
Gene: CFTR
Variant: c.1521_1523delCTT (p.Phe508del)
Genomic Coordinate: chr7:117559590
REF: ATCT | ALT: A
Consequence: inframe_deletion
Zygosity: Homozygous
Classification: PATHOGENIC (Classic Cystic Fibrosis with Pancreatic Insufficiency)
gnomAD AF: 0.0125
CADD Score: 28.6 | SIFT: 0.01 | PolyPhen: 0.92 | PhyloP: 6.84

DIAGNOSIS:
Homozygous in-frame deletion of phenylalanine at residue 508 results in misfolding of CFTR inside the 
endoplasmic reticulum and failure of channel trafficking to the apical epithelial membrane.
Patient is an optimal candidate for triple-combination CFTR modulator therapy (Trikafta).
"""
    },
    'Sample 4: Cardiovascular Genomics - LDLR Familial Hypercholesterolemia': {
        'patient_name': 'David K. Miller',
        'age': 45,
        'gender': 'Male',
        'sample_id': 'GEN-CARD-2026-3190',
        'ordering_physician': 'Dr. Robert Thorne, MD, FACC (Preventive Cardiology)',
        'indication': 'Refractory LDL-C of 285 mg/dL; bilateral Achilles tendon xanthomas; family history of premature MI.',
        'test_method': 'Targeted Dyslipidemia & FH Panel (LDLR, APOB, PCSK9, LDLRAP1)',
        'detected_gene': 'LDLR',
        'variant_id': 'LDLR:c.662A>G (p.D221G)',
        'chrom': '19',
        'pos': 11107412,
        'ref': 'A',
        'alt': 'G',
        'consequence': 'missense_variant',
        'cadd_phred': 29.8,
        'sift_score': 0.00,
        'polyphen_score': 0.97,
        'phylop_score': 7.15,
        'gnomad_af': 0.00002,
        'clinical_significance': 'Pathogenic',
        'raw_text': """CARDIOVASCULAR GENETICS INSTITUTE
FAMILIAL HYPERCHOLESTEROLEMIA REPORT

Patient: David K. Miller                DOB: 22-MAR-1981 (Age: 45)
Specimen: GEN-CARD-2026-3190            Sex: Male
Cardiologist: Dr. Robert Thorne, MD
Baseline Fasting Lipid Panel: Total Cholesterol 378 mg/dL, LDL-C 285 mg/dL, HDL-C 42 mg/dL

VARIANT IDENTIFIED:
Gene: LDLR
Transcript: NM_000527.5
Variant: c.662A>G (p.Asp221Gly)
Location: chr19:11107412
REF: A | ALT: G
Consequence: missense_variant
Classification: PATHOGENIC (Heterozygous Familial Hypercholesterolemia)
gnomAD AF: 0.00002
CADD Phred: 29.8 | SIFT: 0.00 | PolyPhen: 0.97 | PhyloP: 7.15

INTERPRETATION:
Disrupts ligand-binding repeat 5 of the low-density lipoprotein receptor, severely impairing ApoB-100 binding
and clearance of plasma LDL particles. Patient qualifies for intensive statin + ezetimibe + PCSK9 inhibitor triple therapy.
"""
    },
    'Sample 5: Hematology Genetic Analysis - HBB Sickle Beta-Thalassemia': {
        'patient_name': 'Aaliyah Washington',
        'age': 19,
        'gender': 'Female',
        'sample_id': 'GEN-HEM-2026-7241',
        'ordering_physician': 'Dr. Karen Evans, MD (Hematology)',
        'indication': 'Severe chronic hemolytic anemia; recurrent vaso-occlusive dactylitis and acute chest episodes.',
        'test_method': 'Hemoglobinopathy NGS Panel with Copy Number Variant MLPA',
        'detected_gene': 'HBB',
        'variant_id': 'HBB:c.20A>T (p.E7V)',
        'chrom': '11',
        'pos': 5227002,
        'ref': 'A',
        'alt': 'T',
        'consequence': 'missense_variant',
        'cadd_phred': 26.4,
        'sift_score': 0.02,
        'polyphen_score': 0.88,
        'phylop_score': 6.22,
        'gnomad_af': 0.021,
        'clinical_significance': 'Pathogenic',
        'raw_text': """ACADEMIC HEMATOLOGY GENETICS CENTER
HEMOGLOBINOPATHY MOLECULAR REPORT

Patient: Aaliyah Washington             DOB: 18-SEP-2007 (Age: 19)
Specimen ID: GEN-HEM-2026-7241          Sex: Female
Referring MD: Dr. Karen Evans, MD
Hemoglobin Electrophoresis: HbS 82%, HbF 14%, HbA2 4%, HbA 0%

GENOMIC VARIANT:
Gene: HBB
Variant: c.20A>T (p.Glu7Val, historically designated Glu6Val) - Sickle Cell Mutation
Chromosome: 11:5227002
REF: A | ALT: T
Consequence: missense_variant
Zygosity: Homozygous
Classification: PATHOGENIC (Sickle Cell Anemia / HbSS)
gnomAD AF: 0.021
CADD Score: 26.4 | SIFT: 0.02 | PolyPhen-2: 0.88 | PhyloP: 6.22

CLINICAL ACTION:
Converts hydrophilic glutamic acid to hydrophobic valine on beta-globin surface, leading to pathological 
polymerization upon deoxygenation. Recommend immediate initiation of Hydroxyurea with consideration of Voxelotor.
"""
    },
    'Sample 6: Executive Health Screen - BRCA1 Benign Polymorphism': {
        'patient_name': 'Claire Sterling',
        'age': 52,
        'gender': 'Female',
        'sample_id': 'GEN-SCR-2026-1052',
        'ordering_physician': 'Dr. Patricia Hayes, MD (Internal Medicine)',
        'indication': 'Proactive asymptomatic whole exome health screening.',
        'test_method': 'Clinical Whole Exome Sequencing with ACMG Secondary Findings v3.2',
        'detected_gene': 'BRCA1',
        'variant_id': 'BRCA1:c.4837A>G (p.S1613G)',
        'chrom': '17',
        'pos': 43071077,
        'ref': 'A',
        'alt': 'G',
        'consequence': 'missense_variant',
        'cadd_phred': 6.2,
        'sift_score': 0.85,
        'polyphen_score': 0.04,
        'phylop_score': -0.15,
        'gnomad_af': 0.325,
        'clinical_significance': 'Benign',
        'raw_text': """PREVENTIVE GENOMIC HEALTHCARE
ACMG SECONDARY FINDINGS REPORT

Patient: Claire Sterling                DOB: 05-DEC-1974 (Age: 52)
Specimen ID: GEN-SCR-2026-1052          Sex: Female
Ordering MD: Dr. Patricia Hayes, MD
Clinical Indication: Proactive asymptomatic wellness genomic checkup.

DETECTED VARIANT:
Gene: BRCA1
Variant: c.4837A>G (p.Ser1613Gly)
Chromosome: 17:43071077
REF: A | ALT: G
Consequence: missense_variant
Zygosity: Heterozygous
Classification: BENIGN (Common Polymorphism)
gnomAD AF: 0.325 (32.5% across global populations)
CADD Score: 6.2 (Non-damaging) | SIFT: 0.85 (Tolerated) | PolyPhen: 0.04 (Benign) | PhyloP: -0.15

CLINICAL IMPLICATION:
This variant is a common, neutral, non-pathogenic human sequence polymorphism. It does NOT confer 
elevated risk for breast or ovarian cancer. No special pharmacological intervention or heightened surgical 
surveillance is required beyond standard population cancer screening guidelines.
"""
    }
}


# ========================================================================= #
#                      DOCUMENT & PDF PARSING FUNCTIONS                     #
# ========================================================================= #
def extract_text_from_upload(uploaded_file) -> str:
    """Extract plain text from uploaded file buffer (supports PDF, TXT, CSV, JSON)."""
    if uploaded_file is None:
        return ""

    file_name = uploaded_file.name.lower()

    # 1. PDF Documents
    if file_name.endswith('.pdf'):
        if PYPDF_AVAILABLE:
            try:
                reader = pypdf.PdfReader(uploaded_file)
                extracted_pages = []
                for i, page in enumerate(reader.pages):
                    t = page.extract_text()
                    if t:
                        extracted_pages.append(t)
                return "\n\n".join(extracted_pages)
            except Exception as e:
                return f"[Error parsing PDF: {str(e)}]"
        else:
            return "[PDF parser pypdf not available]"

    # 2. Text or Markdown
    elif file_name.endswith(('.txt', '.md', '.log', '.vcf')):
        try:
            return uploaded_file.getvalue().decode('utf-8', errors='replace')
        except Exception:
            return str(uploaded_file.getvalue())

    # 3. CSV tabular variant files. Preserve columns as structured JSON so the
    # parser can map patient metadata and variant fields reliably.
    elif file_name.endswith('.csv'):
        try:
            df = pd.read_csv(uploaded_file)
            return "CSV_TABLE_JSON:" + df.to_json(orient="records")
        except Exception as e:
            return f"[Error reading CSV: {str(e)}]"

    # 4. JSON records
    elif file_name.endswith('.json'):
        try:
            data = json.loads(uploaded_file.getvalue().decode('utf-8'))
            return json.dumps(data, indent=2)
        except Exception as e:
            return f"[Error reading JSON: {str(e)}]"

    # Default fallback
    try:
        return uploaded_file.getvalue().decode('utf-8', errors='ignore')
    except Exception:
        return ""


def _empty_report_data() -> dict:
    """Return explicit missing values; never invent patient or variant data."""
    return {
        'patient_name': 'Not Available', 'age': None, 'gender': 'Not Available',
        'sample_id': 'Not Available', 'detected_gene': None, 'variant_id': None,
        'chrom': None, 'pos': None, 'ref': None, 'alt': None,
        'consequence': None, 'cadd_phred': None, 'sift_score': None,
        'polyphen_score': None, 'phylop_score': None, 'gnomad_af': None,
        'extracted_significance': None, 'variant_count': 0,
        'source_format': 'text'
    }


def _clean_column_map(record: dict) -> dict:
    """Normalize common CSV/VCF/ClinVar column aliases to internal field names."""
    aliases = {
        'patient_name': ['patient_name', 'patient', 'name', 'patient name'],
        'sample_id': ['sample_id', 'specimen_id', 'specimen', 'case_id', 'sample', 'accession'],
        'age': ['age', 'patient_age'],
        'gender': ['gender', 'sex'],
        'detected_gene': ['symbol', 'gene', 'gene_symbol', 'detected_gene', 'locus'],
        'chrom': ['chrom', 'chromosome', 'chr'],
        'pos': ['pos', 'position', 'start'],
        'ref': ['ref', 'reference', 'reference_allele'],
        'alt': ['alt', 'alternate', 'alternate_allele'],
        'consequence': ['consequence', 'variant_consequence', 'annotation'],
        'cadd_phred': ['cadd_phred', 'cadd', 'cadd_score', 'cadd_phred_score'],
        'sift_score': ['sift_score', 'sift'],
        'polyphen_score': ['polyphen_score', 'polyphen', 'polyphen2'],
        'phylop_score': ['phylop_score', 'phylop'],
        'gnomad_af': ['gnomad_af', 'gnomad_af_popmax', 'af', 'allele_frequency', 'af_exac', 'af_exome'],
        'extracted_significance': ['clinical_significance', 'clnsig', 'classification', 'significance']
    }
    normalized = {str(k).strip().lower(): v for k, v in record.items()}
    out = {}
    for target, names in aliases.items():
        for name in names:
            if name in normalized and pd.notna(normalized[name]) and str(normalized[name]).strip() not in ('', 'nan', 'None'):
                out[target] = normalized[name]
                break
    return out


def _normalize_variant_record(record: dict) -> dict:
    """Map one source row to the model schema without inventing annotations."""
    data = _empty_report_data()
    data.update(_clean_column_map(record))
    for key in ('age', 'pos'):
        if data.get(key) is not None:
            try:
                data[key] = int(float(data[key]))
            except (TypeError, ValueError):
                data[key] = None
    for key in ('cadd_phred', 'sift_score', 'polyphen_score', 'phylop_score', 'gnomad_af'):
        if data.get(key) is not None:
            try:
                data[key] = float(data[key])
            except (TypeError, ValueError):
                data[key] = None
    if data.get('detected_gene'):
        data['detected_gene'] = str(data['detected_gene']).strip().upper()
    if data.get('chrom') is not None:
        data['chrom'] = str(data['chrom']).replace('chr', '').strip()
    if data.get('consequence') is not None:
        data['consequence'] = str(data['consequence']).strip().lower()
    if data.get('ref') is not None:
        data['ref'] = str(data['ref']).strip().upper()
    if data.get('alt') is not None:
        data['alt'] = str(data['alt']).strip().upper()
    if data.get('detected_gene') and data.get('pos') is not None and data.get('ref') and data.get('alt'):
        data['variant_id'] = (
            f"{data['detected_gene']}:chr{data.get('chrom', '?')}:"
            f"{data['pos']}:{data['ref']}>{data['alt']}"
        )
    elif data.get('chrom') is not None and data.get('pos') is not None and data.get('ref') and data.get('alt'):
        data['variant_id'] = f"chr{data['chrom']}:{data['pos']}:{data['ref']}>{data['alt']}"
    return data


def _parse_structured_records(records: list) -> dict:
    if not records:
        raise ValueError('The uploaded CSV/JSON report contains no data rows.')
    if not all(isinstance(row, dict) for row in records):
        raise ValueError('Structured report rows must be JSON objects / CSV records.')

    variants = [_normalize_variant_record(row) for row in records]
    report = _empty_report_data()
    report['source_format'] = 'structured'
    report['variant_count'] = len(variants)
    report['variants'] = variants

    # Patient-level fields are read from the first row that supplies them.
    for field in ('patient_name', 'sample_id', 'age', 'gender'):
        for row in variants:
            value = row.get(field)
            if value not in (None, '', 'Not Available'):
                report[field] = value
                break
    first_variant = variants[0]
    for field in ('detected_gene', 'variant_id', 'chrom', 'pos', 'ref', 'alt', 'consequence',
                  'cadd_phred', 'sift_score', 'polyphen_score', 'phylop_score',
                  'gnomad_af', 'extracted_significance'):
        report[field] = first_variant.get(field)
    return report


def parse_clinical_report_text(report_text: str) -> dict:
    """Parse structured CSV/JSON data or unstructured report text.

    Missing patient/variant annotations remain missing. No default gene, predictor
    scores, coordinates, or pathogenicity labels are fabricated.
    """
    if not report_text or not report_text.strip():
        raise ValueError('The uploaded report is empty or could not be read.')

    if report_text.startswith('CSV_TABLE_JSON:'):
        try:
            records = json.loads(report_text[len('CSV_TABLE_JSON:'):])
            return _parse_structured_records(records)
        except (json.JSONDecodeError, TypeError) as exc:
            raise ValueError(f'Could not parse structured CSV data: {exc}') from exc

    # Also accept raw JSON records.
    if report_text.lstrip().startswith(('[', '{')):
        try:
            obj = json.loads(report_text)
            records = obj if isinstance(obj, list) else [obj]
            if records and isinstance(records[0], dict):
                return _parse_structured_records(records)
        except json.JSONDecodeError:
            pass

    data = _empty_report_data()
    data['source_format'] = 'text'

    m_name = re.search(r'(?:Patient(?:\s+Name)?|Name):\s*([A-Za-z][A-Za-z\s.\'-]*?)(?=\s{2,}|DOB|Sex|Gender|Age|\n|$)', report_text, re.IGNORECASE)
    if m_name: data['patient_name'] = m_name.group(1).strip()
    m_spec = re.search(r'(?:Specimen(?:\s+ID)?|Sample(?:\s+ID)?|Accession(?:\s+#)?|Case\s+ID):\s*([A-Za-z0-9_\-]+)', report_text, re.IGNORECASE)
    if m_spec: data['sample_id'] = m_spec.group(1).strip()
    m_age = re.search(r'(?:Age:?\s*(\d{1,3})|(\d{1,3})\s*(?:years|yo|y\.o\.))', report_text, re.IGNORECASE)
    if m_age: data['age'] = int(m_age.group(1) or m_age.group(2))
    m_sex = re.search(r'(?:Gender|Sex):\s*(Female|Male|F|M)', report_text, re.IGNORECASE)
    if m_sex: data['gender'] = 'Female' if m_sex.group(1).upper().startswith('F') else 'Male'

    # Prefer an explicit gene field; otherwise detect a known symbol only when present.
    m_gene = re.search(r'(?:Gene|Locus):\s*([A-Z0-9]{2,15})', report_text, re.IGNORECASE)
    if m_gene: data['detected_gene'] = m_gene.group(1).upper()
    else:
        for gene in CLINICAL_KNOWLEDGE_BASE:
            if re.search(r'\b' + re.escape(gene) + r'\b', report_text, re.IGNORECASE):
                data['detected_gene'] = gene
                break

    m_var = re.search(r'\b(c\.[A-Za-z0-9_>*+-]+(?:\s*\([^\)]+\))?)', report_text)
    if m_var: data['variant_id'] = f"{data['detected_gene'] or 'GENE'}:{m_var.group(1).strip()}"
    m_coord = re.search(r'(?:chr(?:omosome)?\s*)?([0-9]{1,2}|X|Y):([0-9,]+)', report_text, re.IGNORECASE)
    if m_coord: data['chrom'], data['pos'] = m_coord.group(1).upper(), int(m_coord.group(2).replace(',', ''))
    for key, pattern in {
        'cadd_phred': r'CADD(?:\s+Phred)?(?:\s+Score)?[:\s]+(\d+(?:\.\d+)?)',
        'sift_score': r'SIFT(?:\s+(?:Score|Prediction))?[:\s]+(\d+(?:\.\d+)?)',
        'polyphen_score': r'PolyPhen(?:-2)?(?:\s+(?:Score|Prediction))?[:\s]+(\d+(?:\.\d+)?)',
        'phylop_score': r'PhyloP(?:\s+(?:Evolutionary\s+)?Score)?[:\s]+([+\-]?\d+(?:\.\d+)?)',
        'gnomad_af': r'(?:gnomAD(?:\s+AF)?|Allele\s+Freq(?:uency)?):\s*(\d+(?:\.\d+)?(?:[eE][+\-]?\d+)?)'
    }.items():
        match = re.search(pattern, report_text, re.IGNORECASE)
        if match: data[key] = float(match.group(1))
    m_con = re.search(r'(?:Consequence|Variant\s+Effect):\s*([A-Za-z_]+)', report_text, re.IGNORECASE)
    if m_con: data['consequence'] = m_con.group(1).lower()
    m_sig = re.search(r'(?:Clinical\s+Significance|Classification):\s*([A-Za-z /_-]+)', report_text, re.IGNORECASE)
    if m_sig: data['extracted_significance'] = m_sig.group(1).strip()
    m_refalt = re.search(r'\bREF[:=]\s*([ACGT]+).*?ALT[:=]\s*([ACGT]+)', report_text, re.IGNORECASE | re.DOTALL)
    if m_refalt: data['ref'], data['alt'] = m_refalt.group(1).upper(), m_refalt.group(2).upper()
    data['variants'] = [dict(data)]
    return data


# ========================================================================= #
#                   CLINICAL EVALUATION & RISK SYNTHESIZER                  #
# ========================================================================= #
def summarize_clinvar_assertions(assertions: list, limit: int = 5) -> dict:
    """Summarize assertion counts and select a few higher-review examples."""
    counts = {}
    for assertion in assertions or []:
        significance = str(assertion.get("clinical_significance") or "Not provided")
        counts[significance] = counts.get(significance, 0) + 1

    def rank(assertion):
        status = str(assertion.get("review_status") or "").lower()
        if "practice guideline" in status:
            return 4
        if "expert panel" in status:
            return 3
        if "criteria provided" in status:
            return 2
        return 1

    highlights, seen = [], set()
    for assertion in sorted(assertions or [], key=rank, reverse=True):
        key = (
            str(assertion.get("clinical_significance") or "").lower(),
            str(assertion.get("review_status") or "").lower(),
            tuple(assertion.get("conditions") or []),
        )
        if key not in seen:
            seen.add(key)
            highlights.append(assertion)
            if len(highlights) >= limit:
                break
    return {"total": len(assertions or []), "classification_counts": counts, "highlights": highlights}


def get_clinical_followup_guidance(gene: str, clinvar_lookup: dict) -> dict | None:
    """Return cited BRCA1 guidance only for exact, unconflicted P/LP ClinVar matches."""
    if str(gene or "").strip().upper() != "BRCA1":
        return None
    records = (clinvar_lookup or {}).get("records") or []
    if not clinvar_lookup or not clinvar_lookup.get("found") or not records:
        return None
    classifications = [
        str(record.get("clinical_significance") or "").strip().lower()
        for record in records
    ]
    accepted = {"pathogenic", "likely pathogenic", "pathogenic/likely pathogenic",
                "pathogenic / likely pathogenic"}
    if not classifications or any(value not in accepted for value in classifications):
        return None
    return {
        "scope": (
            "General U.S. guideline topics for people with a clinically confirmed, "
            "germline pathogenic/likely pathogenic BRCA1 variant. Apply only after "
            "review by a genetics/oncology care team; prior cancer, surgery, age, "
            "sex/anatomy, family history, and reproductive plans change the plan."
        ),
        "items": [
            "If breast tissue is present and the person has not had breast cancer: discuss annual breast MRI from age 25; from ages 30 to 75, annual MRI plus mammography is generally recommended. A clinician should individualize timing for personal and family history.",
            "If the person has ovaries/fallopian tubes and has completed childbearing: discuss risk-reducing removal of both tubes and ovaries (RRSO), generally around ages 35 to 40 for BRCA1. This is elective surgery with fertility and early-menopause effects to weigh with specialists.",
            "Do not rely on routine CA-125 blood tests or transvaginal ultrasound as an effective substitute for risk-reducing care; ovarian screening has important limitations.",
            "Risk-reducing mastectomy is an option to discuss based on personal risk, history, and preference; it is not an automatic requirement.",
            "Ask a genetic counselor about targeted testing for adult blood relatives and reproductive/family planning options.",
        ],
        "sources": [
            ("NCI BRCA1/2 cancer risks and management", "https://www.cancer.gov/publications/pdq/information-summaries/genetics/brca-genes-hp-pdq"),
            ("NCI surgery to reduce breast cancer risk", "https://www.cancer.gov/types/breast/causes-risk-factors/prevention/preventive-breast-surgery"),
            ("NCI BRCA gene changes and testing", "https://www.cancer.gov/about-cancer/causes-prevention/genetics/brca-fact-sheet"),
        ],
    }


def describe_variant_type(variant: dict) -> str:
    """Describe the supplied molecular consequence or infer a basic allele type."""
    consequence = str(variant.get("consequence") or "").strip().lower()
    labels = {
        "missense_variant": "Missense variant",
        "synonymous_variant": "Synonymous variant",
        "stop_gained": "Stop-gained (nonsense) variant",
        "frameshift_variant": "Frameshift variant",
        "splice_donor_variant": "Splice donor variant",
        "splice_acceptor_variant": "Splice acceptor variant",
        "inframe_insertion": "In-frame insertion",
        "inframe_deletion": "In-frame deletion",
        "intron_variant": "Intronic variant",
        "start_lost": "Start-loss variant",
        "stop_lost": "Stop-loss variant",
        "upstream_gene_variant": "Upstream gene variant",
        "downstream_gene_variant": "Downstream gene variant",
    }
    if consequence:
        return labels.get(consequence, consequence.replace("_", " ").capitalize())

    ref = str(variant.get("ref") or "").strip().upper()
    alt = str(variant.get("alt") or "").strip().upper()
    if not ref or not alt:
        return "Not available from supplied report"
    if len(ref) == len(alt) == 1:
        return "Single-nucleotide substitution"
    if len(ref) == len(alt):
        return "Multi-nucleotide substitution"
    if len(alt) > len(ref):
        return "Insertion / insertion-containing allele"
    if len(ref) > len(alt):
        return "Deletion / deletion-containing allele"
    return "Complex variant"


def evaluate_clinical_report(report_data: dict, system: dict) -> dict:
    """
    Executes hybrid Quantum-Classical evaluation on the parsed variant data,
    combining VQC, QSVM, and Random Forest scores, and attaches clinical recommendations.
    """
    pipeline = system['pipeline']
    q_engine = system['q_engine']
    c_engine = system['c_engine']

    # Require actual annotations used by the trained feature pipeline. Do not
    # silently replace missing patient-report values with synthetic defaults.
    required = ['cadd_phred', 'sift_score', 'polyphen_score', 'phylop_score', 'gnomad_af', 'consequence', 'ref', 'alt']
    missing = [key for key in required if report_data.get(key) is None or report_data.get(key) == '']
    if missing:
        labels = ', '.join(missing)
        raise ValueError(
            f"Prediction not run: the report is missing required model annotations ({labels}). "
            "Add verified annotations or use a report that contains these fields."
        )
    # Normalize AF/consequence keys expected by GenomicFeaturePipeline.
    model_input = dict(report_data)
    model_input['gnomad_af'] = float(model_input['gnomad_af'])
    model_input['consequence'] = str(model_input['consequence']).lower()
    x_class, x_quant = pipeline.transform_single(model_input)

    # Calculate model probabilities
    vqc_prob = float(q_engine.predict_vqc_proba(x_quant)[0, 1])
    qsvm_prob = float(q_engine.predict_qsvm_proba(x_quant)[0, 1])
    rf_prob = float(c_engine.predict_proba('Random Forest', x_class)[0, 1])
    svm_rbf_prob = float(c_engine.predict_proba('Support Vector Machine (RBF)', x_class)[0, 1])

    # Consensus Harmfulness Percentage (Weighted ensemble: 40% QSVM + 30% RF + 20% VQC + 10% RBF)
    consensus_score = (0.40 * qsvm_prob) + (0.30 * rf_prob) + (0.20 * vqc_prob) + (0.10 * svm_rbf_prob)
    harmfulness_pct = consensus_score * 100.0

    # Risk Tier Classification
    if consensus_score >= 0.70:
        severity_tier = 'HIGHER EXPERIMENTAL MODEL SCORE'
        severity_color = '#ef4444' # Red
        badge_class = 'badge-danger'
        clinical_verdict = 'Disease-Associated / Deleterious Pathogenic Mutation'
    elif consensus_score >= 0.40:
        severity_tier = 'INTERMEDIATE EXPERIMENTAL MODEL SCORE'
        severity_color = '#f59e0b' # Amber
        badge_class = 'badge-warning'
        clinical_verdict = 'Variant of Uncertain Clinical Significance (Borderline)'
    else:
        severity_tier = 'LOWER EXPERIMENTAL MODEL SCORE'
        severity_color = '#10b981' # Green
        badge_class = 'badge-success'
        clinical_verdict = 'Benign Polymorphism / Non-Pathogenic Sequence Variant'

    # Lookup Knowledge Base
    gene_key = (report_data.get('detected_gene') or 'UNKNOWN').upper()
    knowledge = CLINICAL_KNOWLEDGE_BASE.get(gene_key, None)

    # Unknown genes intentionally have no inferred disease profile.

    return {
        'report_data': report_data,
        'vqc_score': vqc_prob,
        'qsvm_score': qsvm_prob,
        'rf_score': rf_prob,
        'svm_rbf_score': svm_rbf_prob,
        'consensus_score': consensus_score,
        'harmfulness_pct': harmfulness_pct,
        'severity_tier': severity_tier,
        'severity_color': severity_color,
        'clinical_verdict': 'Experimental model output only; not a clinical diagnosis or ACMG classification.',
        'score_type': 'experimental_model_score',
        'knowledge': knowledge
    }


def evaluate_clinical_report_batch(report_data: dict, system: dict) -> dict:
    """Evaluate each variant independently and create a descriptive patient summary.

    A patient-level average probability is deliberately not calculated: variant
    model scores are not calibrated clinical probabilities and cannot be combined
    into an individual's disease risk.
    """
    variants = report_data.get('variants') or [report_data]
    results = []
    for index, variant in enumerate(variants, start=1):
        item = dict(variant)
        if not item.get('variant_id'):
            chrom, pos, ref, alt = (item.get(k) for k in ('chrom', 'pos', 'ref', 'alt'))
            if all(v not in (None, '') for v in (chrom, pos, ref, alt)):
                item['variant_id'] = f"chr{chrom}:{pos}:{ref}>{alt}"
        try:
            evaluated = evaluate_clinical_report(item, system)
            evaluated['evaluation_status'] = 'Evaluated'
            evaluated['evaluation_message'] = 'Experimental model score generated from supplied annotations.'
        except (ValueError, KeyError, TypeError, AttributeError) as exc:
            evaluated = {
                'report_data': item,
                'evaluation_status': 'Not evaluated',
                'evaluation_message': str(exc),
                'knowledge': CLINICAL_KNOWLEDGE_BASE.get((item.get('detected_gene') or '').upper())
            }
        evaluated['variant_number'] = index
        evaluated['variant_id'] = item.get('variant_id') or 'Variant details incomplete'
        evaluated['gene'] = item.get('detected_gene') or 'Not available'
        evaluated['extracted_significance'] = item.get('extracted_significance')
        results.append(evaluated)

    scored = [r for r in results if r['evaluation_status'] == 'Evaluated']
    unscored = len(results) - len(scored)
    patient_summary = {
        'total_variants': len(results),
        'evaluated_variants': len(scored),
        'not_evaluated_variants': unscored,
        'genes': sorted({str(r['gene']) for r in results if r['gene'] != 'Not available'}),
        'mean_experimental_score': (
            float(np.mean([r['harmfulness_pct'] for r in scored])) if scored else None
        ),
        'score_note': 'Descriptive mean across evaluated variants only; not a patient disease-risk probability.'
    }
    return {'report_data': report_data, 'variants': results, 'patient_summary': patient_summary}


def generate_printable_html_batch_report(batch_result: dict) -> str:
    """Create a downloadable report with one section per variant and a patient summary."""
    from html import escape
    rd = batch_result['report_data']
    summary = batch_result['patient_summary']
    rows = []
    for item in batch_result['variants']:
        variant = item.get('report_data', {})
        gene = escape(str(item.get('gene', 'Not available')))
        variant_id = escape(str(item.get('variant_id', 'Not available')))
        consequence = escape(str(variant.get('consequence') or 'Not available'))
        variant_type = escape(describe_variant_type(variant))
        significance = escape(str(item.get('extracted_significance') or 'Not provided'))
        disease = (item.get('knowledge') or {}).get('disease_name')
        disease_text = escape(disease) if disease else 'No curated gene-level association available.'
        if item['evaluation_status'] == 'Evaluated':
            score_text = f"{item['harmfulness_pct']:.1f}% — experimental model score"
            status_text = escape(item['severity_tier'])
            model_details = (
                f"QSVM {item['qsvm_score']*100:.1f}% | VQC {item['vqc_score']*100:.1f}% | "
                f"Random Forest {item['rf_score']*100:.1f}%"
            )
        else:
            score_text = 'Not generated'
            status_text = 'Not evaluated — required annotations missing or model error'
            model_details = escape(item.get('evaluation_message', ''))
        clinvar = item.get("clinvar_lookup") or {}
        guidance = get_clinical_followup_guidance(item.get("gene"), clinvar)
        guidance_html = ""
        if guidance:
            items_html = "".join(f"<li>{escape(text)}</li>" for text in guidance["items"])
            sources_html = " ".join(
                f"<a href=\"{escape(url, quote=True)}\">{escape(title)}</a>"
                for title, url in guidance["sources"]
            )
            guidance_html = (
                f"<div class=\"guidance\"><b>BRCA1 guideline topics to discuss with a care team</b>"
                f"<p>{escape(guidance['scope'])}</p><ul>{items_html}</ul>"
                f"<p>Sources: {sources_html}</p></div>"
            )
        clinvar_html = ""
        if clinvar.get("found") and clinvar.get("records"):
            assertions = []
            for record in clinvar["records"]:
                conditions = ", ".join(record.get("conditions") or []) or "Not stated"
                url = escape(str(record.get("source_url") or "https://www.ncbi.nlm.nih.gov/clinvar/"), quote=True)
                assertion_summary = summarize_clinvar_assertions(record.get("assertions") or [])
                counts_text = "; ".join(
                    f"{escape(str(name))}: {count}"
                    for name, count in sorted(assertion_summary["classification_counts"].items())
                ) or "No submitted classifications provided"
                assertion_items = []
                for assertion in assertion_summary["highlights"]:
                    assertion_conditions = ", ".join(assertion.get("conditions") or []) or "Not stated"
                    assertion_items.append(
                        f"<li>{escape(str(assertion.get('clinical_significance', 'Not stated')))}; "
                        f"{escape(str(assertion.get('review_status', 'Not stated')))}; "
                        f"condition(s): {escape(assertion_conditions)}</li>"
                    )
                assertion_html = (
                    f"<p><b>Submitted assertions:</b> {assertion_summary['total']} ({counts_text}). "
                    "The aggregate classification may not represent every condition.</p>"
                    + (
                        "<details><summary>Selected submitted assertions</summary><ul>"
                        + "".join(assertion_items) + "</ul></details>"
                        if assertion_items else ""
                    )
                )
                assertions.append(
                    f"<li><b>ClinVar aggregate:</b> {escape(str(record.get('clinical_significance', 'Not stated')))}; "
                    f"<b>Review status:</b> {escape(str(record.get('review_status', 'Not stated')))}; "
                    f"<b>Condition(s):</b> {escape(conditions)}; "
                    f"<b>Accession:</b> {escape(str(record.get('vcv_accession', 'Not provided')))} "
                    f"(<a href=\"{url}\">NCBI ClinVar</a>){assertion_html}</li>"
                )
            clinvar_html = "<p><b>NCBI ClinVar assertions:</b></p><ul>" + "".join(assertions) + "</ul>"
        elif clinvar:
            clinvar_html = (
                f"<p><b>NCBI ClinVar lookup:</b> {escape(str(clinvar.get('status', 'Not performed')))}<br>"
                f"{escape(str(clinvar.get('note', '')))}</p>"
            )
        rows.append(f"""<section class="variant"><h2>Variant {item['variant_number']}: {gene}</h2>
        <p><b>Variant:</b> {variant_id}<br><b>Variant type:</b> {variant_type}<br><b>Consequence:</b> {consequence}<br>
        <b>Source clinical significance:</b> {significance}<br><b>Gene-level information:</b> {disease_text}</p>
        {clinvar_html}{guidance_html}
        <p><b>Evaluation:</b> {escape(status_text)}<br><b>Score:</b> {escape(score_text)}<br>{model_details}</p></section>""")
    mean_text = (f"{summary['mean_experimental_score']:.1f}% (descriptive mean only; not a clinical risk probability)"
                 if summary['mean_experimental_score'] is not None else 'Not available — no variants were evaluated.')
    return f"""<!doctype html><html><head><meta charset="utf-8"><title>Genomic Research Report</title>
    <style>body{{font:15px Arial,sans-serif;color:#1f2937;margin:32px;line-height:1.5}}h1{{color:#075985}}.notice{{padding:12px;background:#fff7ed;border:1px solid #c2410c}}
    .summary,.variant,.guidance{{border:1px solid #cbd5e1;border-radius:8px;padding:16px;margin:16px 0}}h2{{font-size:19px;color:#334155}}
    </style></head><body><div class="notice"><b>Research / educational output only.</b> Not clinically validated. Not a diagnosis, ACMG classification, treatment recommendation, or clinical risk estimate.</div>
    <h1>Quantum Disease Variant Detector — Research Report</h1>
    <div class="summary"><h2>Patient-level summary</h2><b>Patient:</b> {escape(str(rd.get('patient_name') or 'Not available'))}<br>
    <b>Specimen:</b> {escape(str(rd.get('sample_id') or 'Not available'))}<br>
    <b>Total variants:</b> {summary['total_variants']}<br><b>Individually evaluated:</b> {summary['evaluated_variants']}<br>
    <b>Not evaluated:</b> {summary['not_evaluated_variants']}<br><b>Mean experimental score:</b> {mean_text}</div>
    {''.join(rows)}
    <section class="summary"><h2>General follow-up and precautions</h2>
    <ul><li>Confirm the variant notation and genome assembly with the testing laboratory.</li>
    <li>Review the finding with a qualified genetics professional in the context of personal and family history.</li>
    <li>Do not start, stop, or change treatment or screening based only on this report.</li>
    <li>Use current condition-specific clinical guidance and the treating care team's advice for precautions.</li></ul>
    <p>This application does not estimate an individual's probability of developing disease. ClinVar classifications are variant-condition assertions, not patient-specific risk estimates.</p>
    <small>Gene-level associations are informational only. Variant-level clinical evidence must be independently verified using an authoritative clinical source.</small></section>
    </body></html>"""


# ========================================================================= #
#                   HTML PRINTABLE RESEARCH REPORT GENERATOR                #
# ========================================================================= #
def generate_printable_html_report(eval_summary: dict) -> str:
    """Generate an escaped, research-only single-variant HTML report."""
    from html import escape

    rd = eval_summary.get("report_data") or {}
    knowledge = eval_summary.get("knowledge") or {}
    def safe(value):
        return escape(str(value if value not in (None, "") else "Not available"))
    patient, sample_id = safe(rd.get("patient_name")), safe(rd.get("sample_id"))
    gene, variant_id = safe(rd.get("detected_gene")), safe(rd.get("variant_id"))
    consequence = safe(rd.get("consequence"))
    significance = safe(rd.get("extracted_significance"))
    disease = safe(knowledge.get("disease_name", "No curated gene-level association available"))
    score = float(eval_summary.get("harmfulness_pct", 0.0))
    tier = safe(eval_summary.get("severity_tier", "Not available"))
    qsvm = float(eval_summary.get("qsvm_score", 0.0)) * 100
    vqc = float(eval_summary.get("vqc_score", 0.0)) * 100
    rf = float(eval_summary.get("rf_score", 0.0)) * 100
    cadd = rd.get("cadd_phred")
    cadd_text = safe(f"{float(cadd):.1f}" if cadd is not None else None)
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>Research variant report</title>
<style>body{{font:15px Arial,sans-serif;color:#1f2937;margin:32px;line-height:1.5}}
.notice{{padding:12px;background:#fff7ed;border:1px solid #c2410c;border-radius:6px}}
.card{{border:1px solid #cbd5e1;border-radius:8px;padding:16px;margin:16px 0}}
h1,h2{{color:#075985}}small{{color:#475569}}</style></head><body>
<div class="notice"><b>Research / educational output only.</b> This experimental software is not clinically validated. Its scores are not diagnoses, ACMG classifications, treatment recommendations, or clinical risk probabilities.</div>
<h1>Quantum Disease Variant Detector - Research Report</h1>
<div class="card"><h2>Source information</h2>
<b>Patient:</b> {patient}<br><b>Specimen:</b> {sample_id}<br><b>Gene:</b> {gene}<br>
<b>Variant:</b> {variant_id}<br><b>Consequence:</b> {consequence}<br>
<b>Clinical significance in source report:</b> {significance}</div>
<div class="card"><h2>Experimental model output</h2>
<b>Result:</b> {tier}<br><b>Experimental model score:</b> {score:.1f}% (not a clinical risk probability)<br>
<b>QSVM:</b> {qsvm:.1f}% | <b>VQC:</b> {vqc:.1f}% | <b>Random Forest:</b> {rf:.1f}%<br>
<b>CADD Phred supplied:</b> {cadd_text}</div>
<div class="card"><h2>Gene-level informational context</h2>{disease}
<p>This gene-level context does not establish an association for this specific variant. Verify clinical evidence with qualified professionals and authoritative sources.</p></div>
<small>Clinical significance above was extracted from the source report and is not independently verified by this application.</small>
</body></html>"""
