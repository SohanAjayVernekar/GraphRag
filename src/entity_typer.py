"""Biomedical entity semantic type classifier using domain morphology and cues."""

from __future__ import annotations

import re

_DISEASE_RE = re.compile(
    r"(cancer|carcinoma|tumor|tumour|sarcoma|leukemia|lymphoma|melanoma|adenocarcinoma|"
    r"myeloma|glioma|disease|syndrome|disorder|infection|sepsis|diabetes|hypertension|"
    r"asthma|arthritis|fibrosis|ischemia|infarction|stroke|pneumonia|hepatitis|"
    r"cirrhosis|neuropathy|myoclonus|pathology|pathologies|lesion|inflammation|"
    r"itis$|osis$|oma$|emia$|pathy$)"
)

_DRUG_RE = re.compile(
    r"(metformin|trastuzumab|cisplatin|doxorubicin|paclitaxel|aspirin|statin|"
    r"insulin|chemotherapy|antibiotic|inhibitor|agonist|antagonist|vaccine|"
    r"mab$|nib$|vir$|pril$|sartan$|statin$|mycin$|cillin$|azole$|zepam$|"
    r"drug|medication|compound|pharmaceutical)"
)

_GENE_PROTEIN_RE = re.compile(
    r"(gene|protein|enzyme|kinase|receptor|antibody|cytokine|interleukin|"
    r"factor|peptide|rna|dna|mrna|mirna|ampk|brca\d*|tp53|egfr|her2|vegf|"
    r"nf-kb|tnf|caspase|protease|ase$|in-?\d+$)"
)

_ANATOMY_CELL_RE = re.compile(
    r"(cell|cells|mitochondri|tissue|organ|liver|hepatic|lung|pulmonary|heart|"
    r"cardiac|brain|neural|neuron|kidney|renal|spleen|splenic|pancreas|pancreatic|"
    r"prostate|prostatic|gastric|intestinal|colon|rectal|blood|artery|arteries|"
    r"vascular|membrane|leaf|leaves|vocal fold|mucosa|epithel)"
)

_PROCEDURE_RE = re.compile(
    r"(surgery|resection|pancreatectomy|prostatectomy|endoscopy|acupuncture|"
    r"mri|ct scan|ultrasound|electromyography|biopsy|therapy|radiotherapy|"
    r"chemoradiotherapy|transplant|assay|pcr|sequencing|staining|microscopy|"
    r"clinical trial|rct|screening|otomy$|ectomy$|scopy$|graphy$)"
)


def classify_biomedical_entity(name: str, fallback: str = "Biomedical Concept") -> str:
    """Assign a human-readable biomedical semantic type to a normalized entity string."""
    lower = name.lower().strip()
    if _GENE_PROTEIN_RE.search(lower) or (
        re.fullmatch(r"[a-z]{2,5}\d{1,3}", lower)
    ):
        return "Gene/Protein"
    if _DRUG_RE.search(lower):
        return "Drug/Compound"
    if _DISEASE_RE.search(lower):
        return "Disease/Condition"
    if _ANATOMY_CELL_RE.search(lower):
        return "Anatomy/Cell"
    if _PROCEDURE_RE.search(lower):
        return "Procedure/Assay"
    return fallback
