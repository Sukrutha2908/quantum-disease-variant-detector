# Quantum Disease Variant Detector

A research and educational demonstration of classical and quantum machine-learning methods for variant data. It is **not clinically validated** and must not be used for diagnosis, treatment, ACMG classification, or medical decisions.

## Requirements

Use Python 3.11 or newer. Install the project dependencies in a virtual environment:

    py -m venv .venv
    .\.venv\Scripts\Activate.ps1
    python -m pip install --upgrade pip
    pip install -r requirements.txt

## Run the Streamlit app

    streamlit run app.py

Create an account through the app. Do not use real patient data in an unreviewed or publicly accessible deployment. If this is an older checkout with an existing users database, the known default password for a previously provisioned demo account is rejected automatically; rotate or remove that legacy account as part of your database cleanup.

## Run the API

    uvicorn backend.main:app --host 127.0.0.1 --port 8000

The upload endpoint requires HTTP Basic credentials for a registered account. Use HTTPS if the API is accessed over a network; Basic credentials are not encrypted by themselves. The endpoint accepts CSV or VCF files up to 10 MB and returns a small variant preview. Do not expose it publicly without TLS, deployment hardening, and a privacy review.

## ClinVar lookup

The Streamlit report workspace can query NCBI ClinVar when the source report's genome assembly is explicitly selected. Exact coordinate and allele matching is required. Network availability, assembly conventions, indel normalization, and ClinVar's assertion context can affect results. Review the original ClinVar record and each assertion independently.

Set NCBI_EMAIL to an address for NCBI E-utilities identification when running repeated lookups.

## Research limitations

- The displayed model score is an experimental model output, not a calibrated probability of disease or pathogenicity.
- Results depend on the supplied annotations, dataset, preprocessing, and training split.
- Gene-level knowledge-base entries do not establish that a specific variant causes a condition.
- ClinVar assertions are submitted evidence and may conflict; they are not patient diagnoses.
- Uploaded reports can contain sensitive genetic and identifying information. Keep deployments local or apply appropriate access, transport, retention, and privacy controls.
