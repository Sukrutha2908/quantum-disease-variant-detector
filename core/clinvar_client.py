"""
ClinVar exact-allele lookup for Quantum Disease Variant Detector.

Uses NCBI E-utilities and the current variation-centric VCV XML structure.
A result is returned only when chromosome, 1-based position, REF, ALT and
explicitly selected assembly match an allele location in the VCV record.

ClinVar classifications are assertions, not patient diagnoses.
"""
from __future__ import annotations

import os
import time
import xml.etree.ElementTree as ET
from functools import lru_cache
from typing import Any

import requests

EUTILS = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"
TIMEOUT = 25
HEADERS = {
    "User-Agent": "QuantumDiseaseVariantDetector/1.1 (academic research)"
}


def _local(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def _children(node: ET.Element, name: str) -> list[ET.Element]:
    return [x for x in list(node) if _local(x.tag) == name]


def _desc(node: ET.Element, name: str) -> list[ET.Element]:
    return [x for x in node.iter() if _local(x.tag) == name]


def _first_text(node: ET.Element | None, names: tuple[str, ...]) -> str | None:
    if node is None:
        return None
    for name in names:
        for item in _desc(node, name):
            value = (item.text or "").strip()
            if value:
                return value
    return None


def _texts(node: ET.Element | None, name: str) -> list[str]:
    if node is None:
        return []
    out: list[str] = []
    for item in _desc(node, name):
        value = (item.text or "").strip()
        if value and value not in out:
            out.append(value)
    return out


# RefSeq chromosome accessions used by the human reference assemblies.
# The Chr attribute is normally numeric, but some ClinVar records expose only
# the sequence accession. Map common primary chromosome accessions safely.
_REFSEQ_CHROM = {
    "NC_000001": "1", "NC_000002": "2", "NC_000003": "3",
    "NC_000004": "4", "NC_000005": "5", "NC_000006": "6",
    "NC_000007": "7", "NC_000008": "8", "NC_000009": "9",
    "NC_000010": "10", "NC_000011": "11", "NC_000012": "12",
    "NC_000013": "13", "NC_000014": "14", "NC_000015": "15",
    "NC_000016": "16", "NC_000017": "17", "NC_000018": "18",
    "NC_000019": "19", "NC_000020": "20", "NC_000021": "21",
    "NC_000022": "22", "NC_000023": "X", "NC_000024": "Y",
    "NC_012920": "MT",
}


def _norm_chrom(value: Any) -> str:
    value = str(value or "").strip().upper()
    if value.startswith("CHR"):
        value = value[3:]
    # Convert sequence accessions such as NC_000017.11 to chromosome 17.
    accession = value.split(".", 1)[0]
    if accession in _REFSEQ_CHROM:
        return _REFSEQ_CHROM[accession]
    if value in {"M", "MTDNA"}:
        return "MT"
    return value


def _norm_allele(value: Any) -> str:
    return str(value or "").strip().upper()


def _assembly_matches(value: str, requested: str, accession_version: str = "") -> bool:
    value = (value or "").strip().lower()
    accession_version = (accession_version or "").strip().lower()
    combined = f"{value} {accession_version}"
    if not combined.strip():
        return False  # never accept a coordinate with unknown assembly
    if requested == "GRCh37":
        return any(token in combined for token in ("grch37", "hg19", "gcf_000001405.25", "gca_000001405.14"))
    return any(token in combined for token in ("grch38", "hg38", "gcf_000001405.40", "gca_000001405.15"))


def _location_matches(simple_allele: ET.Element, chrom: str, pos: int,
                       ref: str, alt: str, assembly: str) -> bool:
    # ClinVar's current VCV XML uses SimpleAllele/Location/SequenceLocation.
    # Prefer VCF-normalized position/alleles when present. For SNVs these are
    # the same 1-based coordinate as the HGVS-style start position.
    locations = _desc(simple_allele, "SequenceLocation")
    for loc in locations:
        attrs = loc.attrib
        loc_assembly = attrs.get("Assembly") or attrs.get("assembly") or ""
        assembly_acc = attrs.get("AssemblyAccessionVersion") or attrs.get("assemblyAccessionVersion") or ""
        if not _assembly_matches(loc_assembly, assembly, assembly_acc):
            continue

        loc_chrom_value = (attrs.get("Chr") or attrs.get("chr") or attrs.get("chromosome") or "")
        if not loc_chrom_value:
            loc_chrom_value = attrs.get("Accession") or attrs.get("accession") or ""
        loc_chrom = _norm_chrom(loc_chrom_value)

        position_value = (attrs.get("positionVCF") or attrs.get("start") or
                          attrs.get("display_start") or attrs.get("displayStart"))
        try:
            position_i = int(position_value)
        except (TypeError, ValueError):
            continue

        loc_ref = _norm_allele(attrs.get("referenceAlleleVCF") or attrs.get("referenceAllele"))
        loc_alt = _norm_allele(attrs.get("alternateAlleleVCF") or attrs.get("alternateAllele"))

        # Exact SNV allele match. Do not use a coordinate-only match.
        if loc_chrom == chrom and position_i == pos and loc_ref == ref and loc_alt == alt:
            return True
    return False


def _location_diagnostics(simple_allele: ET.Element, assembly: str) -> list[dict]:
    """Return compact location metadata for explaining failed exact matches."""
    found = []
    for loc in _desc(simple_allele, "SequenceLocation"):
        a = loc.attrib
        found.append({
            "assembly": a.get("Assembly") or a.get("assembly") or "",
            "assembly_accession": a.get("AssemblyAccessionVersion") or "",
            "chromosome": a.get("Chr") or a.get("chr") or a.get("Accession") or "",
            "position": a.get("positionVCF") or a.get("start") or a.get("display_start") or "",
            "ref": a.get("referenceAlleleVCF") or a.get("referenceAllele") or "",
            "alt": a.get("alternateAlleleVCF") or a.get("alternateAllele") or "",
            "assembly_matches": _assembly_matches(
                a.get("Assembly") or a.get("assembly") or "", assembly,
                a.get("AssemblyAccessionVersion") or ""
            ),
        })
    return found[:12]


def _classifications_for_record(archive: ET.Element) -> list[dict]:
    """
    Extract assertion-level classifications, keeping conditions scoped to
    their own ClinicalAssertion. Also include the aggregate germline result
    when available, without merging all record traits into every assertion.
    """
    results: list[dict] = []
    classified_records = _desc(archive, "ClassifiedRecord")
    for classified in classified_records:
        # Current variation-centric XML nests aggregate germline classification
        # under ClassifiedRecord/Classifications. Retain the older direct form too.
        aggregate_nodes = list(_children(classified, "GermlineClassification"))
        for container in _children(classified, "Classifications"):
            aggregate_nodes.extend(_children(container, "GermlineClassification"))
        for germline in aggregate_nodes:
            desc = _first_text(germline, ("Description",)) or (germline.text or "").strip()
            review = _first_text(germline, ("ReviewStatus",))
            traits = _texts(germline, "ElementValue")
            if desc or review or traits:
                results.append({
                    "record_type": "VCV aggregate germline classification",
                    "clinical_significance": desc or "Not provided",
                    "review_status": review or "Not provided",
                    "conditions": traits[:8],
                    "rcv_accessions": [],
                    "scv_accessions": [],
                })

        # Submitted assertions; each assertion retains its own condition context.
        assertion_lists = _children(classified, "ClinicalAssertionList")
        for assertion_list in assertion_lists:
            for assertion in _children(assertion_list, "ClinicalAssertion"):
                classification_nodes = (
                    _children(assertion, "Classification")
                    + _children(assertion, "GermlineClassification")
                )
                significance = None
                review_status = None
                for classification in classification_nodes:
                    significance = significance or _first_text(
                        classification, ("Description", "GermlineClassification")
                    ) or (classification.text or "").strip() or None
                    review_status = review_status or _first_text(
                        classification, ("ReviewStatus",)
                    )
                conditions = _texts(assertion, "ElementValue")
                # Limit display noise; preserve the condition names tied to this SCV.
                conditions = conditions[:8]
                scv_accessions = []
                for acc in _desc(assertion, "ClinVarAccession"):
                    value = acc.attrib.get("Acc") or acc.attrib.get("Accession")
                    if value and value.startswith("SCV") and value not in scv_accessions:
                        scv_accessions.append(value)
                rcv_accessions = []
                for acc in _desc(assertion, "RCVAccession"):
                    value = acc.attrib.get("Accession") or acc.attrib.get("Acc")
                    if value and value not in rcv_accessions:
                        rcv_accessions.append(value)
                if significance or review_status or conditions or scv_accessions:
                    results.append({
                        "record_type": "Submitted clinical assertion",
                        "clinical_significance": significance or "Not provided",
                        "review_status": review_status or "Not provided",
                        "conditions": conditions,
                        "rcv_accessions": rcv_accessions,
                        "scv_accessions": scv_accessions,
                    })

    # Deduplicate equivalent assertions.
    unique = []
    seen = set()
    for item in results:
        key = (
            item["record_type"], item["clinical_significance"],
            item["review_status"], tuple(item["conditions"]),
            tuple(item["rcv_accessions"]), tuple(item["scv_accessions"])
        )
        if key not in seen:
            seen.add(key)
            unique.append(item)
    return unique


def _get_variation_archives(root: ET.Element) -> list[ET.Element]:
    """Return all VariationArchive elements from a ClinVar VCV XML document."""
    if _local(root.tag) == "VariationArchive":
        return [root]
    return _desc(root, "VariationArchive")


def _record_to_result(archive: ET.Element, assembly: str) -> dict:
    variation_id = archive.attrib.get("VariationID", "Not provided")
    vcv = archive.attrib.get("Accession", "Not provided")
    if vcv and vcv != "Not provided" and not vcv.startswith("VCV"):
        vcv = f"VCV{int(vcv):09d}" if str(vcv).isdigit() else vcv
    assertions = _classifications_for_record(archive)
    rcv_values = []
    for item in assertions:
        for accession in item.get("rcv_accessions", []):
            if accession not in rcv_values:
                rcv_values.append(accession)
    # RCVList can contain the VCV's variant-condition aggregate accessions.
    for node in _desc(archive, "RCVAccession"):
        accession = node.attrib.get("Accession") or node.attrib.get("Acc")
        if accession and accession not in rcv_values:
            rcv_values.append(accession)

    variation_url = (
        f"https://www.ncbi.nlm.nih.gov/clinvar/variation/{variation_id}/"
        if str(variation_id).isdigit()
        else "https://www.ncbi.nlm.nih.gov/clinvar/"
    )
    # Backward-compatible summary fields consumed by the existing Streamlit UI.
    # Never concatenate conditions across unrelated submissions. If assertions
    # disagree or refer to multiple conditions, leave the summary condition blank
    # and preserve the assertion-level detail in `assertions`.
    aggregate_significance = "Not provided"
    aggregate_review = "Not provided"
    aggregate_conditions: list[str] = []
    for classified in _desc(archive, "ClassifiedRecord"):
        aggregate_nodes = list(_children(classified, "GermlineClassification"))
        for container in _children(classified, "Classifications"):
            aggregate_nodes.extend(_children(container, "GermlineClassification"))
        for germline in aggregate_nodes:
            aggregate_significance = (
                _first_text(germline, ("Description",))
                or (germline.text or "").strip()
                or aggregate_significance
            )
            aggregate_review = _first_text(germline, ("ReviewStatus",)) or aggregate_review
            aggregate_traits = _texts(germline, "ElementValue")
            aggregate_conditions = aggregate_traits[:8] if len(aggregate_traits) == 1 else []

    assertion_conditions = {
        tuple(item.get("conditions") or [])
        for item in assertions if item.get("conditions")
    }
    if not aggregate_conditions and len(assertion_conditions) == 1:
        aggregate_conditions = list(next(iter(assertion_conditions)))
    elif not aggregate_conditions and len(assertion_conditions) > 1:
        aggregate_conditions = []

    return {
        "found": True,
        "status": "Exact allele match",
        "clinical_significance": aggregate_significance,
        "review_status": aggregate_review,
        "conditions": aggregate_conditions,
        "variation_id": str(variation_id),
        "vcv_accession": str(vcv),
        "rcv_accessions": rcv_values,
        "assertions": assertions,
        "source": "NCBI ClinVar",
        "source_url": variation_url,
        "assembly": assembly,
        "match_method": "Exact chromosome, 1-based position, REF, ALT and assembly",
        "note": (
            "Review each assertion and its condition, submitter and review status. "
            "Conflicting assertions may exist. ClinVar evidence is not a patient diagnosis."
        ),
    }


@lru_cache(maxsize=512)
def _fetch_candidate_records(chrom: str, pos: int, assembly: str,
                             email: str) -> tuple[str, ...]:
    field = "chrpos37" if assembly == "GRCh37" else "chrpos38"
    query = f"{chrom}[chr] AND {pos}[{field}]"
    params = {
        "db": "clinvar",
        "term": query,
        "retmax": 100,
        "retmode": "json",
        "tool": "quantum_disease_variant_detector",
    }
    if email:
        params["email"] = email
    response = requests.get(
        f"{EUTILS}/esearch.fcgi", params=params,
        headers=HEADERS, timeout=TIMEOUT
    )
    response.raise_for_status()
    payload = response.json()
    ids = payload.get("esearchresult", {}).get("idlist", [])
    return tuple(str(x) for x in ids)


def _fetch_vcv(variation_id: str, email: str) -> ET.Element:
    params = {
        "db": "clinvar",
        "rettype": "vcv",
        "is_variationid": "true",
        "id": variation_id,
        "tool": "quantum_disease_variant_detector",
    }
    if email:
        params["email"] = email
    response = requests.get(
        f"{EUTILS}/efetch.fcgi", params=params,
        headers=HEADERS, timeout=TIMEOUT
    )
    response.raise_for_status()
    return ET.fromstring(response.text)


def lookup_clinvar_variant(variant: dict, assembly: str) -> dict:
    """
    Look up an exact genomic allele in ClinVar.

    Required variant keys: chrom, pos, ref, alt.
    assembly must explicitly be GRCh37 or GRCh38.
    """
    if assembly not in ("GRCh37", "GRCh38"):
        return {
            "found": False,
            "status": "Genome assembly not selected",
            "note": "Select GRCh37 or GRCh38 from the source report. The application will not infer the assembly.",
            "source": "NCBI ClinVar",
            "source_url": "https://www.ncbi.nlm.nih.gov/clinvar/",
        }

    chrom = _norm_chrom(variant.get("chrom"))
    ref = _norm_allele(variant.get("ref"))
    alt = _norm_allele(variant.get("alt"))
    try:
        pos = int(variant.get("pos"))
    except (TypeError, ValueError):
        pos = None

    if not chrom or pos is None or pos < 1 or not ref or not alt or ref == alt:
        return {
            "found": False,
            "status": "Insufficient or invalid variant coordinates",
            "note": "A valid chromosome, positive 1-based position, REF and ALT are required.",
            "source": "NCBI ClinVar",
        }

    email = os.getenv("NCBI_EMAIL", "").strip()
    try:
        ids = _fetch_candidate_records(chrom, pos, assembly, email)
        if not ids:
            return {
                "found": False,
                "status": "No ClinVar candidates at this coordinate",
                "note": "No records were returned for this chromosome, position and assembly.",
                "source": "NCBI ClinVar",
                "source_url": "https://www.ncbi.nlm.nih.gov/clinvar/",
            }

        exact_results = []
        candidate_locations = []
        for index, variation_id in enumerate(ids[:100]):
            if index:
                time.sleep(0.34)  # respect NCBI request rate
            root = _fetch_vcv(variation_id, email)
            for archive in _get_variation_archives(root):
                # Match against a SimpleAllele only; do not match arbitrary
                # SequenceLocation nodes elsewhere in a haplotype/genotype record.
                simple_alleles = _desc(archive, "SimpleAllele")
                exact = False
                for simple_allele in simple_alleles:
                    candidate_locations.extend(_location_diagnostics(simple_allele, assembly))
                    if _location_matches(simple_allele, chrom, pos, ref, alt, assembly):
                        exact = True
                if exact:
                    result = _record_to_result(archive, assembly)
                    if result["variation_id"] not in {
                        x["variation_id"] for x in exact_results
                    }:
                        exact_results.append(result)

        if not exact_results:
            return {
                "found": False,
                "status": "No exact ClinVar allele match",
                "note": (
                    "ClinVar returned coordinate candidates, but none had an exact "
                    "assembly, chromosome, position, REF and ALT match. Compare the "
                    "diagnostic candidate locations below with the uploaded allele."
                ),
                "source": "NCBI ClinVar",
                "source_url": "https://www.ncbi.nlm.nih.gov/clinvar/",
                "requested_variant": {
                    "assembly": assembly, "chrom": chrom, "pos": pos,
                    "ref": ref, "alt": alt,
                },
                "candidate_locations": candidate_locations[:30],
            }

        return {
            "found": True,
            "status": f"{len(exact_results)} exact ClinVar variation record(s) found",
            "records": exact_results,
            "source": "NCBI ClinVar",
            "assembly": assembly,
            "note": (
                "Only exact allele matches are included. Each clinical assertion "
                "is displayed separately; an association is not a patient diagnosis."
            ),
        }

    except requests.RequestException as exc:
        return {
            "found": False,
            "status": "ClinVar service unavailable",
            "note": f"NCBI request failed: {exc}",
            "source": "NCBI ClinVar",
            "source_url": "https://www.ncbi.nlm.nih.gov/clinvar/",
        }
    except (ET.ParseError, ValueError, KeyError) as exc:
        return {
            "found": False,
            "status": "Could not interpret ClinVar response",
            "note": f"NCBI response could not be parsed safely: {exc}",
            "source": "NCBI ClinVar",
        }
