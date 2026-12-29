"""Dataset loaders (IU X-Ray public fallback and MIMIC-CXR + CXR-PRO) and PyTorch Dataset."""

from __future__ import annotations

import logging
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from PIL import Image

try:
    import torch
    from torch.utils.data import Dataset
except ImportError:  # pragma: no cover
    torch = None  # type: ignore[assignment]
    Dataset = object  # type: ignore[assignment,misc]

from .utils import resolve_path

logger = logging.getLogger("veriscribe")


def _clean_text(value: Any, lowercase: bool = True) -> str:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return ""
    text = str(value).strip()
    text = " ".join(text.split())
    return text.lower() if lowercase else text


def combine_findings_impression(
    findings: str,
    impression: str,
    lowercase: bool = True,
) -> str:
    """Format report consistently as Findings + Impression."""
    f = _clean_text(findings, lowercase=lowercase)
    i = _clean_text(impression, lowercase=lowercase)
    parts: List[str] = []
    if f:
        parts.append(f"findings: {f}")
    if i:
        parts.append(f"impression: {i}")
    return " ".join(parts).strip()


def patient_level_split(
    df: pd.DataFrame,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
) -> pd.DataFrame:
    """Assign deterministic patient-level train/val/test splits (zero leakage)."""
    total = train_ratio + val_ratio + test_ratio
    if abs(total - 1.0) > 1e-6:
        raise ValueError(f"Split ratios must sum to 1.0, got {total}.")

    patients = sorted(df["patient_id"].astype(str).unique().tolist())
    rng = np.random.default_rng(seed)
    rng.shuffle(patients)

    n = len(patients)
    n_train = int(round(n * train_ratio))
    n_val = int(round(n * val_ratio))
    train_set = set(patients[:n_train])
    val_set = set(patients[n_train : n_train + n_val])

    def _assign(pid: str) -> str:
        if pid in train_set:
            return "train"
        if pid in val_set:
            return "val"
        return "test"

    out = df.copy()
    out["split"] = out["patient_id"].astype(str).map(_assign)
    return out


def load_iu_xray(
    root_dir: str | Path,
    frontal_only: bool = True,
    lowercase: bool = True,
    split_ratios: Optional[Dict[str, float]] = None,
    seed: int = 42,
) -> pd.DataFrame:
    """Load public Open-I IU X-Ray dataset (supports CSV or XML layouts).

    Expected layouts inside `root_dir`:
      1. `indiana_reports.csv` + `indiana_projections.csv` + `images/images_normalized/` (or `images/`)
      2. `ecgen-radiology/*.xml` + `NLMCXR_png/` (or `images/`)
    """
    root = Path(root_dir)
    if not root.exists():
        raise FileNotFoundError(
            f"IU X-Ray directory not found: {root}\n"
            "Download the public Open-I IU X-Ray dataset and place it under `data/raw/iu_xray/` "
            "(or set VERISCRIBE_IU_DIR). Expected either indiana_reports.csv + indiana_projections.csv "
            "or ecgen-radiology/*.xml."
        )

    ratios = split_ratios or {"train": 0.70, "val": 0.15, "test": 0.15}
    reports_csv = root / "indiana_reports.csv"
    projections_csv = root / "indiana_projections.csv"

    records: List[Dict[str, Any]] = []
    if reports_csv.is_file() and projections_csv.is_file():
        rep_df = pd.read_csv(reports_csv)
        proj_df = pd.read_csv(projections_csv)
        rep_df["uid"] = rep_df["uid"].astype(str)
        proj_df["uid"] = proj_df["uid"].astype(str)

        if frontal_only and "projection" in proj_df.columns:
            proj_df = proj_df[proj_df["projection"].astype(str).str.lower().str.contains("frontal")]

        merged = proj_df.merge(rep_df, on="uid", how="inner")

        candidate_img_dirs = [
            root / "images" / "images_normalized",
            root / "images",
            root / "images_normalized",
            root / "NLMCXR_png",
        ]
        img_dir = next((d for d in candidate_img_dirs if d.is_dir()), root)

        for idx, row in merged.iterrows():
            fname = str(row.get("filename", "")).strip()
            img_path = img_dir / fname
            if not img_path.is_file():
                continue
            findings = str(row.get("findings", "")) if pd.notna(row.get("findings")) else ""
            impression = str(row.get("impression", "")) if pd.notna(row.get("impression")) else ""
            report = combine_findings_impression(findings, impression, lowercase=lowercase)
            if not report:
                continue
            uid = str(row["uid"])
            records.append(
                {
                    "case_id": f"iu_{uid}_{idx}",
                    "study_id": uid,
                    "patient_id": uid,  # IU X-Ray UID represents a single patient/study
                    "image_path": str(img_path.resolve()),
                    "view": str(row.get("projection", "frontal")).lower(),
                    "report_original": report,
                    "report_prior_free": "",
                    "has_prior_metadata": 0,
                    "dataset": "iu_xray",
                }
            )
    else:
        xml_dir = root / "ecgen-radiology"
        if not xml_dir.is_dir():
            raise FileNotFoundError(
                f"Neither CSV files (indiana_reports.csv / indiana_projections.csv) nor "
                f"XML folder (ecgen-radiology/) found in {root}."
            )
        candidate_img_dirs = [root / "NLMCXR_png", root / "images" / "images_normalized", root / "images"]
        img_dir = next((d for d in candidate_img_dirs if d.is_dir()), root)

        for xml_file in sorted(xml_dir.glob("*.xml")):
            try:
                tree = ET.parse(xml_file)
                xml_root = tree.getroot()
            except ET.ParseError:
                continue
            uid = xml_file.stem
            findings = ""
            impression = ""
            for abstract in xml_root.findall(".//AbstractText"):
                label = (abstract.attrib.get("Label") or "").upper()
                text = (abstract.text or "").strip()
                if label == "FINDINGS":
                    findings = text
                elif label == "IMPRESSION":
                    impression = text
            report = combine_findings_impression(findings, impression, lowercase=lowercase)
            if not report:
                continue

            for parent_img in xml_root.findall(".//parentImage"):
                img_id = parent_img.attrib.get("id", "")
                caption = (parent_img.findtext("caption") or "").lower()
                if frontal_only and "lateral" in caption and "frontal" not in caption and "pa" not in caption:
                    continue
                img_path = img_dir / f"{img_id}.png"
                if not img_path.is_file():
                    img_path = img_dir / f"{img_id}.jpg"
                if not img_path.is_file():
                    continue
                records.append(
                    {
                        "case_id": f"iu_{uid}_{img_id}",
                        "study_id": uid,
                        "patient_id": uid,
                        "image_path": str(img_path.resolve()),
                        "view": "frontal" if frontal_only else (caption or "unknown"),
                        "report_original": report,
                        "report_prior_free": "",
                        "has_prior_metadata": 0,
                        "dataset": "iu_xray",
                    }
                )

    if not records:
        raise RuntimeError(
            f"No valid IU X-Ray frontal image-report pairs found under {root}. "
            "Check image filenames and CSV/XML contents."
        )

    df = pd.DataFrame(records)
    df = patient_level_split(
        df,
        train_ratio=ratios.get("train", 0.70),
        val_ratio=ratios.get("val", 0.15),
        test_ratio=ratios.get("test", 0.15),
        seed=seed,
    )
    logger.info(
        "Loaded IU X-Ray: %d records (%d unique patients) | train=%d val=%d test=%d",
        len(df),
        df["patient_id"].nunique(),
        (df["split"] == "train").sum(),
        (df["split"] == "val").sum(),
        (df["split"] == "test").sum(),
    )
    return df


def _extract_mimic_sections(raw_text: str, lowercase: bool = True) -> str:
    """Extract FINDINGS and IMPRESSION sections from a raw MIMIC-CXR report."""
    text = raw_text.replace("\r\n", "\n")
    upper = text.upper()
    findings = ""
    impression = ""

    f_idx = upper.find("FINDINGS:")
    i_idx = upper.find("IMPRESSION:")
    if f_idx != -1:
        end = i_idx if i_idx > f_idx else len(text)
        findings = text[f_idx + len("FINDINGS:") : end]
    if i_idx != -1:
        impression = text[i_idx + len("IMPRESSION:") :]

    if not findings and not impression:
        return _clean_text(text, lowercase=lowercase)
    return combine_findings_impression(findings, impression, lowercase=lowercase)


def load_mimic_cxr(
    mimic_dir: str | Path,
    cxr_pro_dir: Optional[str | Path] = None,
    frontal_only: bool = True,
    lowercase: bool = True,
) -> pd.DataFrame:
    """Load official MIMIC-CXR / MIMIC-CXR-JPG splits and optional CXR-PRO prior-free reports.

    Requires credentialed PhysioNet access.
    """
    root = Path(mimic_dir)
    if not root.exists():
        raise FileNotFoundError(
            f"MIMIC-CXR directory not found: {root}\n"
            "PhysioNet credentialed access is required. Place mimic-cxr-2.0.0-split.csv.gz, "
            "mimic-cxr-2.0.0-metadata.csv.gz, files/, and report texts in `data/raw/mimic_cxr/`, "
            "or set VERISCRIBE_MIMIC_DIR."
        )

    split_path = next(
        (p for p in [root / "mimic-cxr-2.0.0-split.csv.gz", root / "mimic-cxr-2.0.0-split.csv"] if p.is_file()),
        None,
    )
    meta_path = next(
        (p for p in [root / "mimic-cxr-2.0.0-metadata.csv.gz", root / "mimic-cxr-2.0.0-metadata.csv"] if p.is_file()),
        None,
    )
    if split_path is None or meta_path is None:
        raise FileNotFoundError(
            f"Missing MIMIC-CXR split or metadata CSV in {root}. "
            "Expected mimic-cxr-2.0.0-split.csv(.gz) and mimic-cxr-2.0.0-metadata.csv(.gz)."
        )

    split_df = pd.read_csv(split_path)
    meta_df = pd.read_csv(meta_path)
    merged = split_df.merge(
        meta_df[["dicom_id", "study_id", "subject_id", "ViewPosition"]],
        on=["dicom_id", "study_id", "subject_id"],
        how="inner",
    )
    if frontal_only:
        merged = merged[merged["ViewPosition"].astype(str).isin(["PA", "AP"])]

    # Map official CXR-PRO prior-free reports if provided
    cxr_pro_map: Dict[str, str] = {}
    if cxr_pro_dir is not None and Path(cxr_pro_dir).exists():
        pro_root = Path(cxr_pro_dir)
        pro_files = list(pro_root.glob("*train*.csv")) + list(pro_root.glob("*test*.csv")) + list(pro_root.glob("*.csv"))
        for pf in pro_files:
            pro_df = pd.read_csv(pf)
            if "study_id" in pro_df.columns and "report" in pro_df.columns:
                for _, prow in pro_df.iterrows():
                    sid = str(prow["study_id"]).replace("s", "")
                    cxr_pro_map[sid] = _clean_text(prow["report"], lowercase=lowercase)
            elif "dicom_id" in pro_df.columns and "report" in pro_df.columns:
                for _, prow in pro_df.iterrows():
                    cxr_pro_map[str(prow["dicom_id"])] = _clean_text(prow["report"], lowercase=lowercase)

    split_norm = {"train": "train", "validate": "val", "val": "val", "test": "test"}
    records: List[Dict[str, Any]] = []
    for _, row in merged.iterrows():
        subj = str(row["subject_id"])
        study = str(row["study_id"])
        dicom = str(row["dicom_id"])
        prefix = f"p{subj[:2]}"
        img_path = root / "files" / prefix / f"p{subj}" / f"s{study}" / f"{dicom}.jpg"
        rep_path = root / "reports" / "files" / prefix / f"p{subj}" / f"s{study}.txt"
        if not rep_path.is_file():
            rep_path = root / "files" / prefix / f"p{subj}" / f"s{study}.txt"
        if not img_path.is_file() or not rep_path.is_file():
            continue

        raw_report = rep_path.read_text(encoding="utf-8", errors="ignore")
        orig_report = _extract_mimic_sections(raw_report, lowercase=lowercase)
        if not orig_report:
            continue
        pf_report = cxr_pro_map.get(study, cxr_pro_map.get(dicom, ""))
        records.append(
            {
                "case_id": dicom,
                "study_id": f"s{study}",
                "patient_id": f"p{subj}",
                "image_path": str(img_path.resolve()),
                "view": str(row["ViewPosition"]),
                "report_original": orig_report,
                "report_prior_free": pf_report,
                "has_prior_metadata": 0,
                "split": split_norm.get(str(row["split"]).lower(), "train"),
                "dataset": "mimic_cxr",
            }
        )

    if not records:
        raise RuntimeError(f"No valid MIMIC-CXR image-report pairs resolved under {root}.")
    df = pd.DataFrame(records)
    logger.info("Loaded MIMIC-CXR: %d records (CXR-PRO matched=%d)", len(df), (df["report_prior_free"] != "").sum())
    return df


def load_processed_split(
    cfg: Dict[str, Any],
    split: str,
    max_samples: Optional[int] = None,
    seed: int = 42,
) -> pd.DataFrame:
    """Load preprocessed split CSV produced by preprocess.py."""
    proc_dir = resolve_path(cfg, cfg["paths"]["processed_dir"])
    dataset_name = cfg["data"]["dataset"]
    csv_path = proc_dir / f"{dataset_name}_{split}.csv"
    if not csv_path.is_file():
        raise FileNotFoundError(
            f"Processed split not found: {csv_path}. Run `python -m veriscribe.preprocess` first."
        )
    df = pd.read_csv(csv_path)
    if max_samples is not None and len(df) > max_samples:
        df = df.sample(n=max_samples, random_state=seed).sort_index().reset_index(drop=True)
    return df


class CXRReportDataset(Dataset):  # type: ignore[misc]
    """PyTorch dataset yielding PIL/processed image tensors, reports, gates, and G_gt."""

    def __init__(
        self,
        df: pd.DataFrame,
        report_column: str = "report_prior_free",
        gt_kg_matrix: Optional[np.ndarray] = None,
        gate_value: int = 0,
        image_processor: Any = None,
    ) -> None:
        if torch is None:
            raise RuntimeError("PyTorch is required for CXRReportDataset.")
        self.df = df.reset_index(drop=True)
        self.report_column = report_column
        self.gt_kg_matrix = gt_kg_matrix
        self.gate_value = int(gate_value)
        self.image_processor = image_processor

        if self.gt_kg_matrix is not None and len(self.gt_kg_matrix) != len(self.df):
            raise ValueError(
                f"gt_kg_matrix length ({len(self.gt_kg_matrix)}) != dataset length ({len(self.df)})."
            )

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        row = self.df.iloc[idx]
        image = Image.open(row["image_path"]).convert("RGB")
        if self.image_processor is not None:
            pixel_values = self.image_processor(images=image, return_tensors="pt")["pixel_values"].squeeze(0)
        else:
            arr = np.asarray(image, dtype=np.float32) / 255.0
            pixel_values = torch.from_numpy(arr).permute(2, 0, 1)

        report_text = str(row.get(self.report_column, "") or "")
        if not report_text.strip():
            report_text = str(row.get("report_original", "") or "")

        item: Dict[str, Any] = {
            "idx": idx,
            "case_id": str(row["case_id"]),
            "study_id": str(row["study_id"]),
            "patient_id": str(row["patient_id"]),
            "pixel_values": pixel_values,
            "report_text": report_text,
            "report_original": str(row.get("report_original", "") or ""),
            "report_prior_free": str(row.get("report_prior_free", "") or ""),
            "gate": int(row.get("gate", self.gate_value)),
        }
        if self.gt_kg_matrix is not None:
            item["gt_kg"] = torch.from_numpy(self.gt_kg_matrix[idx].astype(np.float32))
        return item


def build_collate_fn(tokenizer: Any, max_length: int = 256):
    """Build DataLoader collate function returning padded image batch and report fields."""

    def _collate(batch: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
        pixel_values = torch.stack([b["pixel_values"] for b in batch], dim=0)
        gates = torch.tensor([b["gate"] for b in batch], dtype=torch.float32)
        reports = [b["report_text"] for b in batch]
        tok = tokenizer(
            reports,
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        )
        out: Dict[str, Any] = {
            "indices": [b["idx"] for b in batch],
            "case_ids": [b["case_id"] for b in batch],
            "study_ids": [b["study_id"] for b in batch],
            "patient_ids": [b["patient_id"] for b in batch],
            "pixel_values": pixel_values,
            "input_ids": tok["input_ids"],
            "attention_mask": tok["attention_mask"],
            "gates": gates,
            "reports": reports,
            "reports_original": [b["report_original"] for b in batch],
        }
        if "gt_kg" in batch[0]:
            out["gt_kg"] = torch.stack([b["gt_kg"] for b in batch], dim=0)
        return out

    return _collate
