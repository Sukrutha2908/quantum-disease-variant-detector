
from fastapi import APIRouter, UploadFile, File, HTTPException
from pathlib import Path
import pandas as pd
import io

router = APIRouter(prefix="/api/upload", tags=["Genetic Report Upload"])

MAX_FILE_SIZE = 10 * 1024 * 1024  # 10 MB


@router.post("/report")
async def upload_genetic_report(file: UploadFile = File(...)):

    filename = file.filename or ""
    extension = Path(filename).suffix.lower()

    if extension not in [".csv", ".vcf"]:
        raise HTTPException(
            status_code=400,
            detail="Only CSV and VCF files are supported."
        )

    content = await file.read()

    if not content:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")

    if len(content) > MAX_FILE_SIZE:
        raise HTTPException(status_code=413, detail="File exceeds 10 MB.")

    try:
        if extension == ".csv":
            df = pd.read_csv(io.BytesIO(content))

            required = {"CHROM", "POS", "REF", "ALT"}
            missing = required - set(df.columns)

            if missing:
                raise HTTPException(
                    status_code=400,
                    detail=f"Missing required columns: {sorted(missing)}"
                )

        else:
            rows = []

            text = content.decode("utf-8-sig")

            for line in text.splitlines():
                if not line or line.startswith("#"):
                    continue

                fields = line.split("\t")

                if len(fields) < 5:
                    continue

                rows.append({
                    "CHROM": fields[0],
                    "POS": int(fields[1]),
                    "REF": fields[3],
                    "ALT": fields[4]
                })

            df = pd.DataFrame(rows)

            if df.empty:
                raise HTTPException(
                    status_code=400,
                    detail="No valid variant records found in VCF."
                )

        if df.empty:
            raise HTTPException(
                status_code=400,
                detail="No variant records found."
            )

        return {
            "success": True,
            "filename": filename,
            "total_variants": len(df),
            "columns": list(df.columns),
            "preview": df.head(10).fillna("").to_dict(orient="records")
        }

    except HTTPException:
        raise

    except (UnicodeDecodeError, ValueError, pd.errors.ParserError) as error:
        raise HTTPException(
            status_code=400,
            detail=f"Could not parse genetic report: {error}"
        )
