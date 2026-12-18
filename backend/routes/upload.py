
from fastapi import APIRouter, UploadFile, File, HTTPException, Depends
from fastapi.security import HTTPBasic, HTTPBasicCredentials
from pathlib import Path
import pandas as pd
import io
from core.auth import authenticate_user

router = APIRouter(prefix="/api/upload", tags=["Genetic Report Upload"])

MAX_FILE_SIZE = 10 * 1024 * 1024  # 10 MB
security = HTTPBasic()


@router.post("/report")
async def upload_genetic_report(
    file: UploadFile = File(...),
    credentials: HTTPBasicCredentials = Depends(security),
):
    authenticated, _ = authenticate_user(credentials.username, credentials.password)
    if not authenticated:
        raise HTTPException(
            status_code=401,
            detail="Invalid username or password.",
            headers={"WWW-Authenticate": "Basic"},
        )

    filename = file.filename or ""
    extension = Path(filename).suffix.lower()

    if extension not in [".csv", ".vcf"]:
        raise HTTPException(
            status_code=400,
            detail="Only CSV and VCF files are supported."
        )

    content = await file.read(MAX_FILE_SIZE + 1)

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
