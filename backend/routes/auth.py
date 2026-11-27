
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, EmailStr, Field

from core.auth import register_user, authenticate_user

router = APIRouter(prefix="/api/auth", tags=["Authentication"])


class SignupRequest(BaseModel):
    username: str = Field(min_length=3, max_length=50)
    email: EmailStr
    password: str = Field(min_length=8)
    full_name: str = Field(min_length=1, max_length=100)
    institution: str = ""


class LoginRequest(BaseModel):
    login_identifier: str
    password: str


@router.post("/signup")
def signup(request: SignupRequest):
    success, message = register_user(
        request.username,
        request.email,
        request.password,
        request.full_name,
        request.institution
    )

    if not success:
        raise HTTPException(status_code=400, detail=message)

    return {"success": True, "message": message}


@router.post("/login")
def login(request: LoginRequest):
    success, result = authenticate_user(
        request.login_identifier,
        request.password
    )

    if not success:
        raise HTTPException(status_code=401, detail=result)

    return {
        "success": True,
        "message": "Login successful",
        "user": result
    }
