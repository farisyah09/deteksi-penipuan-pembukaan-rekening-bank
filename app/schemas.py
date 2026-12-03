"""Pydantic request and response schemas for the Case A Fraud Detection API."""

from typing import Optional
from pydantic import BaseModel, ConfigDict, Field


class FraudApplicationRequest(BaseModel):
    """Input features for a single bank account opening application (29 BAF features)."""

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "income": 0.3,
                "name_email_similarity": 0.986506310633034,
                "prev_address_months_count": None,
                "current_address_months_count": 25,
                "customer_age": 40,
                "days_since_request": 0.0067353870811739,
                "intended_balcon_amount": 102.45371092469456,
                "payment_type": "AA",
                "zip_count_4w": 1059,
                "velocity_6h": 13096.035018400826,
                "velocity_24h": 7850.955007124755,
                "velocity_4w": 6742.080561007601,
                "bank_branch_count_8w": 5,
                "date_of_birth_distinct_emails_4w": 5,
                "employment_status": "CB",
                "credit_risk_score": 163,
                "email_is_free": 1,
                "housing_status": "BC",
                "phone_home_valid": 0,
                "phone_mobile_valid": 1,
                "bank_months_count": 9,
                "has_other_cards": 0,
                "proposed_credit_limit": 1500.0,
                "foreign_request": 0,
                "source": "INTERNET",
                "session_length_in_minutes": 16.224843433978073,
                "device_os": "linux",
                "keep_alive_session": 1,
                "device_distinct_emails_8w": 1,
            }
        }
    )

    income: float = Field(..., description="Annual income (normalized quantile in 0..1).")
    name_email_similarity: float = Field(..., description="Similarity between applicant name and email (0..1).")
    prev_address_months_count: Optional[float] = Field(
        default=None,
        description="Months at previous address. Optional; null or -1 is treated as missing.",
    )
    current_address_months_count: Optional[float] = Field(
        default=None,
        description="Months at current address. Optional; null or -1 is treated as missing.",
    )
    customer_age: int = Field(..., description="Applicant age bucket (e.g., 10, 20, ..., 90).")
    days_since_request: float = Field(..., description="Number of days since application request.")
    intended_balcon_amount: Optional[float] = Field(
        default=None,
        description="Initial transferred balance amount. Optional; null or negative (< 0) is treated as missing.",
    )
    payment_type: str = Field(..., description="Credit payment type code (e.g., AA, AB, AC, AD, AE).")
    zip_count_4w: int = Field(..., description="Applications within same zip code in last 4 weeks.")
    velocity_6h: float = Field(..., description="Average applications per hour over last 6 hours.")
    velocity_24h: float = Field(..., description="Average applications per hour over last 24 hours.")
    velocity_4w: float = Field(..., description="Average applications per hour over last 4 weeks.")
    bank_branch_count_8w: int = Field(..., description="Applications at same bank branch in last 8 weeks.")
    date_of_birth_distinct_emails_4w: int = Field(
        ..., description="Distinct emails for same date of birth in last 4 weeks."
    )
    employment_status: str = Field(..., description="Employment status code (e.g., CA, CB, CC, CD, CE, CF, CG).")
    credit_risk_score: int = Field(..., description="Internal credit risk score.")
    email_is_free: int = Field(..., ge=0, le=1, description="1 if free email provider, 0 otherwise.")
    housing_status: str = Field(..., description="Housing status code (e.g., BA, BB, BC, BD, BE, BF, BG).")
    phone_home_valid: int = Field(..., ge=0, le=1, description="1 if home phone is valid, 0 otherwise.")
    phone_mobile_valid: int = Field(..., ge=0, le=1, description="1 if mobile phone is valid, 0 otherwise.")
    bank_months_count: Optional[float] = Field(
        default=None,
        description="Age of previous bank account in months. Optional; null or -1 is treated as missing.",
    )
    has_other_cards: int = Field(..., ge=0, le=1, description="1 if applicant has other cards at same bank, 0 otherwise.")
    proposed_credit_limit: float = Field(..., description="Proposed credit limit for the application.")
    foreign_request: int = Field(..., ge=0, le=1, description="1 if originated from a foreign country, 0 otherwise.")
    source: str = Field(..., description="Application channel (INTERNET or TELEAPP).")
    session_length_in_minutes: Optional[float] = Field(
        default=None,
        description="Online session duration in minutes. Optional; null or -1 is treated as missing.",
    )
    device_os: str = Field(..., description="Operating system of device (linux, windows, macintosh, x11, other).")
    keep_alive_session: int = Field(..., ge=0, le=1, description="1 if user selected keep-alive session, 0 otherwise.")
    device_distinct_emails_8w: Optional[float] = Field(
        default=None,
        description="Distinct emails on same device in last 8 weeks. Optional; null or -1 is treated as missing.",
    )


class PredictResponse(BaseModel):
    """Case A fraud prediction response matching MLops 3 specification."""

    model_name: str = Field(..., example="fraud-hgb")
    model_version: str = Field(..., example="39a31894a7ab")
    fraud_score: float = Field(..., example=0.07400914622519926)
    is_fraud: bool = Field(..., example=False)
    threshold: float = Field(..., example=0.05355479279979993)


class HealthResponse(BaseModel):
    """Service health and loaded model metadata response."""

    status: str = Field(..., example="ok")
    model_name: str = Field(..., example="fraud-hgb")
    model_version: str = Field(..., example="39a31894a7ab")
    model_loaded: bool = Field(..., example=True)
    features_count: int = Field(..., example=29)
    threshold: float = Field(..., example=0.05355479279979993)
