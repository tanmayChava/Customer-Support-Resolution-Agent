import uuid
from dataclasses import dataclass

from fastapi import Depends, Header, HTTPException, status
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import get_settings
from app.db.session import get_db
from app.models.customer import Customer

ALLOWED_REVIEWER_ROLES = frozenset(
    {
        "reviewer",
        "refund_reviewer",
        "support_reviewer",
        "refund_supervisor",
        "supervisor",
        "admin",
    }
)


@dataclass(frozen=True, slots=True)
class ReviewerPrincipal:
    """Authenticated human reviewer identity and verified role."""

    reviewer_id: str
    role: str


async def _is_customer_identifier(db: AsyncSession, candidate: str) -> bool:
    """Return True if candidate matches an existing Customer UUID or email."""
    cleaned = candidate.strip()
    if not cleaned:
        return False
    try:
        customer_uuid = uuid.UUID(cleaned)
        stmt = select(Customer.id).where(Customer.id == customer_uuid)
    except ValueError:
        stmt = select(Customer.id).where(Customer.email == cleaned)
    return (await db.execute(stmt)).scalar_one_or_none() is not None


async def get_authenticated_reviewer(
    x_reviewer_subject: str | None = Header(
        default=None, alias="X-Reviewer-Subject"
    ),
    x_reviewer_role: str | None = Header(
        default=None, alias="X-Reviewer-Role"
    ),
    x_customer_subject: str | None = Header(
        default=None, alias="X-Customer-Subject"
    ),
    db: AsyncSession = Depends(get_db),
) -> ReviewerPrincipal:
    """Verify X-Reviewer-Subject role and reject customer tokens with 403."""
    if not x_reviewer_subject or not x_reviewer_subject.strip():
        if x_customer_subject and x_customer_subject.strip():
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Customer tokens are not permitted for reviewer actions",
            )
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing X-Reviewer-Subject header",
        )

    subject = x_reviewer_subject.strip()
    if await _is_customer_identifier(db, subject):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Customer tokens are not permitted for reviewer actions",
        )

    settings = get_settings()
    reviewer_id: str
    role: str

    if subject in settings.REVIEWER_SUBJECTS:
        reviewer_id = subject
        role = settings.REVIEWER_SUBJECTS[subject].strip().lower()
    elif ":" in subject:
        raw_role, _, raw_id = subject.partition(":")
        role = raw_role.strip().lower()
        reviewer_id = raw_id.strip()
        if role == "customer":
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Customer tokens are not permitted for reviewer actions",
            )
        if not reviewer_id:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Invalid X-Reviewer-Subject format",
            )
    elif x_reviewer_role and x_reviewer_role.strip():
        reviewer_id = subject
        role = x_reviewer_role.strip().lower()
    else:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Reviewer role could not be verified",
        )

    if role == "customer" or role not in ALLOWED_REVIEWER_ROLES:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail=f"Role {role!r} is not authorized for reviewer actions",
        )

    if await _is_customer_identifier(db, reviewer_id):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Customer tokens are not permitted for reviewer actions",
        )

    return ReviewerPrincipal(reviewer_id=reviewer_id, role=role)
