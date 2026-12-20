---
doc_key: refund_policy
version: v2
category: refund
effective_from: 2026-01-01T00:00:00Z
effective_to: null
---

# Refund Policy (v2 - Active)

## section_1
**Mandatory Refund Eligibility Requirements**

A refund can only be issued when the order belongs to the authenticated customer, its return has status `received`, warehouse inspection has passed (`inspection_passed = true`), and there is positive remaining refundable balance (`paid_amount_minor - already_refunded_minor > 0`).

## section_2
**Human Reviewer Approval & Execution Guardrails**

All eligible refunds require explicit human reviewer approval before any payment execution occurs. Support agents may only propose `request_refund_approval` for the verified refundable amount and must never claim a refund has already been issued.
