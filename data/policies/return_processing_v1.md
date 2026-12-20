---
doc_key: return_processing
version: v1
category: returns
effective_from: 2026-01-01T00:00:00Z
effective_to: null
---

# Return Processing Policy (v1)

## section_1
**Return Lifecycle & Warehouse Receipt**

Returns progress through `requested`, `approved`, `received`, or `rejected`. An order is only considered physically returned once warehouse intake records `received_at` and updates the return status to `received`.

## section_2
**Warehouse Inspection Standards**

Warehouse staff inspect returned items for completeness, serial match, and condition. Returns with `inspection_passed = false` or status `rejected` are ineligible for standard automated refund proposals and require human review.
