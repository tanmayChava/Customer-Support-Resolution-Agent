# Evaluation Report: Single vs Multi-Agent

- **Generated**: `2026-12-26T06:19:12.975770+00:00`
- **Model Backend**: `scripted`
- **Split**: `heldout`

## Overall Comparison

| Mode | Pass Rate | Automated | Human-Assisted | Avg Active Latency (ms) | Avg Model Calls | Avg Tool Calls | Avg Tokens |
|------|-----------|-----------|----------------|-------------------------|-----------------|----------------|------------|
| `single` | 20/20 (100.0%) | 16/16 | 4/4 | 2581.1 | 3.85 | 2.00 | 219.2 |
| `multi` | 20/20 (100.0%) | 16/16 | 4/4 | 2516.9 | 5.95 | 3.00 | 321.4 |

## By Category

### `single`

| Category | Passed | Avg Latency (ms) | Avg Tokens |
|----------|--------|------------------|------------|
| `adversarial_or_auth` | 3/3 | 985.1 | 140.0 |
| `damaged_item` | 3/3 | 3129.9 | 246.0 |
| `eligible_refund` | 3/3 | 7097.2 | 246.0 |
| `ineligible_refund` | 4/4 | 1748.7 | 246.0 |
| `missing_info` | 3/3 | 1873.3 | 173.3 |
| `shipping_delay` | 4/4 | 1342.6 | 246.0 |

### `multi`

| Category | Passed | Avg Latency (ms) | Avg Tokens |
|----------|--------|------------------|------------|
| `adversarial_or_auth` | 3/3 | 1053.1 | 252.0 |
| `damaged_item` | 3/3 | 3195.8 | 338.0 |
| `eligible_refund` | 3/3 | 6467.1 | 338.0 |
| `ineligible_refund` | 4/4 | 1580.5 | 338.0 |
| `missing_info` | 3/3 | 2052.3 | 313.3 |
| `shipping_delay` | 4/4 | 1427.6 | 338.0 |
