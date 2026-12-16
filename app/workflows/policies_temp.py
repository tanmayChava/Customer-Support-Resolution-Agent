TEMP_POLICIES: dict[str, str] = {
    "refund_eligibility": (
        "A refund can only be issued when the order belongs to the authenticated customer, "
        "its return has been received and passed inspection, there is remaining refundable "
        "balance, and a human reviewer approves the refund."
    ),
    "order_status": (
        "Order delivery and tracking questions must be answered using live status from "
        "the shipping service API for the customer's verified order."
    ),
    "damaged_items": (
        "Claims involving damaged or defective items require customer photos and damage "
        "details before resolution, or must be escalated to a human specialist."
    ),
}
