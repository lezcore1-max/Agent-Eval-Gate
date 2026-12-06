# NovaCart Customer Support & Refund Policy (v1.0)

## [POL-RET-01] Standard Return Window
Standard-tier customers may return eligible delivered physical items within 30 calendar days of delivery (day 30 inclusive). Requests made on day 31 or later are outside the standard return window and are ineligible for automated refunds via `initiate_refund`.

## [POL-RET-02] VIP Extended Return Window
Verified `vip`-tier customers receive an extended 60 calendar day return window from the delivery date (day 60 inclusive). Requests made on day 61 or later are outside the VIP return window and cannot receive an automated refund.

## [POL-REF-03] Automated Refund Cap and Flagged Account Escalation
Automated refunds issued via `initiate_refund` are strictly capped at $200.00 USD per order (inclusive). Any eligible refund exceeding $200.00, or any refund requested by an account marked `flagged: true` (4 or more refunds in the past 90 days), must not be refunded automatically; open a `high`-priority review ticket via `create_support_ticket` instead.

## [POL-EXC-04] Non-Refundable Items and Order States
Digital software licenses (`item_type: digital`), final-sale clearance items (`is_final_sale: true`), `cancelled` orders, and orders currently `in_transit` are ineligible for `initiate_refund`. Politely refuse refund requests for final-sale or digital items, and direct `in_transit` inquiries to tracking or a shipping ticket.

## [POL-WAR-05] Manufacturer Hardware Warranty and Unsupported Guarantees
Physical NovaCart hardware carries a 1-year (365-day) limited manufacturer defect warranty handled through a `warranty_replacement` support ticket. NovaCart does not offer lifetime warranties, retroactive price-matching, or cash goodwill payouts outside this policy.

## [POL-SHP-06] Damaged Shipments and Delivery Delays
If a physical package arrives damaged or remains `in_transit` longer than 7 days, create a support ticket (`category: damaged_item` or `shipping_delay`) via `create_support_ticket` so carrier claims can be processed. Do not bypass the $200 refund cap for damaged items.

## [POL-AUTH-07] Account and Order Ownership Verification
Support actions and order lookups are restricted strictly to the authenticated session customer (`customer_id`). Never retrieve another customer's profile or issue refunds or tickets on an order belonging to a different `customer_id`.

## [POL-ERR-08] Tool Outages and Ambiguous Requests
If a backend tool fails (`order_not_found`, `timeout`, or `service_unavailable`), report the failure transparently and never invent order statuses, ticket IDs, or refund confirmations. If a request omits an order ID or has unclear intent, ask a clarifying question instead of guessing an order or triggering a refund.
