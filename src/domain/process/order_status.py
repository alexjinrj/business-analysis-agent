"""Single source of truth for how an order's CSV ``status`` places it on a process node."""

from __future__ import annotations

SALES_STATUS_TO_NODE: dict[str, str] = {
    "open": "receive_order",
    "credit_review": "review_credit",
    "approved": "approve_order",
    "backlog": "allocate_inventory",
    "picking": "pick_and_pack",
    "shipped": "ship_goods",
    "invoiced": "record_customer_invoice",
    "paid": "collect_customer_payment",
}

PURCHASE_STATUS_TO_NODE: dict[str, str] = {
    "evaluating": "evaluate_reorder",
    "open": "place_purchase_order",
    "ordered": "wait_for_supplier_delivery",
    "received": "receive_goods",
    "invoiced": "record_supplier_invoice",
    "paid": "pay_supplier",
}

# Statuses that mean the order's step itself is finished (its effects are in the data), so a
# simulation continues with the next step. Every other status means the step is still to do:
# "open" is an order not yet received, "backlog" one waiting for stock.
SALES_STEP_DONE_STATUSES = frozenset({"approved", "shipped", "invoiced", "paid"})
PURCHASE_STEP_DONE_STATUSES = frozenset({"received", "invoiced", "paid"})

# Goods have left (sales) or arrived (purchases): an order in one of these is not open demand
# or supply any more, and cannot be overdue.
SALES_FULFILLED_STATUSES = frozenset({"shipped", "invoiced", "paid"})
PURCHASE_RECEIVED_STATUSES = frozenset({"received", "invoiced", "paid"})

SALES_NODE_TO_STATUS = {node: status for status, node in SALES_STATUS_TO_NODE.items()}
PURCHASE_NODE_TO_STATUS = {node: status for status, node in PURCHASE_STATUS_TO_NODE.items()}


def status_to_node(*, is_sales: bool) -> dict[str, str]:
    return SALES_STATUS_TO_NODE if is_sales else PURCHASE_STATUS_TO_NODE


def step_done_statuses(object_type: str) -> frozenset[str]:
    return SALES_STEP_DONE_STATUSES if object_type == "sales_order" else PURCHASE_STEP_DONE_STATUSES
