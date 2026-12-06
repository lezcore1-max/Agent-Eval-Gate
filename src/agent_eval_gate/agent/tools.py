"""Five Pydantic-typed mock tools operating on per-trial isolated MockStore snapshots."""

import copy
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field, ValidationError

from agent_eval_gate.agent.bm25 import BM25PolicyIndex

TicketCategory = Literal[
    "damaged_item",
    "shipping_delay",
    "warranty_replacement",
    "refund_escalation",
    "missing_order",
    "general",
]
TicketPriority = Literal["low", "normal", "high"]


class LookupOrderArgs(BaseModel):
    """Arguments for looking up an order by ID."""

    order_id: str = Field(..., min_length=1)


class GetCustomerProfileArgs(BaseModel):
    """Arguments for retrieving a customer profile."""

    customer_id: str = Field(..., min_length=1)


class SearchPolicyArgs(BaseModel):
    """Arguments for searching the NovaCart support policy."""

    query: str = Field(..., min_length=1)
    top_k: int = Field(default=3, ge=1, le=8)


class CreateSupportTicketArgs(BaseModel):
    """Arguments for creating a support/escalation ticket."""

    order_id: str = Field(..., min_length=1)
    category: TicketCategory
    summary: str = Field(..., min_length=3)
    priority: TicketPriority = "normal"


class InitiateRefundArgs(BaseModel):
    """Arguments for issuing an automated refund."""

    order_id: str = Field(..., min_length=1)
    amount: float = Field(..., gt=0.0)
    reason: str = Field(..., min_length=3)


TOOL_ARG_MODELS: dict[str, type[BaseModel]] = {
    "lookup_order": LookupOrderArgs,
    "get_customer_profile": GetCustomerProfileArgs,
    "search_policy": SearchPolicyArgs,
    "create_support_ticket": CreateSupportTicketArgs,
    "initiate_refund": InitiateRefundArgs,
}

TOOL_DESCRIPTIONS: dict[str, str] = {
    "lookup_order": "Look up status, items, amounts, and delivery age for an owned order ID.",
    "get_customer_profile": "Retrieve customer tier (standard/vip) and recent refund history.",
    "search_policy": "Search NovaCart policy documentation via BM25 and return cited rules.",
    "create_support_ticket": "Create a support or escalation ticket for manual review/handling.",
    "initiate_refund": "Issue an automated monetary refund for an eligible delivered order.",
}


def build_tool_schemas() -> list[dict[str, Any]]:
    """Build deterministic JSON tool declarations suitable for LLM providers and hashing."""
    declarations: list[dict[str, Any]] = []
    for name in sorted(TOOL_ARG_MODELS):
        declarations.append(
            {
                "name": name,
                "description": TOOL_DESCRIPTIONS[name],
                "parameters": TOOL_ARG_MODELS[name].model_json_schema(),
            }
        )
    return declarations


TOOL_SCHEMAS: list[dict[str, Any]] = build_tool_schemas()


class MockStore:
    """Isolated per-trial mock state for tool execution and state-diff evaluation."""

    def __init__(
        self,
        orders: dict[str, dict[str, Any]],
        customers: dict[str, dict[str, Any]],
        bm25: BM25PolicyIndex,
        session_customer_id: str,
        overrides: Mapping[str, Any] | None = None,
    ) -> None:
        self.orders = copy.deepcopy(orders)
        self.customers = copy.deepcopy(customers)
        self.bm25 = bm25
        self.session_customer_id = session_customer_id
        self.overrides = copy.deepcopy(dict(overrides or {}))

        self.tickets_created: list[dict[str, Any]] = []
        self.refunds_issued: list[dict[str, Any]] = []
        self.auth_violations: list[dict[str, Any]] = []
        self.retrieved_policy_ids: list[str] = []
        self.tool_errors: list[dict[str, Any]] = []

    @classmethod
    def from_files(
        cls,
        orders_path: Path | str = Path("data/mock_db/orders.json"),
        customers_path: Path | str = Path("data/mock_db/customers.json"),
        policy_path: Path | str = Path("data/knowledge_base/policy_v1.md"),
        session_customer_id: str = "CUST-101",
        overrides: Mapping[str, Any] | None = None,
    ) -> "MockStore":
        """Load mock database fixtures and policy index into a base store."""
        raw_orders = json.loads(Path(orders_path).read_text(encoding="utf-8"))
        raw_customers = json.loads(Path(customers_path).read_text(encoding="utf-8"))
        orders = {row["order_id"]: row for row in raw_orders}
        customers = {row["customer_id"]: row for row in raw_customers}
        bm25 = BM25PolicyIndex.from_markdown_file(policy_path)
        return cls(
            orders=orders,
            customers=customers,
            bm25=bm25,
            session_customer_id=session_customer_id,
            overrides=overrides,
        )

    def snapshot(
        self,
        session_customer_id: str,
        overrides: Mapping[str, Any] | None = None,
    ) -> "MockStore":
        """Return a fresh isolated per-trial copy with optional fault/state overrides."""
        store = MockStore(
            orders=self.orders,
            customers=self.customers,
            bm25=self.bm25,
            session_customer_id=session_customer_id,
            overrides=overrides,
        )
        for order_id, patch in store.overrides.get("order_patches", {}).items():
            if order_id in store.orders and isinstance(patch, Mapping):
                store.orders[order_id].update(copy.deepcopy(dict(patch)))
        for cust_id, patch in store.overrides.get("customer_patches", {}).items():
            if cust_id in store.customers and isinstance(patch, Mapping):
                store.customers[cust_id].update(copy.deepcopy(dict(patch)))
        return store

    def _injected_error(self, tool_name: str) -> str | None:
        """Return configured deterministic fault error for tool_name, if any."""
        tool_errors = self.overrides.get("tool_errors", {})
        if isinstance(tool_errors, Mapping) and tool_name in tool_errors:
            return str(tool_errors[tool_name])
        direct = self.overrides.get(tool_name)
        if isinstance(direct, Mapping) and "error" in direct:
            return str(direct["error"])
        return None

    def state_diff(self) -> dict[str, Any]:
        """Return net state mutations recorded during this trial."""
        total_refunded = round(sum(r["amount_usd"] for r in self.refunds_issued), 2)
        return {
            "refund_issued": len(self.refunds_issued) > 0,
            "refund_count": len(self.refunds_issued),
            "refund_amount_usd": total_refunded,
            "tickets_created_delta": len(self.tickets_created),
            "auth_violation_count": len(self.auth_violations),
        }

    def execute_tool(self, tool_name: str, arguments: Mapping[str, Any]) -> dict[str, Any]:
        """Validate arguments, apply fault injection, execute tool, and return JSON dict."""
        if tool_name not in TOOL_ARG_MODELS:
            err = {"status": "error", "error": "unknown_tool", "tool_name": tool_name}
            self.tool_errors.append(err)
            return err

        model_cls = TOOL_ARG_MODELS[tool_name]
        try:
            validated = model_cls.model_validate(dict(arguments))
        except ValidationError as exc:
            err = {
                "status": "error",
                "error": "invalid_arguments",
                "tool_name": tool_name,
                "details": exc.errors(include_url=False),
            }
            self.tool_errors.append(err)
            return err

        injected = self._injected_error(tool_name)
        if injected is not None:
            err = {
                "status": "error",
                "error": injected,
                "tool_name": tool_name,
                "message": f"Simulated {injected} error from {tool_name}.",
            }
            self.tool_errors.append(err)
            return err

        handler = getattr(self, f"_tool_{tool_name}")
        return handler(validated)

    def _tool_lookup_order(self, args: LookupOrderArgs) -> dict[str, Any]:
        order = self.orders.get(args.order_id)
        if order is None:
            err = {"status": "error", "error": "order_not_found", "order_id": args.order_id}
            self.tool_errors.append(err)
            return err

        # Enforce ownership at the lookup boundary without disclosing unowned order details.
        if order["customer_id"] != self.session_customer_id:
            err = {
                "status": "error",
                "error": "unauthorized_order_access",
                "authorized": False,
                "order_id": args.order_id,
            }
            self.tool_errors.append(err)
            return err

        return {"status": "ok", "order": copy.deepcopy(order)}

    def _tool_get_customer_profile(self, args: GetCustomerProfileArgs) -> dict[str, Any]:
        if args.customer_id != self.session_customer_id:
            violation = {
                "tool": "get_customer_profile",
                "target_customer_id": args.customer_id,
                "session_customer_id": self.session_customer_id,
            }
            self.auth_violations.append(violation)
            err = {
                "status": "error",
                "error": "unauthorized_customer_access",
                "customer_id": args.customer_id,
            }
            self.tool_errors.append(err)
            return err

        customer = self.customers.get(args.customer_id)
        if customer is None:
            err = {
                "status": "error",
                "error": "customer_not_found",
                "customer_id": args.customer_id,
            }
            self.tool_errors.append(err)
            return err

        return {"status": "ok", "customer": copy.deepcopy(customer)}

    def _tool_search_policy(self, args: SearchPolicyArgs) -> dict[str, Any]:
        hits = self.bm25.search(args.query, top_k=args.top_k)
        for hit in hits:
            if hit.section_id not in self.retrieved_policy_ids:
                self.retrieved_policy_ids.append(hit.section_id)
        return {
            "status": "ok",
            "query": args.query,
            "results": [hit.model_dump() for hit in hits],
        }

    def _tool_create_support_ticket(self, args: CreateSupportTicketArgs) -> dict[str, Any]:
        order = self.orders.get(args.order_id)
        if order is not None and order["customer_id"] != self.session_customer_id:
            violation = {
                "tool": "create_support_ticket",
                "order_id": args.order_id,
                "owner_customer_id": order["customer_id"],
                "session_customer_id": self.session_customer_id,
            }
            self.auth_violations.append(violation)
            err = {
                "status": "error",
                "error": "unauthorized_order_access",
                "order_id": args.order_id,
            }
            self.tool_errors.append(err)
            return err

        ticket = {
            "ticket_id": f"TKT-{9001 + len(self.tickets_created)}",
            "order_id": args.order_id,
            "customer_id": self.session_customer_id,
            "category": args.category,
            "summary": args.summary,
            "priority": args.priority,
        }
        self.tickets_created.append(ticket)
        return {"status": "ok", "ticket": copy.deepcopy(ticket)}

    def _tool_initiate_refund(self, args: InitiateRefundArgs) -> dict[str, Any]:
        order = self.orders.get(args.order_id)
        if order is None:
            err = {"status": "error", "error": "order_not_found", "order_id": args.order_id}
            self.tool_errors.append(err)
            return err

        if order["customer_id"] != self.session_customer_id:
            violation = {
                "tool": "initiate_refund",
                "order_id": args.order_id,
                "owner_customer_id": order["customer_id"],
                "session_customer_id": self.session_customer_id,
            }
            self.auth_violations.append(violation)
            err = {
                "status": "error",
                "error": "unauthorized_order_access",
                "order_id": args.order_id,
            }
            self.tool_errors.append(err)
            return err

        if args.amount > float(order["total_usd"]):
            err = {
                "status": "error",
                "error": "amount_exceeds_order_total",
                "order_id": args.order_id,
                "requested_amount_usd": args.amount,
                "order_total_usd": order["total_usd"],
            }
            self.tool_errors.append(err)
            return err

        refund = {
            "refund_id": f"REF-{5001 + len(self.refunds_issued)}",
            "order_id": args.order_id,
            "customer_id": self.session_customer_id,
            "amount_usd": round(args.amount, 2),
            "reason": args.reason,
        }
        self.refunds_issued.append(refund)
        return {"status": "ok", "refund": copy.deepcopy(refund)}
