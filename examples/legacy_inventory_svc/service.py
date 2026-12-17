"""Legacy synchronous inventory service layer."""

from models import total_value_cents
from store import InventoryStore


class InventoryService:
    def __init__(self, store=None):
        self.store = store or InventoryStore()

    def restock(self, sku, name, delta_qty, price_cents):
        if delta_qty <= 0:
            raise ValueError("delta_qty must be positive")
        existing = self.store.get(sku)
        new_qty = (existing["qty"] if existing else 0) + delta_qty
        return self.store.upsert(sku, name, new_qty, price_cents)

    def reserve(self, sku, qty):
        if qty <= 0:
            raise ValueError("qty must be positive")
        existing = self.store.get(sku)
        if not existing or existing["qty"] < qty:
            raise ValueError("insufficient stock")
        return self.store.upsert(
            existing["sku"],
            existing["name"],
            existing["qty"] - qty,
            existing["price_cents"],
        )

    def valuation_cents(self):
        return sum(total_value_cents(item) for item in self.store.list_all())
