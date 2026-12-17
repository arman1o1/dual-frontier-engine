"""Legacy synchronous in-memory inventory store."""

from models import make_item


class InventoryStore:
    def __init__(self):
        self._items = {}

    def upsert(self, sku, name, qty, price_cents):
        item = make_item(sku, name, qty, price_cents)
        self._items[item["sku"]] = item
        return item

    def get(self, sku):
        return self._items.get(sku.strip().upper())

    def delete(self, sku):
        return self._items.pop(sku.strip().upper(), None) is not None

    def list_all(self):
        return [self._items[k] for k in sorted(self._items)]
