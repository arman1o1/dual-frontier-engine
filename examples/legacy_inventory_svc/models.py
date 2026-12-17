"""Legacy untyped dict-based inventory models."""


def make_item(sku, name, qty, price_cents):
    if not sku or not isinstance(sku, str):
        raise ValueError("sku must be a non-empty string")
    if qty < 0:
        raise ValueError("qty must be non-negative")
    if price_cents < 0:
        raise ValueError("price_cents must be non-negative")
    return {
        "sku": sku.strip().upper(),
        "name": str(name).strip(),
        "qty": int(qty),
        "price_cents": int(price_cents),
    }


def total_value_cents(item):
    return item["qty"] * item["price_cents"]
