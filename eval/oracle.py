"""Computable ground-truth oracle directly over catalog.json + enriched fields."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Set, Tuple

from nushop.catalog_enrichment import enrich_product
from nushop.catalog_search import (
    compute_category_medians,
    normalize_constraints_for_catalog,
    variant_matches_hard,
)
from nushop.config import CATALOG_PATH
from nushop.models import EnrichedProduct, HardConstraints


class CatalogOracle:
    """Enumerates exact qualifying SKUs and checks price/stock grounding against raw catalog.json."""

    def __init__(self, catalog_path: Path = CATALOG_PATH) -> None:
        raw = json.loads(catalog_path.read_text(encoding="utf-8"))
        self.raw_variant_map: Dict[Tuple[str, str], Tuple[int, int]] = {}
        for p in raw:
            for v in p["variants"]:
                self.raw_variant_map[(p["product_id"], v["sku"])] = (int(v["price"]), int(v["stock"]))

        self.products: List[EnrichedProduct] = [enrich_product(p) for p in raw]
        self.medians = compute_category_medians(self.products)

    def qualifying_variants(
        self,
        constraints: HardConstraints,
        in_stock_only: bool = True,
        avoid_flashy: bool = False,
    ) -> Set[Tuple[str, str]]:
        norm = normalize_constraints_for_catalog(constraints)
        hits: Set[Tuple[str, str]] = set()
        for p in self.products:
            for v in p.variants:
                if variant_matches_hard(
                    p,
                    v,
                    norm,
                    in_stock_only=in_stock_only,
                    category_medians=self.medians,
                    avoid_flashy=avoid_flashy,
                ):
                    hits.add((p.product_id, v.sku))
        return hits

    def qualifying_skus(
        self,
        constraints: HardConstraints,
        in_stock_only: bool = True,
        avoid_flashy: bool = False,
    ) -> Set[str]:
        return {sku for _, sku in self.qualifying_variants(constraints, in_stock_only, avoid_flashy)}

    def qualifying_product_ids(
        self,
        constraints: HardConstraints,
        in_stock_only: bool = True,
        avoid_flashy: bool = False,
    ) -> Set[str]:
        norm = normalize_constraints_for_catalog(constraints)
        hits: Set[str] = set()
        for p in self.products:
            for v in p.variants:
                if variant_matches_hard(
                    p,
                    v,
                    norm,
                    in_stock_only=in_stock_only,
                    category_medians=self.medians,
                    avoid_flashy=avoid_flashy,
                ):
                    hits.add(p.product_id)
                    break
        return hits

    def verify_grounding(self, product_id: str, sku: str, reported_price: int, reported_stock: int) -> bool:
        truth = self.raw_variant_map.get((product_id, sku))
        if truth is None:
            return False
        return truth == (reported_price, reported_stock)
