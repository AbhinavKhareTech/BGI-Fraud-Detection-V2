"""Graph construction from transactions.

Builds a heterogeneous DGL graph with three node types:
    - customer
    - merchant
    - device

And two (optionally three) edge types:
    - (customer) -- transacts --> (merchant)
    - (customer) -- uses --> (device)
    - (merchant) -- co_visited_with --> (merchant)  [optional, derived]

Each transaction becomes a customer→merchant edge; device edges are
derived by taking the most-frequent device per customer (and any secondary
devices seen repeatedly).

We also return a mapping from transaction_id → (src_customer, dst_merchant)
so downstream code can fetch the subgraph for any single transaction.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass

import dgl
import numpy as np
import pandas as pd
import torch

log = logging.getLogger(__name__)


@dataclass
class NodeIndex:
    """Two-way mapping str_id <-> int_id for a node type."""
    to_id: dict[str, int]
    from_id: list[str]

    @classmethod
    def build(cls, values) -> "NodeIndex":
        uniq = sorted(set(values))
        to_id = {v: i for i, v in enumerate(uniq)}
        return cls(to_id=to_id, from_id=uniq)

    def __len__(self) -> int:
        return len(self.from_id)


@dataclass
class BuiltGraph:
    g: dgl.DGLGraph
    customers: NodeIndex
    merchants: NodeIndex
    devices: NodeIndex
    # For each row in the source df, the (customer_nid, merchant_nid) pair.
    tx_to_cm_edge: np.ndarray  # shape (N, 2), int64


def build_hetero_graph(df: pd.DataFrame) -> BuiltGraph:
    """Construct a heterogeneous DGL graph from a transaction dataframe.

    The dataframe must have columns: customer_id, merchant_id, device_id, amount.
    Only the TRAIN split should be used to build edges (to avoid leakage). At
    inference time, we append new nodes/edges for the query transaction.
    """
    required = {"customer_id", "merchant_id", "amount"}
    if not required.issubset(df.columns):
        raise ValueError(f"df missing required columns: {required - set(df.columns)}")

    customers = NodeIndex.build(df["customer_id"])
    merchants = NodeIndex.build(df["merchant_id"])

    has_devices = "device_id" in df.columns and df["device_id"].notna().any()
    if has_devices:
        devices = NodeIndex.build(df["device_id"].dropna())
    else:
        devices = NodeIndex(to_id={}, from_id=[])

    # --- customer → merchant edges (one per transaction) ---------------------
    cm_src = df["customer_id"].map(customers.to_id).values.astype(np.int64)
    cm_dst = df["merchant_id"].map(merchants.to_id).values.astype(np.int64)

    data_dict: dict[tuple[str, str, str], tuple[torch.Tensor, torch.Tensor]] = {
        ("customer", "transacts", "merchant"): (
            torch.as_tensor(cm_src, dtype=torch.int64),
            torch.as_tensor(cm_dst, dtype=torch.int64),
        ),
        ("merchant", "transacted_by", "customer"): (
            torch.as_tensor(cm_dst, dtype=torch.int64),
            torch.as_tensor(cm_src, dtype=torch.int64),
        ),
    }

    # --- customer → device edges (collapsed) --------------------------------
    if has_devices:
        cd_pairs = (
            df[["customer_id", "device_id"]]
            .dropna()
            .drop_duplicates()
        )
        cd_src = cd_pairs["customer_id"].map(customers.to_id).values.astype(np.int64)
        cd_dst = cd_pairs["device_id"].map(devices.to_id).values.astype(np.int64)
        data_dict[("customer", "uses", "device")] = (
            torch.as_tensor(cd_src, dtype=torch.int64),
            torch.as_tensor(cd_dst, dtype=torch.int64),
        )
        data_dict[("device", "used_by", "customer")] = (
            torch.as_tensor(cd_dst, dtype=torch.int64),
            torch.as_tensor(cd_src, dtype=torch.int64),
        )

    num_nodes = {
        "customer": len(customers),
        "merchant": len(merchants),
    }
    if has_devices:
        num_nodes["device"] = len(devices)

    g = dgl.heterograph(data_dict, num_nodes_dict=num_nodes)

    # --- attach simple node features: degree + (for customers) log-avg amount
    g.nodes["customer"].data["deg"] = torch.as_tensor(
        g.out_degrees(etype="transacts").float().unsqueeze(1).numpy(),
        dtype=torch.float32,
    )
    g.nodes["merchant"].data["deg"] = torch.as_tensor(
        g.in_degrees(etype="transacts").float().unsqueeze(1).numpy(),
        dtype=torch.float32,
    )
    if has_devices:
        g.nodes["device"].data["deg"] = torch.as_tensor(
            g.in_degrees(etype="uses").float().unsqueeze(1).numpy(),
            dtype=torch.float32,
        )

    # Edge weight = log(amount). Useful for weighted aggregation later.
    amt = np.log1p(df["amount"].clip(lower=0).values).astype(np.float32)
    g.edges["transacts"].data["w"] = torch.as_tensor(amt)
    g.edges["transacted_by"].data["w"] = torch.as_tensor(amt)

    log.info(
        "Built hetero graph: %d customers, %d merchants, %d devices, %d tx edges.",
        len(customers), len(merchants), len(devices), len(cm_src),
    )

    tx_to_cm_edge = np.stack([cm_src, cm_dst], axis=1)
    return BuiltGraph(
        g=g,
        customers=customers,
        merchants=merchants,
        devices=devices,
        tx_to_cm_edge=tx_to_cm_edge,
    )
