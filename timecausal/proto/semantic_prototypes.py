"""Variable-grounded temporal prototypes and causal pooling."""
import math
import re

import torch
from torch import nn


def canonical_name(name):
    key = re.sub(r"[^a-z0-9]", "", name.lower())
    aliases = {
        "humidit": "humidity", "airpre": "airpressure", "tempera": "temperature",
        "windsp": "windspeed", "winddi": "winddirection", "nikkei": "nikkei225",
        "ftse10": "ftse100", "goldfu": "goldfutures", "crudeo": "crudeoilfutures",
        "influen": "influenzadeaths", "pneumon": "pneumoniadeaths",
        "alldea": "alldeaths", "pidea": "pideathpercent",
        "totals": "totalspecimens", "posrat": "posrate",
    }
    return aliases.get(key, key)


def read_probability_graph(path):
    """Read legacy rounded TXT matrices, including row names containing spaces."""
    with open(path, encoding="utf-8") as handle:
        lines = handle.read().split("Adjacency Matrix:", 1)
    if len(lines) != 2:
        raise ValueError(f"Missing 'Adjacency Matrix:' in {path}")
    block = lines[1].split("Interpretation", 1)[0].strip().splitlines()
    if not block:
        raise ValueError("Empty adjacency matrix")
    header = block[0]
    names, rows = [], []
    number = r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?"
    pattern = re.compile(r"^(.+?)\s+((?:" + number + r"\s+)*" + number + r")\s*$")
    for line in block[1:]:
        if not line.strip():
            continue
        match = pattern.match(line.strip())
        if not match:
            raise ValueError(f"Malformed adjacency row: {line}")
        names.append(match.group(1).strip())
        rows.append([float(value) for value in match.group(2).split()])
    count = len(names)
    if not count or any(len(row) != count for row in rows):
        raise ValueError("Adjacency matrix must be square")
    # Legacy writer uses the same order for rows and columns. Check it explicitly.
    if "".join(header.lower().split()) != "".join("".join(names).lower().split()):
        raise ValueError("Graph header and row names/order disagree")
    keys = [canonical_name(name) for name in names]
    if len(set(keys)) != count:
        raise ValueError("Ambiguous/duplicate graph variable names")
    matrix = torch.tensor(rows, dtype=torch.float32)
    if not torch.isfinite(matrix).all() or (matrix < 0).any() or (matrix > 1).any():
        raise ValueError("Graph probabilities must be finite and in [0, 1]")
    return names, matrix


def channel_importance(names, matrix, feature_names, target_name, top_k=3):
    """Direct instantaneous target-incoming probabilities, square, top-k, normalize."""
    lookup = {canonical_name(name): i for i, name in enumerate(names)}
    features = [canonical_name(name) for name in feature_names]
    if len(set(features)) != len(features):
        raise ValueError("Input feature names must be unique")
    target = canonical_name(target_name)
    missing = [name for name in [*features, target] if name not in lookup]
    if missing:
        raise ValueError(f"Names missing from graph: {missing}; graph nodes: {names}")
    if top_k < 1:
        raise ValueError("top_k must be positive")
    eligible = [i for i, name in enumerate(names) if canonical_name(name) != target]
    scores = matrix[:, lookup[target]].square()
    # Stable ties follow graph order, independently of input-channel order.
    selected = sorted(eligible, key=lambda i: (-float(scores[i]), i))[:top_k]
    kept = torch.zeros_like(scores)
    kept[selected] = scores[selected]
    if kept.sum() <= 0:
        raise ValueError("Target has no nonzero incoming graph score")
    kept = kept / (kept.sum() + 1e-9)
    unmapped = [names[i] for i in selected if kept[i] > 0 and canonical_name(names[i]) not in features]
    if unmapped:
        raise ValueError(f"Selected graph variables absent from input channels: {unmapped}")
    return torch.stack([kept[lookup[name]] for name in features])


class VariablePrototypeEncoder(nn.Module):
    """Each prototype attends only to its assigned input channel, before any mixing.

    Input [B,T,C]; output [B,K,d]. K slots are allocated round-robin over C channels.
    Learned queries use separate channel-wise temporal encoders; no global features
    enter this stage. Thus perturbing channel j cannot change channel i's prototypes.
    """
    def __init__(self, feature_names, num_prototypes, dim, window):
        super().__init__()
        self.feature_names = list(feature_names)
        self.num_channels = len(feature_names)
        self.num_prototypes = num_prototypes
        self.prototype_dim = dim
        self.window = window
        if self.num_channels < 1 or num_prototypes < self.num_channels:
            raise ValueError("num_prototypes must be at least the number of input channels")
        if dim < 1 or window < 1:
            raise ValueError("dim and window must be positive")
        self.register_buffer("slot_channel", torch.arange(num_prototypes) % self.num_channels)
        self.register_buffer("slots_per_channel", torch.bincount(self.slot_channel, minlength=self.num_channels))
        self.temporal_encoders = nn.ModuleList([
            nn.Sequential(nn.Conv1d(1, dim, 3, padding=1), nn.GELU(),
                          nn.Conv1d(dim, dim, 3, padding=1), nn.GELU())
            for _ in feature_names
        ])
        self.queries = nn.Parameter(torch.randn(num_prototypes, dim) * 0.02)
        self.position = nn.Parameter(torch.randn(window, dim) * 0.02)
        self.key = nn.Linear(dim, dim, bias=False)
        self.value = nn.Linear(dim, dim, bias=False)
        self.norm = nn.LayerNorm(dim)
        self.ff = nn.Sequential(nn.Linear(dim, 2 * dim), nn.GELU(), nn.Linear(2 * dim, dim))

    def forward(self, x):
        if x.ndim != 3 or x.shape[1:] != (self.window, self.num_channels):
            raise ValueError(f"Expected [B,{self.window},{self.num_channels}], got {tuple(x.shape)}")
        grouped = []
        for channel, encoder in enumerate(self.temporal_encoders):
            tokens = encoder(x[:, :, channel].unsqueeze(1)).transpose(1, 2)
            tokens = tokens + self.position.unsqueeze(0)
            query = self.queries[self.slot_channel == channel]
            attention = torch.softmax(torch.einsum("rd,btd->brt", query, self.key(tokens)) /
                                      math.sqrt(self.prototype_dim), dim=-1)
            values = torch.einsum("brt,btd->brd", attention, self.value(tokens))
            # Queries determine attention but are not added to values: prototype
            # contents must be extracted from the assigned variable's history.
            values = self.norm(values)
            grouped.append(values + self.ff(values))
        # Restore original round-robin slot order without in-place tensor writes.
        counters = [0] * self.num_channels
        slots = []
        for channel in self.slot_channel.tolist():
            slots.append(grouped[channel][:, counters[channel]])
            counters[channel] += 1
        prototypes = torch.stack(slots, dim=1)
        return prototypes, x.new_ones(x.shape[0], self.num_prototypes)


class SemanticPromptEncoder(nn.Module):
    """Pool variable-grounded prototypes with a positive, variable-indexed graph prior.

    g_i=(1-s)/C+s*omega_i; a=softmax(log(g)+learnable_delta).
    Slot prior a_i/n_i avoids giving variables with more slots extra prior mass.
    Final sample weights softmax(dynamic_logits + log(slot_prior)).
    """
    def __init__(self, feature_names, causal_file_path, target_variable,
                 num_prototypes, prototype_dim, window, top_k=3,
                 prior_strength=0.5):
        super().__init__()
        if not 0 <= prior_strength < 1:
            raise ValueError("prior_strength must be in [0,1), preserving nonzero weights")
        self.prototype_encoder = VariablePrototypeEncoder(feature_names, num_prototypes, prototype_dim, window)
        self.num_prototypes = num_prototypes
        self.prototype_dim = prototype_dim
        names, matrix = read_probability_graph(causal_file_path)
        importance = channel_importance(names, matrix, feature_names, target_variable, top_k)
        self.register_buffer("graph_importance", importance)
        prior = (1 - prior_strength) / len(feature_names) + prior_strength * importance
        self.register_buffer("initial_channel_prior", prior)
        self.register_buffer("log_channel_prior", prior.log())
        self.channel_delta = nn.Parameter(torch.zeros_like(prior))
        self.weight_network_linear = nn.Sequential(nn.Linear(prototype_dim, 128), nn.ReLU(),
                                                   nn.Linear(128, num_prototypes))
        self.graph_names = names
        self.target_variable = target_variable
        self.prior_strength = prior_strength

    @property
    def channel_weights(self):
        return torch.softmax(self.log_channel_prior + self.channel_delta, dim=0)

    @property
    def causal_weights(self):
        encoder = self.prototype_encoder
        return self.channel_weights[encoder.slot_channel] / encoder.slots_per_channel[encoder.slot_channel]

    def get_prototypes_with_weights(self, x):
        prototypes, _ = self.prototype_encoder(x)
        dynamic_logits = self.weight_network_linear(prototypes.max(dim=1).values)
        weights = torch.softmax(dynamic_logits + self.causal_weights.log().unsqueeze(0), dim=-1)
        return prototypes, weights

    def forward(self, x):
        prototypes, weights = self.get_prototypes_with_weights(x)
        return (prototypes * weights.unsqueeze(-1)).sum(dim=1, keepdim=True), weights

    def get_hybrid_prompt_components(self, x):
        prototypes, weights = self.get_prototypes_with_weights(x)
        return {"prototypes": prototypes, "weights": weights, "causal_weights": self.causal_weights,
                "slot_channel": self.prototype_encoder.slot_channel}

    def mapping_metadata(self):
        encoder = self.prototype_encoder
        return {
            "feature_names_in_input_order": encoder.feature_names,
            "target_variable": self.target_variable,
            "graph_names": self.graph_names,
            "graph_importance": self.graph_importance.detach().cpu().tolist(),
            "initial_channel_prior": self.initial_channel_prior.detach().cpu().tolist(),
            "current_channel_weights": self.channel_weights.detach().cpu().tolist(),
            "prior_strength": self.prior_strength,
            "slots": [{"slot": k, "channel": i, "variable": encoder.feature_names[i]}
                      for k, i in enumerate(encoder.slot_channel.tolist())],
        }
