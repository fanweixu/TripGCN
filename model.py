"""TripGCN and TripGCN-Occ for 12-step traffic flow forecasting."""

import math

import torch
from torch import nn
from torch.nn import functional as F

STEPS = 12
INTERVAL_SECONDS = 300
REFERENCE_KMH = 120.0
SLOTS_PER_DAY = 288


class InfoEmb(nn.Module):
    """Embed station identity, slot within a day and cyclic day index."""

    def __init__(self, nodes):
        super().__init__()
        self.spatial_emb = nn.Parameter(torch.empty(nodes, 3))
        self.daily_emb = nn.Parameter(torch.empty(SLOTS_PER_DAY, 32))
        self.weekly_emb = nn.Parameter(torch.empty(7, 32))
        for table in (self.spatial_emb, self.daily_emb, self.weekly_emb):
            nn.init.xavier_uniform_(table)

    def forward(self, x):
        stations = self.spatial_emb[None, :, None, :].expand(*x.shape[:3], -1)
        daily = self.daily_emb[x[..., 1].long()]
        weekly = self.weekly_emb[x[..., 2].long()]
        return torch.cat((x[..., :1], stations, daily, weekly), dim=-1)


class DSFIN(nn.Module):
    """Two gated short-term paths. [B,C,N,T] -> [B,N,T,C_out]."""

    def __init__(self, in_channels, out_channels):
        super().__init__()

        def temporal_conv(cin, cout):
            return nn.Conv2d(cin, cout, kernel_size=(1, 5), padding=(0, 2))

        self.initial_conv = temporal_conv(in_channels, 2 * out_channels)
        self.path1_conv_main = temporal_conv(out_channels, out_channels)
        self.path1_conv_gate = temporal_conv(out_channels, out_channels)
        self.path2_conv_main = temporal_conv(out_channels, out_channels)
        self.path2_conv_gate = temporal_conv(out_channels, out_channels)
        self.fusion_fc = nn.Linear(2 * out_channels, out_channels)

    def forward(self, x):
        initial = self.initial_conv(x)
        a, b = initial.chunk(2, dim=1)
        a = self.path1_conv_main(a) * torch.sigmoid(self.path1_conv_gate(a))
        b = self.path2_conv_main(b) * torch.sigmoid(self.path2_conv_gate(b))
        fused = F.relu(torch.cat((a, b), dim=1) + initial)
        return self.fusion_fc(fused.permute(0, 2, 3, 1))


class TemporalPreprocess(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv1d(STEPS, STEPS, 3, padding=1, groups=STEPS)
        self.norm = nn.LayerNorm(STEPS)

    def forward(self, x):
        return self.norm(self.conv(x).transpose(1, 2))


class AttentionLayer(nn.Module):
    """Unmasked ProbSparse self-attention over station tokens."""

    def __init__(self):
        super().__init__()
        self.n_heads = 4
        self.query_projection = nn.Linear(STEPS, STEPS)
        self.key_projection = nn.Linear(STEPS, STEPS)
        self.value_projection = nn.Linear(STEPS, STEPS)
        self.out_projection = nn.Linear(STEPS, STEPS)

    def forward(self, x):
        batch, nodes, width = x.shape
        heads = self.n_heads

        def project(layer):
            return layer(x).view(batch, nodes, heads, -1).transpose(1, 2)

        q = project(self.query_projection)
        k = project(self.key_projection)
        v = project(self.value_projection)

        # Keep the sample on the CPU RNG stream, including during evaluation.
        count = min(nodes, max(1, 5 * math.ceil(math.log(nodes))))
        sample = torch.randint(nodes, (nodes, count))
        sampled_scores = (q.unsqueeze(-2) @ k[:, :, sample, :].transpose(-2, -1)).squeeze(-2)
        priority = sampled_scores.amax(-1) - sampled_scores.sum(-1) / nodes
        chosen = priority.topk(count, sorted=False).indices
        index = (torch.arange(batch)[:, None, None], torch.arange(heads)[None, :, None], chosen)
        logits = (q[index] @ k.transpose(-2, -1)) * (1.0 / math.sqrt(width // heads))
        context = v.mean(dim=2, keepdim=True).expand_as(v).clone()
        context[index] = logits.softmax(-1) @ v
        output = context.transpose(1, 2).contiguous().view(batch, nodes, width)
        return self.out_projection(output)


class EncoderLayer(nn.Module):
    def __init__(self):
        super().__init__()
        self.attention = AttentionLayer()
        self.conv1 = nn.Conv1d(STEPS, STEPS, 1)
        self.conv2 = nn.Conv1d(STEPS, STEPS, 1)
        self.norm1 = nn.LayerNorm(STEPS)
        self.norm2 = nn.LayerNorm(STEPS)
        self.dropout = nn.Dropout(0.1)

    def forward(self, x):
        x = self.norm1(x + self.dropout(self.attention(x)))
        y = self.dropout(F.relu(self.conv1(x.transpose(1, 2))))
        return self.norm2(x + self.dropout(self.conv2(y).transpose(1, 2)))


class CongestionLearn(nn.Module):
    """Share an edge-level congestion estimate across the current microbatch."""

    def __init__(self):
        super().__init__()
        self.time_fusion = nn.Sequential(nn.Linear(STEPS, 1), nn.ReLU())

    def forward(self, flow):
        score = self.time_fusion(flow).mean(dim=0)
        return torch.sigmoid((score + score.T) / 2)


def travel_weight(distance, speed_kmh):
    """Occupancy prior [B,T,target,source]. A stationary source has zero reach."""
    reach = speed_kmh.unsqueeze(-2) * (INTERVAL_SECONDS * 1000 / 3600)
    return (1 - distance / reach.clamp_min(torch.finfo(reach.dtype).tiny)).clamp(0, 1)


class TripGraphConv(nn.Module):
    """Aggregate current and previous features, with separate residual weights."""

    def __init__(self, nodes):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(65, 32))
        self.weightMatrix = nn.Parameter(torch.zeros(nodes, nodes))
        self.weightMatrix2 = nn.Parameter(torch.zeros(nodes, nodes))
        bound = 1 / math.sqrt(self.weight.shape[1])
        nn.init.uniform_(self.weight, -bound, bound)

    def forward(self, x, adj, distance, speed):
        previous = torch.cat((x[:, :, :1], x[:, :, :-1]), dim=2)
        if speed.ndim == 2:
            # TripGCN uses a single [N,N] speed matrix for the microbatch.
            delay = distance / (speed * 1000 / 3600)
            alpha = (1 - delay / INTERVAL_SECONDS).clamp(0, 1)
            now = adj * (alpha + self.weightMatrix)
            prev = adj * (1 - alpha + self.weightMatrix2)
            weights = torch.cat((now, prev), dim=1)
            features = torch.cat((x, previous), dim=1).transpose(0, 1)
            mixed = torch.einsum("ij,jbtc->ibtc", weights, features).transpose(0, 1)
        else:
            # TripGCN-Occ uses source speeds [B,T,N]. Factor out alpha to
            # avoid materializing a second [B,T,N,N] matrix for 1 - alpha.
            alpha = travel_weight(distance, speed)
            now, prev = x.transpose(1, 2), previous.transpose(1, 2)
            mixed = (adj * alpha) @ (now - prev)
            mixed = mixed + (adj * self.weightMatrix) @ now
            mixed = mixed + (adj * (1 + self.weightMatrix2)) @ prev
            return F.relu(mixed @ self.weight).permute(0, 3, 2, 1)
        return F.relu(mixed @ self.weight).permute(0, 3, 1, 2)


class GLU(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = nn.Conv2d(64, 128, kernel_size=1)

    def forward(self, x):
        lhs, rhs = self.linear(x).chunk(2, dim=1)
        return lhs * torch.sigmoid(rhs)


class GFS(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = nn.Conv2d(64, 64, kernel_size=1)
        self.glu = GLU()

    def forward(self, x):
        return self.glu(self.fc(x))


class _Backbone(nn.Module):
    """Common long- and short-term paths, two graph stages and a flow readout."""

    def __init__(self, nodes, *, flow_speed):
        super().__init__()
        self.infoEmb = InfoEmb(nodes)
        self.dsfin1 = DSFIN(68, 64)
        self.dsfin2 = DSFIN(32, 32)
        self.batch_norm1 = nn.BatchNorm2d(nodes)
        self.tastgc1 = TripGraphConv(nodes)
        self.dsfin3 = DSFIN(32, 64)
        self.dsfin4 = DSFIN(32, 64)
        self.batch_norm2 = nn.BatchNorm2d(nodes)
        self.tastgc2 = TripGraphConv(nodes)
        self.gfs = GFS()
        self.lconv = nn.Conv2d(1, 2, (1, 3), padding=(0, 1))
        # Initialize in the same order for both variants to align common weights.
        flow_head = CongestionLearn()
        if flow_speed:
            self.cl = flow_head
        self.preAddress = TemporalPreprocess()
        self.encoder1 = EncoderLayer()
        self.encoder2 = EncoderLayer()
        self.fully = nn.Linear(STEPS * 64, STEPS)

    def long_paths(self, x):
        flow = x[..., 0].transpose(1, 2)
        mean = flow.mean(1, keepdim=True).detach()
        centered = flow - mean
        var = centered.var(dim=1, keepdim=True, unbiased=False)
        std = (var.clamp_min(0) + 1e-5).sqrt()
        features = self.preAddress(centered / std)
        paths = self.lconv(features.unsqueeze(1))

        def restore(encoded):
            return (encoded.transpose(1, 2) * std + mean).transpose(1, 2).unsqueeze(-1)

        return restore(self.encoder1(paths[:, 0])), restore(self.encoder2(paths[:, 1]))

    @staticmethod
    def fuse_paths(long, short):
        channels = torch.cat((long.movedim(-1, 1), short.movedim(-1, 1)), dim=1)
        return channels.movedim(1, -1)

    def forward(self, x, adj, distance, speed):
        # Preserve time-major storage for per-window reductions.
        x = x.transpose(1, 2).contiguous().transpose(1, 2)
        long1, long2 = self.long_paths(x)
        short1 = self.dsfin1(self.infoEmb(x).permute(0, 3, 1, 2))
        graph1 = self.tastgc1(self.fuse_paths(long1, short1), adj, distance, speed)
        hidden = self.batch_norm1(self.dsfin2(graph1))
        short2 = self.dsfin3(hidden.permute(0, 3, 1, 2))
        graph2 = self.tastgc2(self.fuse_paths(long2, short2), adj, distance, speed)
        hidden = self.batch_norm2(self.dsfin4(graph2))
        fused = self.gfs(hidden.permute(0, 3, 1, 2))
        return self.fully(fused.permute(0, 2, 3, 1).flatten(2))


class TripGCN(_Backbone):
    """x [B,N,12,3] holds standardized flow, slot and day. Output [B,N,12]."""

    def __init__(self, nodes):
        super().__init__(nodes, flow_speed=True)

    def forward(self, x, adj, distance):
        if x.shape[-1] != 3:
            raise ValueError("TripGCN expects [flow, slot, day].")
        congestion = self.cl(x[..., 0])
        speed = REFERENCE_KMH * (1 - torch.log(1 + congestion))
        return super().forward(x, adj, distance, speed)


class TripGCNOcc(nn.Module):
    """x [B,N,12,4] includes historical occupancy fractions in the last channel."""

    def __init__(self, nodes):
        super().__init__()
        self.backbone = _Backbone(nodes, flow_speed=False)

    def forward(self, x, adj, distance):
        if x.shape[-1] != 4:
            raise ValueError("TripGCN-Occ expects [flow, slot, day, occupancy].")
        occupancy = x[..., 3].transpose(1, 2).contiguous()
        speed = REFERENCE_KMH * (1 - occupancy)
        return self.backbone(x[..., :3], adj, distance, speed)
