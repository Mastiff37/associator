"""One whole-batch membership decision with an amortized neural trajectory decoder."""
import torch
from torch import nn
from torch.nn import functional as F
from scipy.optimize import linear_sum_assignment

from core import ReportEncoder

STREAM = 3000000
DEV = 2000000
FINAL = {"trajectory": 2100000, "trajectory-blind": 2200000,
         "basis-readout": 4200000, "basis-readout-blind": 4300000,
         "predictive-readout": 6200000, "smooth-readout": 6300000,
         "candidate-presence": 8200000, "presence-control": 8300000}
BASIS_STREAM = 5000000
PREDICTIVE_STREAM = 7000000
PRESENCE_STREAM = 9000000
PRESENCE_DEV = 8100000
PRESENCE_VARIANTS = ("candidate-presence", "presence-control")


def development_bank(variant):
    return PRESENCE_DEV if variant in PRESENCE_VARIANTS else DEV


class BatchTrajectory(nn.Module):
    """A shared network processes the supplied anonymous groups and free queries."""
    def __init__(self, projected=True, width=48, basis_size=5, state_dim=4):
        super().__init__()
        self.projected = projected
        self.state_dim = state_dim
        self.basis_size = basis_size
        self.embed = ReportEncoder(state_dim, width)
        self.vacancies = nn.Parameter(torch.randn(2, width) * .1)
        self.read = nn.MultiheadAttention(width, 4, batch_first=True)
        self.norm = nn.LayerNorm(width)
        self.time_basis = nn.Sequential(nn.Linear(1, 24), nn.Tanh(),
                                        nn.Linear(24, basis_size-2))
        self.curve = nn.Linear(width, basis_size * state_dim)
        # Learned batch residual updates refine the SAME low-dimensional curve.
        # They do not reassign reports or emit intermediate partitions.
        self.row_update = nn.Sequential(nn.Linear(state_dim+1, width), nn.SiLU(),
                                        nn.Linear(width, width))
        self.curve_update = nn.Sequential(nn.Linear(2*width, width), nn.SiLU(),
                                          nn.Linear(width, basis_size*state_dim))
        self.key = nn.Linear(width, width)
        self.query = nn.Linear(width, width)
        self.compatibility = nn.Sequential(nn.Linear(4, 32), nn.SiLU(), nn.Linear(32, 1))
        self.log_scale = nn.Parameter(torch.tensor(3.8))
        self.same_bias = nn.Parameter(torch.tensor(3.))
        self.clutter = nn.Sequential(nn.Linear(2*width+1, width), nn.SiLU(), nn.Linear(width, 1))

    def forward(self, raw, previous):
        t, rows, valid = raw
        embed = .5*(self.embed(t, rows, valid) + self.embed(t, -rows, valid))
        live = torch.unique(previous[previous != 12])
        members = (previous[:, None] == live).to(embed.dtype)
        summaries = members.T @ embed / members.sum(0).clamp_min(1)[:, None]
        global_mean = embed.mean(0)
        q = torch.cat((summaries, self.vacancies + global_mean))
        context, _ = self.read(q[None], embed[None], embed[None], need_weights=False)
        q = self.norm(q + context[0])
        same = F.pad(members, (0, len(self.vacancies)))
        u = 2*t[:, None]/t.max().clamp_min(1) - 1
        basis = self.time_features(t, u)
        z, jac = rows[..., 0], rows[..., 1:]
        coefficients, deleted = self.decode(q, basis, z, jac, valid, members, same)
        residual = self.difference(basis, coefficients, z, jac)
        if deleted is not None:
            idx, slots, value = deleted
            residual = residual.index_put((idx, slots), value.to(residual.dtype))
        error = (residual.abs()*valid[:, None]).sum(-1)/valid.sum(1)[:, None]
        distance = torch.log1p(self.log_scale.exp()*error)
        if not self.projected:
            distance = torch.zeros_like(distance)
        dot = self.key(embed) @ self.query(q).T / q.shape[1]**.5
        occupied = torch.cat((torch.ones_like(live, dtype=embed.dtype),
                              embed.new_zeros(len(self.vacancies)))).expand_as(same)
        features = torch.stack((distance, dot, same, occupied), dim=-1)
        real = self.same_bias*same + dot + self.compatibility(features).squeeze(-1)
        clutter = self.clutter(torch.cat((embed, global_mean.expand_as(embed),
                                           (previous == 12).to(embed.dtype)[:, None]), dim=1))
        if hasattr(self, 'existence'):
            # A learned, scene-wide objectness estimate for each anonymous
            # candidate. The support count describes the supplied partition.
            occupancy = torch.log1p(same.sum(0))[:, None]
            presence = self.existence(torch.cat((q, global_mean.expand_as(q), occupancy), dim=1)).flatten()
            if self.use_presence:
                real = real + presence[None, :]
            return torch.cat((real, clutter), dim=1), error, presence
        return torch.cat((real, clutter), dim=1), error

    def time_features(self, t, u):
        return self.basis(u)

    def basis(self, u):
        return torch.cat((torch.ones_like(u), u, self.time_basis(u)), dim=1)

    @staticmethod
    def difference(basis, coefficients, z, jac):
        states = torch.einsum('nb,kbd->nkd', basis, coefficients)
        return z[:, None, :] - torch.einsum('nrd,nkd->nkr', jac, states)

    def decode(self, q, basis, z, jac, valid, members, same):
        coefficients = self.curve(q).reshape(len(q), self.basis_size, self.state_dim)
        # Every candidate attends the whole batch above. Here its provisional
        # members supply a pooled neural correction, with no report-local state.
        if members.shape[1]:
            norm = valid.sum(1).clamp_min(1)
            report, slot = members.nonzero(as_tuple=True)
            for _ in range(2):
                residual = self.difference(basis, coefficients, z, jac)[report, slot]
                values = torch.cat((residual[..., None], jac[report]), dim=-1)
                encoded = .5*(self.row_update(values)+self.row_update(-values))
                encoded = (encoded*valid[report, :, None]).sum(1)/norm[report, None]
                pooled = torch.zeros_like(q).index_add(0, slot, encoded)
                pooled = pooled/same.sum(0).clamp_min(1)[:, None]
                delta = self.curve_update(torch.cat((q, pooled), dim=1))
                coefficients = coefficients + delta.reshape_as(coefficients)

        return coefficients, None

    def predict_partition(self, raw, previous):
        logits = self(raw, previous)[0]
        labels = logits.argmax(1)
        return labels.masked_fill(labels == logits.shape[1]-1, -1)


class NeuralBasisReadout(BatchTrajectory):
    """Learn a temporal feature map and continuous influence for a linear output layer.

    The ridge layer estimates ONE coefficient tensor per provisional candidate
    from its ragged measurements jointly. No per-report inversion or decoding
    of positions. Its weights, basis and regularization receive training
    gradients. Only the final learned classifier makes a membership decision.
    """
    def __init__(self, projected=True, deleted=False):
        super().__init__(projected=projected)
        self.deleted = deleted
        del self.row_update, self.curve_update
        self.log_ridge = nn.Parameter(torch.full((self.basis_size*self.state_dim,), -6.))
        self.influence = nn.Sequential(nn.Linear(2, 16), nn.SiLU(), nn.Linear(16, 1))
        nn.init.zeros_(self.influence[-1].weight)
        nn.init.zeros_(self.influence[-1].bias)

    def basis(self, u):
        basis = super().basis(u)
        # Initialize with a smooth polynomial basis. The network can change
        # these time functions from end-to-end gradients on fresh scenes.
        u = basis[:, 1]
        polynomial = torch.stack((1.5*u.square()-.5, (5*u**3-3*u)/2,
                                  (35*u**4-30*u.square()+3)/8), dim=1)
        return torch.cat((basis[:, :2], basis[:, 2:] + polynomial), dim=1)

    def measurement_design(self, basis, jac):
        return (basis[:, None, :, None]*jac[:, :, None, :]).flatten(2)

    def decode(self, q, basis, z, jac, valid, members, same):
        prior = self.curve(q).reshape(len(q), self.basis_size, self.state_dim)
        k = members.shape[1]
        if k == 0:
            return prior, None
        design = self.measurement_design(basis, jac)
        design = design.reshape(-1, design.shape[-1])
        obs = z.flatten()
        support = (members.T[:, :, None]*valid[None]).reshape(k, -1)
        weight = support
        deleted = None
        if self.deleted:
            # Deletion can be ill conditioned for an isolated measurement.
            # Use double precision inside the differentiable solve.
            design, obs, weight = design.double(), obs.double(), weight.double()
            idx, slots = members.nonzero(as_tuple=True)
        penalty = self.log_ridge.exp()
        for layer in range(3):
            weighted = weight[:, :, None]*design
            normal = design.T @ weighted + torch.diag(penalty)
            rhs = weighted.transpose(1, 2) @ obs + prior[:k].flatten(1)*penalty
            coeff = torch.linalg.solve(normal, rhs.unsqueeze(-1)).squeeze(-1)
            residual = obs - coeff @ design.T
            if self.deleted:
                own_design = design.reshape(len(z), z.shape[1], -1)[idx]
                own_weight = weight.reshape(k, *z.shape)[slots, idx]
                own_residual = residual.reshape(k, *z.shape)[slots, idx]
                value = delete_block_residual(normal, slots, own_design, own_weight, own_residual)
                deleted = idx, slots, value
                residual = residual.reshape(k, *z.shape).index_put((slots, idx), value).reshape_as(residual)
            if layer < 2:
                err = residual.abs()
                avg = (err*support).sum(1)/support.sum(1).clamp_min(1)
                features = torch.stack((torch.log1p(100*err),
                                        torch.log1p(100*avg)[:, None].expand_as(err)), dim=-1)
                weight = support * self.influence(features.to(q.dtype)).squeeze(-1).sigmoid()
        return torch.cat((coeff.reshape_as(prior[:k]).to(q.dtype), prior[k:])), deleted


def delete_block_residual(normal, slots, design, weight, residual):
    """Exact block deletion for this ridge layer, conditional on its current weights."""
    inverse = torch.linalg.inv(normal)
    leverage = (design @ inverse[slots] @ design.transpose(1, 2))*weight[:, None, :]
    eye = torch.eye(design.size(1), dtype=design.dtype, device=design.device)
    return torch.linalg.solve(eye - leverage, residual.unsqueeze(-1)).squeeze(-1)


class PresenceReadout(NeuralBasisReadout):
    def __init__(self, use_presence=True):
        super().__init__()
        self.use_presence = use_presence
        width = self.query.in_features
        self.existence = nn.Sequential(nn.Linear(2*width+1, width), nn.SiLU(), nn.Linear(width, 1))
        nn.init.zeros_(self.existence[-1].weight)
        nn.init.zeros_(self.existence[-1].bias)


def objective(output, truth, *, wrong_identity_cost=0.):
    logits, error = output[:2]
    k = logits.shape[1]-1
    tracks = torch.unique(truth[truth != 12])
    logp = logits.log_softmax(1)
    target = torch.full_like(truth, k)
    if len(tracks) > k:
        raise ValueError("Too few proposals for the supervised scene")
    if len(tracks):
        with torch.no_grad():
            cost = torch.stack([-logp[truth == g, :k].sum(0) for g in tracks])
            rows, cols = linear_sum_assignment(cost.cpu().numpy())
            for row, col in zip(rows, cols):
                target[truth == tracks[row]] = int(col)
    real = target != k
    loss = F.nll_loss(logp, target)
    if (~real).any():
        loss = loss - .3*logp[~real, k].mean()
    if real.any():
        # Both arms learn from the same measured z under the matched membership.
        # No simulator state, independent KF output, Q, or R enters the loss.
        loss = loss + 4*error[real, target[real]].mean()
    if wrong_identity_cost and real.any() and k>1:
        # Supervise the option to abstain when another real identity scores
        # highly. Matching above remains independent of arbitrary label names.
        other=logits[real,:k].scatter(1,target[real,None],float('-inf'))
        loss=loss+wrong_identity_cost*F.softplus(other.logsumexp(1)-logits[real,k]).mean()
    if len(output) == 3:
        presence = output[2]
        occupied = torch.zeros_like(presence)
        occupied[target[real].unique()] = 1.
        loss = loss + .3*F.binary_cross_entropy_with_logits(presence, occupied)
    return loss

