"""CPU whole-tree marker IK for the shared FixedSkeleton OSIM convention.

SO(3) increments are a numerical chart, not extra joints. Each residual depends
on every ancestor; there are no independently placed body origins. The caller
must verify the frozen OSIM export, and separately report physiological ROM.
"""
import warnings
import numpy as np
from scipy.spatial.transform import Rotation


def forward(skeleton, local, root):
    local = np.asarray(local, float)
    world = np.empty_like(local)
    origins = np.empty(local.shape[:2] + (3,))
    world[:, 0] = local[:, 0]
    origins[:, 0] = root
    for j, parent in enumerate(skeleton.parents[1:], 1):
        world[:, j] = world[:, parent] @ local[:, j]
        origins[:, j] = origins[:, parent] + np.einsum('tij,j->ti', world[:, parent], skeleton.offsets_m[j])
    return world, origins


def local_rotations(skeleton, world):
    local = np.array(world, copy=True)
    for j, parent in enumerate(skeleton.parents[1:], 1):
        local[:, j] = np.swapaxes(world[:, parent], -1, -2) @ world[:, j]
    return local


def euler(skeleton, local):
    with warnings.catch_warnings():
        # At gimbal lock SciPy chooses an equivalent chart; the matrices and
        # round-trip OSIM FK, not arbitrary Euler uniqueness, are the check.
        warnings.filterwarnings('ignore', message='Gimbal lock detected')
        return np.stack([Rotation.from_matrix(local[:, j]).as_euler(order)
                         for j, order in enumerate(skeleton.orders)], 1)


class FixedTreeIK:
    def __init__(self, skeleton, owners, sites):
        self.skeleton = skeleton
        self.owners = np.asarray(owners, int)
        self.sites = np.asarray(sites, float)
        self.n = len(skeleton.names)
        if self.sites.shape != (len(owners), 3) or not np.isfinite(self.sites).all():
            raise ValueError('Finite frozen marker sites required')
        if np.any((self.owners < 0) | (self.owners >= self.n)):
            raise ValueError('Unknown marker owner')
        self.descendants = np.zeros((self.n, len(owners)), bool)
        for m, owner in enumerate(owners):
            while owner >= 0:
                self.descendants[owner, m] = True
                owner = skeleton.parents[owner]

    def evaluate(self, local, root, jacobian=False):
        world, origins = forward(self.skeleton, local, root)
        points = origins[:, self.owners] + np.einsum('tmij,mj->tmi', world[:, self.owners], self.sites)
        if not jacobian:
            return points
        jac = np.zeros(points.shape + (3*self.n+3,))
        for j, select in enumerate(self.descendants):
            arm = points[:, select] - origins[:, j, None]
            axes = np.swapaxes(world[:, j], -1, -2)
            jac[:, select, :, 3*j:3*j+3] = np.swapaxes(
                np.cross(axes[:, None, :, :], arm[:, :, None, :]), -1, -2)
        jac[..., -3:] = np.eye(3)
        return points, jac

    def solve_batch(self, points, local, root, config):
        p = np.asarray(points, float)
        local, root = np.array(local, copy=True), np.array(root, copy=True)
        if not np.isfinite(local).all() or not np.isfinite(root).all():
            raise ValueError('Initial states must be finite; missing observations remain masked')
        valid = np.isfinite(p).all(-1)
        if np.any(np.isinf(p)):
            raise ValueError('Infinite observations are not missing data')
        status = np.zeros(len(p), np.int8)  # 0 budget, 1 gradient, 2 cost, 3 step, -1 no data
        status[~valid.any(1)] = -1
        iterations = np.zeros(len(p), int)
        damping = np.full(len(p), config['initial_damping'])
        active = status == 0
        for iteration in range(config['max_iterations']):
            ix = np.flatnonzero(active)
            if not len(ix):
                break
            pred, J = self.evaluate(local[ix], root[ix], True)
            residual = np.where(valid[ix, :, None], pred-p[ix], 0.)
            J *= valid[ix, :, None, None]
            flat = J.reshape(len(ix), -1, J.shape[-1])
            gradient = np.einsum('tmd,tm->td', flat, residual.reshape(len(ix), -1))
            A = np.swapaxes(flat, -1, -2) @ flat
            cost = (residual**2).sum((1, 2))
            iterations[ix] = iteration+1
            stationary = np.max(np.abs(gradient), axis=1) <= config['gradient_tolerance']
            status[ix[stationary]] = 1
            active[ix[stationary]] = False
            diagonal = np.diagonal(A, axis1=-2, axis2=-1).copy()
            # A sparsely observed body's nearly null axial column must not
            # acquire an enormous update or suppress the entire body's step.
            # One isotropic damping scale per SO(3) block preserves its gauge.
            rotation_scale = diagonal[:, :3*self.n].reshape(-1, self.n, 3).mean(-1)
            diagonal[:, :3*self.n] = np.repeat(rotation_scale, 3, axis=1)
            diagonal = np.maximum(diagonal, 1e-8)
            A[:, np.arange(A.shape[-1]), np.arange(A.shape[-1])] += damping[ix, None]*diagonal
            step = np.linalg.solve(A, -gradient[..., None])[..., 0]
            rotations = step[:, :3*self.n].reshape(-1, self.n, 3)
            scale = np.minimum(1., config['maximum_rotation_step_rad'] /
                               np.maximum(np.linalg.norm(rotations, axis=-1), 1e-15))
            clipped = np.any(scale < 1., axis=1)
            rotations *= scale[..., None]
            candidate = local[ix] @ Rotation.from_rotvec(rotations.reshape(-1, 3)).as_matrix().reshape(local[ix].shape)
            candidate_root = root[ix]+step[:, -3:]
            trial = self.evaluate(candidate, candidate_root)
            newcost = np.where(valid[ix, :, None], trial-p[ix], 0.)**2
            newcost = newcost.sum((1, 2))
            predicted = cost-np.sum((residual.reshape(len(ix),-1)+np.einsum('tmd,td->tm',flat,step))**2,axis=1)
            agreement = np.divide(cost-newcost,predicted,out=np.zeros_like(cost),where=predicted>0)
            trustworthy = (~clipped) & (damping[ix]<=config['initial_damping']) & (agreement>.25)
            accept = (newcost < cost) & ~stationary
            good = ix[accept]
            local[good], root[good] = candidate[accept], candidate_root[accept]
            damping[good] = np.maximum(damping[good]/3., 1e-9)
            damping[ix[~accept]] = np.minimum(damping[ix[~accept]]*10., 1e12)
            # A tiny improvement caused by clipping or inflated damping is
            # stagnation, not a numerical convergence certificate.
            small_cost = accept & trustworthy & ((cost-newcost) <= config['relative_cost_tolerance']*np.maximum(cost, 1e-20))
            small_step = accept & trustworthy & (np.max(np.abs(step), axis=1) <= config['step_tolerance'])
            status[ix[small_cost]] = 2
            status[ix[small_step]] = 3
            active[ix[small_cost | small_step]] = False
        return local, root, self.evaluate(local, root), status, iterations

    def solve(self, points, local, root, config, progress=None):
        results = []
        chunk = config['chunk_frames']
        for start in range(0, len(points), chunk):
            sl = slice(start, start+chunk)
            results.append(self.solve_batch(points[sl], local[sl], root[sl], config))
            if progress:
                progress(min(start+chunk, len(points)))
        return tuple(np.concatenate(items) for items in zip(*results))


def calibrate_geometry(skeleton, owners, local, root, observations, weights,
                       prior_offsets, prior_sites, config):
    """Joint fixed offsets/sites least squares; all ancestor offsets participate.

    Anatomical and coordinate gauges are regularized to the declared measurement
    seed. This estimates a tracking model, not uniquely identifiable bone anatomy.
    """
    world, _ = forward(skeleton, local, root)
    n, m = len(skeleton.names), len(owners)
    size = 3*(n-1+m)
    prior = np.r_[prior_offsets[1:].ravel(), prior_sites.ravel()]
    sigma = np.r_[np.full(3*(n-1), config['offset_prior_m']),
                  np.full(3*m, config['local_attachment_prior_m'])]
    A = np.diag(1/sigma**2)
    b = prior/sigma**2
    for k, owner in enumerate(owners):
        good = np.isfinite(observations[:, k]).all(-1)
        design = np.zeros((good.sum(), 3, size))
        design[:, :, 3*(n-1+k):3*(n+k)] = world[good, owner]
        j = owner
        while j > 0:
            parent = skeleton.parents[j]
            design[:, :, 3*(j-1):3*j] = world[good, parent]
            j = parent
        w = weights[good]/config['marker_scale_m']**2
        y = observations[good, k]-root[good]
        A += np.einsum('tid,tie,t->de', design, design, w, optimize=True)
        b += np.einsum('tid,ti,t->d', design, y, w, optimize=True)
    result = np.linalg.solve(A, b)
    offsets = np.vstack([np.zeros(3), result[:3*(n-1)].reshape(-1, 3)])
    return offsets, result[3*(n-1):].reshape(-1, 3)
