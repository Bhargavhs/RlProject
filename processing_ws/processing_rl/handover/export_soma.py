"""Convert an exported take (export_take_rl.py npz, SMPL-X) to the SOMA body model (NVIDIA SOMA-X).

Runs right after export_take_rl.py, so MaMMA and the export (smoothing, C/H labelling, which use SMPL-X joint ids)
stay unchanged. Writes <take>_soma.npz next to the input.

Method: SOMALayer with the SMPL-X identity backend, so the identity is the actor's own SMPL-X betas (truncated to the
layer's shape components). The 77 SOMA joint rotations + Hips translation are fitted per frame (all frames batched)
so SOMA joint positions match the exported SMPL-X body joints, with a temporal smoothness term. Root rotation is
initialised from the SMPL-X global orient (both models are +Y up / +Z forward in their canonical frame), so the
fitted output is in the same Z-up world as the export.

Needs:  pip install "py-soma-x[smpl]"  (+ pip install --no-build-isolation chumpy)
        SMPLX_NEUTRAL.pkl (from smpl-x.is.tue.mpg.de, your own account) -> --smplx_pkl
Note: MaMMA uses a locked-head SMPL-X variant; SOMA's backend uses the standard neutral model, so body shape is
approximate. The per-joint residual is printed and stored (fit_err_m) -- check it before using the output.

Usage: python export_soma.py <export_dir>/take_XX.npz --smplx_pkl /path/SMPLX_NEUTRAL.pkl [--iters 400] [--list_joints]
Output keys: fps, world, actor_names, soma_poses (A,N,77,3) axis-angle, soma_transl (A,N,3), soma_identity (A,K),
  soma_joints (A,N,77,3), soma_joint_names (77,), fit_err_m (A,J) mean residual per matched joint,
  matched_smplx_ids, matched_soma_names, identity_model 'smplx', plus exo_frames / display_time_s copied over.
"""
import argparse, os
import numpy as np, torch

# SMPL-X body joint index -> candidate SOMA public joint names (first one found is used).
# SOMA names are resolved at runtime from layer.public_joint_names; run --list_joints to inspect them.
SMPLX_TO_SOMA = {
    0: ['Hips'], 3: ['Spine1'], 6: ['Spine2'], 9: ['Chest', 'Spine3'], 12: ['Neck1', 'Neck'], 15: ['Head'],
    1: ['LeftLeg', 'LeftUpLeg', 'LeftThigh'], 2: ['RightLeg', 'RightUpLeg', 'RightThigh'],
    4: ['LeftShin', 'LeftKnee'], 5: ['RightShin', 'RightKnee'],
    7: ['LeftFoot', 'LeftAnkle'], 8: ['RightFoot', 'RightAnkle'],
    10: ['LeftToeBase', 'LeftToe'], 11: ['RightToeBase', 'RightToe'],
    13: ['LeftShoulder', 'LeftCollar'], 14: ['RightShoulder', 'RightCollar'],
    16: ['LeftArm', 'LeftUpperArm'], 17: ['RightArm', 'RightUpperArm'],
    18: ['LeftForeArm', 'LeftForearm', 'LeftElbow'], 19: ['RightForeArm', 'RightForearm', 'RightElbow'],
    20: ['LeftHand', 'LeftWrist'], 21: ['RightHand', 'RightWrist'],
}

ap = argparse.ArgumentParser()
ap.add_argument('export_npz'); ap.add_argument('--smplx_pkl', required=True)
ap.add_argument('--out', default=None); ap.add_argument('--iters', type=int, default=400)
ap.add_argument('--lr', type=float, default=0.02); ap.add_argument('--w_smooth', type=float, default=0.1)
ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
ap.add_argument('--list_joints', action='store_true', help='print SOMA public joint names and exit')
a = ap.parse_args()

from soma import SOMALayer  # noqa: E402  (imported late so --help works without the package)

layer = SOMALayer(identity_model_type='smplx', identity_model_kwargs={'model_path': a.smplx_pkl}, device=a.device)
names = list(layer.public_joint_names)  # 78 incl. virtual Root at 0; poses/joints use 77 = names[1:]
pub = names[1:]
if a.list_joints:
    for i, n in enumerate(pub): print(i, n)
    raise SystemExit

sx_ids, so_ids, so_names = [], [], []
for sx, cands in sorted(SMPLX_TO_SOMA.items()):
    hit = next((c for c in cands if c in pub), None)
    if hit is None:
        raise SystemExit(f'No SOMA joint for SMPL-X joint {sx} (tried {cands}). SOMA joints: {pub}')
    sx_ids.append(sx); so_ids.append(pub.index(hit)); so_names.append(hit)

d = np.load(a.export_npz, allow_pickle=True)
A, N = d['smplx_pose'].shape[:2]
K = layer.num_shape_components
dev = a.device
out = {k: [] for k in ('soma_poses', 'soma_transl', 'soma_identity', 'soma_joints', 'fit_err_m')}

for i in range(A):
    tgt = torch.tensor(d['joints'][i][:, sx_ids], dtype=torch.float32, device=dev)  # (N,J,3) world, Z-up
    be = d['smplx_betas'][i]
    if len(be) > K: print(f'actor {i}: using first {K} of {len(be)} betas')
    ident = torch.zeros(1, K, device=dev); ident[0, :min(K, len(be))] = torch.tensor(be[:K], device=dev)
    ident = ident.expand(N, K)

    poses = torch.zeros(N, 77, 3, device=dev)
    poses[:, 0] = torch.tensor(d['smplx_pose'][i][:, :3], dtype=torch.float32, device=dev)  # root orient
    poses.requires_grad_(True)
    transl = tgt[:, 0].clone().requires_grad_(True)  # Hips ~ SMPL-X pelvis
    opt = torch.optim.Adam([poses, transl], lr=a.lr)
    for it in range(a.iters):
        j = layer(poses, ident, transl=transl).joints[:, so_ids]
        l_fit = ((j - tgt) ** 2).sum(-1).mean()
        l_sm = ((poses[1:] - poses[:-1]) ** 2).mean() if N > 1 else 0.
        loss = l_fit + a.w_smooth * l_sm
        opt.zero_grad(); loss.backward(); opt.step()
        if it % 100 == 0 or it == a.iters - 1:
            print(f'actor {i} it {it}: mean joint err {(j - tgt).norm(dim=-1).mean().item() * 100:.2f} cm')

    with torch.no_grad():
        o = layer(poses, ident, transl=transl)
        err = (o.joints[:, so_ids] - tgt).norm(dim=-1).mean(0).cpu().numpy()
    for k, v in (('soma_poses', poses), ('soma_transl', transl), ('soma_joints', o.joints)):
        out[k].append(v.detach().cpu().numpy().astype(np.float32))
    out['soma_identity'].append(ident[0].cpu().numpy()); out['fit_err_m'].append(err)
    worst = np.argsort(err)[::-1][:3]
    print(f'actor {i}: worst joints ' + ', '.join(f'{so_names[w]} {err[w] * 100:.1f} cm' for w in worst))

dst = a.out or os.path.splitext(a.export_npz)[0] + '_soma.npz'
keep = {k: d[k] for k in ('fps', 'world', 'actor_names', 'exo_frames', 'display_time_s') if k in d}
np.savez(dst, **keep, **{k: np.stack(v) for k, v in out.items()}, soma_joint_names=np.array(pub),
         matched_smplx_ids=np.array(sx_ids), matched_soma_names=np.array(so_names), identity_model='smplx')
print('wrote', dst)
