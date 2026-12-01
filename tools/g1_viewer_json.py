"""Export G1 tracker rollout + reference to the web viewer JSON (g1_take_XX.json). Run in GMR: cd GMR && uv run python ../tools/g1_viewer_json.py"""
import os as _rlp_os  # portable paths: see paths.env.example
_RLP_ROOT = _rlp_os.environ.get('RLP_ROOT') or _rlp_os.path.normpath(_rlp_os.path.join(_rlp_os.path.dirname(_rlp_os.path.abspath(__file__)), '..'))
import numpy as np, mujoco, json, os
from general_motion_retargeting.params import ROBOT_XML_DICT
m=mujoco.MjModel.from_xml_path(str(ROBOT_XML_DICT['unitree_g1'])); d=mujoco.MjData(m)
R=np.load(f'{_RLP_ROOT}/data/robot_carry_motions/tracker_v2_rollout.npz'); names=list(R['names']); clips=list(R['clips'])
bid=[mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_BODY,n) for n in names]; assert min(bid)>0, names
par=[]
for b in bid:
    p=m.body_parentid[b]
    while p>0 and p not in bid: p=m.body_parentid[p]
    par.append(bid.index(p) if p in bid else -1)
edges=[[i,p] for i,p in enumerate(par) if p>=0]
# add a head point above the torso for readability: use torso_link + 0.45 m along its z (computed per frame)
V='/tmp/claude-1005/-home-bhargav-MS-RlProject/c3c4bd46-6e4f-49d9-9ff4-2b31776c2b96/scratchpad/viewer/'
STEP=2  # 50 fps -> 25 fps
for t in range(1,13):
    T=f'take_{t:02d}'; out=dict(take=T, fps=25.0, joints=len(names)+1, edges=edges+[[len(names),names.index('torso_link')]],
        wrists=[names.index('left_wrist_yaw_link'),names.index('right_wrist_yaw_link')], head=len(names), pelvis=0)
    ref=[]; sim=[]; valid=[]
    tor=bid[names.index('torso_link')]
    for n in ('C','H'):
        mo=np.load(f'{_RLP_ROOT}/data/robot_carry_motions/{T}_{n}.npz'); L=len(mo['joint_pos'])
        P=[]
        for i in range(L):
            d.qpos[:3]=mo['root_pos_w'][i]; d.qpos[3:7]=mo['root_quat_w'][i]; d.qpos[7:]=mo['joint_pos'][i]; mujoco.mj_kinematics(m,d)
            P.append(np.r_[d.xpos[bid], [d.xpos[tor]+d.xmat[tor].reshape(3,3)[:,2]*0.42]])
        P=np.array(P)
        k=clips.index(f'{T}_{n}'); S=R['pos'][:,k]; ns=int(R['steps'][k])
        # sim: the first eval step is reference frame 1 (reset advances one frame); pad frame 0 with the reference
        Sx=np.full((L,len(names),3),np.nan,np.float32); Sx[0]=P[0,:-1]; Sx[1:1+ns]=S[:ns]
        # sim head from the sim torso: approximate with ref torso->head offset rotated? use torso + (ref head - ref torso)
        Sh=Sx[:,names.index('torso_link')]+(P[:,-1]-P[:,names.index('torso_link')])
        Sx=np.concatenate([Sx,Sh[:,None]],1)
        valid.append(int(min(L,1+ns)//STEP))
        ref.append(np.round(P[::STEP]*1000).astype(int)); sim.append(np.nan_to_num(np.round(Sx[::STEP]*1000),nan=0).astype(int))
    n_=min(len(ref[0]),len(ref[1])); out['n']=n_
    out['ref']=[r[:n_].reshape(-1).tolist() for r in ref]; out['xyz']=[s[:n_].reshape(-1).tolist() for s in sim]; out['valid']=valid
    x3=np.load(f'{_RLP_ROOT}/data/robot_carry_motions/{T}_x3.npz')
    out['robot']=dict(pos=np.round(x3['pos_w'][::STEP][:n_]*1000).astype(int).ravel().tolist(), quat=np.round(x3['quat_w'][::STEP][:n_]*1e4).astype(int).ravel().tolist(),
        ev=dict(grasp=int(x3['grasp_onset'].min()//STEP),lift=int(x3['liftoff']//STEP),set=int(x3['setdown']//STEP),release=int(x3['release'].max()//STEP)), scale=float(x3['root_scale']))
    ev=json.load(open(f'{_RLP_ROOT}/supermimic/logs/carry_tracker_v2_eval.json'))
    out['eval']={e['clip'][-1]:dict(body=round(e['body_pos_cm'],1),joint=round(e['joint_pos'],2),anchor=round(e['anchor_pos_cm'],1)) for e in ev if e['clip'].startswith(T)}
    json.dump(out,open(V+f'g1_{T}.json','w'),separators=(',',':')); print(T,n_,valid,os.path.getsize(V+f'g1_{T}.json')//1024,'KB')
