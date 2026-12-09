import sys, numpy as np, mujoco
from mjlab.entity import Entity
from handover_rl import hands_dex3 as H
D='../data/handover_rl_dex3'; G='../data/handover_gmr'
spec=H.get_spec(); m=spec.compile(); d=mujoco.MjData(m)
jn=[m.joint(i).name for i in range(m.njnt)]
qadr={n:m.jnt_qposadr[m.joint(n).id] for n in jn if n}
fj=[n for n in jn if m.jnt_type[m.joint(n).id]==0][0]
def palm(mot,t,side):
    d.qpos[:]=0; a=qadr[fj]; d.qpos[a:a+3]=mot['root_pos_w'][t]; d.qpos[a+3:a+7]=mot['root_quat_w'][t]
    for k,n in enumerate(mot['joint_names']):
        if n in qadr: d.qpos[qadr[n]]=mot['joint_pos'][t,k]
    mujoco.mj_kinematics(m,d); return d.site(f'{side}_hand_palm_site').xpos.copy(), d.body(f'{side}_wrist_yaw_link').xpos.copy()
for t in sys.argv[1:]:
    b=np.load(f'{D}/{t}_bottle.npz'); p=np.load(f'{G}/{t}/g1_pair.npz')
    print(t,'root_scale %.3f C_scale %.3f H_scale %.3f'%(p['root_scale'],p['robotC_scale'],p['robotH_scale']))
    for r,rn in enumerate('CH'):
        mot=np.load(f'{D}/{t}_{rn}.npz'); hh=b['holder_hand'][:,r]
        fr=np.nonzero(hh>=0)[0]
        if not len(fr): continue
        gaps=[];dz=[]
        for f in fr[::5]:
            side=['left','right'][hh[f]]; ps,wr=palm(mot,f,side)
            bp=b['pos'][f]; v=ps-bp
            # bottle axis from quat
            R=np.zeros(9); mujoco.mju_quat2Mat(R,b['quat'][f]); ax=R.reshape(3,3)[:,2]
            along=v@ax; radial=np.linalg.norm(v-along*ax)
            gaps.append(radial); dz.append(along)
        print(f'  {rn}: {len(fr)} hold frames, palm radial dist from bottle axis mean {np.mean(gaps)*100:.1f} cm (min {np.min(gaps)*100:.1f}, max {np.max(gaps)*100:.1f}); along axis {np.mean(dz)*100:+.1f} cm (bottle radius 3.6, half height 12.5)')
