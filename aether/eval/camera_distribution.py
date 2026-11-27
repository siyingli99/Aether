"""E1 FID/KID from actual E4 closed-loop inputs, binned by observed displacement."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from torchmetrics.image.fid import FrechetInceptionDistance
from torchmetrics.image.kid import KernelInceptionDistance
from .closed_loop_metrics import EDGES,condition
from .provenance import atomic_json


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--max-images',type=int,default=1000);a=p.parse_args(); groups=defaultdict(list)
    for exp in sorted(a.root.glob('e4_*')):
        for metadata in sorted(exp.glob('uniad/*/*/*/run.json')):
            run=metadata.parent;meta=json.loads(metadata.read_text())
            poses=run/'logs/render_poses.json'
            if not meta.get('finished') or not poses.is_file():continue
            trace=json.loads(poses.read_text()); rows=[json.loads(x) for x in (run/'logs/steps.jsonl').read_text().splitlines() if x]
            from aether.scene.bundle import SceneBundle
            bundle=SceneBundle.load(meta['scene']);processed=Path(bundle.manifest['processed'])
            for pose,row in zip(trace['steps'],rows):
                offset=abs(row['observation']['route_lateral']);bucket=next(i for i,(lo,hi) in enumerate(zip(EDGES,EDGES[1:])) if lo<=offset<hi)
                image=run/'logs/io'/f'step_{pose["step"]:04d}.png'
                if not image.is_file():image=image.with_suffix('.jpg')
                left=0
                for name in trace['cam_order']:
                    cam=pose['cameras'][name];w=cam['W'];h=cam['H']
                    real=processed/'images'/f'{pose["frame_idx"]:03d}_{cam["index"]}.jpg'
                    if image.is_file() and real.is_file():groups[(condition(meta),bucket)].append((str(image),left,w,h,str(real),bundle.id))
                    left+=w
    reports=[];rng=np.random.default_rng(0)
    for (ref,bucket),pairs in sorted(groups.items()):
        if len(pairs)>a.max_images:pairs=[pairs[i] for i in rng.choice(len(pairs),a.max_images,replace=False)]
        report={'refine':ref,'lateral_lower_m':EDGES[bucket],'lateral_upper_m':EDGES[bucket+1] if bucket<4 else None,
                'images':len(pairs),'scenes':len({x[5] for x in pairs}),'small_sample_warning':len(pairs)<500}
        if len(pairs)<2:report['supported']=False;reports.append(report);continue
        fid=FrechetInceptionDistance(feature=2048,normalize=False).cuda()
        kid=KernelInceptionDistance(subset_size=min(100,len(pairs)),subsets=20,normalize=False).cuda()
        for start in range(0,len(pairs),16):
            fake=[];real=[]
            for image,left,w,h,path,_ in pairs[start:start+16]:
                fake.append(np.asarray(Image.open(image).convert('RGB').crop((left,0,left+w,h)).resize((299,299))).copy())
                real.append(np.asarray(Image.open(path).convert('RGB').resize((299,299))).copy())
            for data,is_real in ((fake,False),(real,True)):
                images=torch.from_numpy(np.stack(data)).permute(0,3,1,2).cuda()
                fid.update(images,real=is_real);kid.update(images,real=is_real)
        km,ks=kid.compute();report.update(supported=True,fid=float(fid.compute()),kid_mean=float(km),kid_subset_std=float(ks))
        reports.append(report);del fid,kid;torch.cuda.empty_cache()
    if not reports:raise RuntimeError('No E4 input images with matched reference-camera frames')
    atomic_json(a.out,{'complete':True,'metric':'FID/KID distributions, not pixel-aligned novel-view reconstruction error',
                'sampling':'fixed seed, matched camera/time reference per rendered input; correlated frames, descriptive bins',
                'reports':reports})


if __name__=='__main__':main()
