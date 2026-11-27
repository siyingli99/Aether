"""Fixed-view RGB diagnostics with actual calibration and identical targets.

This diagnoses runtime rendering/refinement. Logged camera views may have been
used in reconstruction: it is NOT an unseen novel-view benchmark or an FID table.
"""
import argparse
import gc
import json
import time
from pathlib import Path

import numpy as np


def main():
    import torch
    import lpips
    from PIL import Image
    from skimage.metrics import structural_similarity
    from ..scene.bundle import SceneBundle
    from ..scene.calibration import ProcessedCalibration
    from ..render.ds_backend import DriveStudioRenderer
    from ..config import RefineConfig
    from ..sim.runner import _Refiner
    from .provenance import atomic_json, capture, identity

    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--bundles',type=Path,required=True)
    p.add_argument('--scenes',nargs='+',required=True)
    p.add_argument('--frames',type=int,nargs='+',default=None,
                   help='Explicit valid frame ids; default five fixed temporal fractions per scene')
    p.add_argument('--refined-model',required=True)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    if a.out.exists():raise FileExistsError('Preserve earlier diagnostic: '+str(a.out))
    a.out.mkdir(parents=True)
    rows=[];samples=[];sources=[]
    metric=lpips.LPIPS(net='vgg').cuda().eval()
    def measure(pred,gt):
        x=torch.from_numpy(pred.copy()).cuda().permute(2,0,1)[None].float()/127.5-1
        y=torch.from_numpy(gt.copy()).cuda().permute(2,0,1)[None].float()/127.5-1
        with torch.no_grad():perceptual=float(metric(x,y).item())
        mse=float(np.square((pred.astype(np.float32)-gt.astype(np.float32))/255).mean())
        return dict(psnr_db=float(-10*np.log10(max(mse,1e-12))),
                    ssim=float(structural_similarity(pred,gt,channel_axis=-1,data_range=255)),lpips_vgg=perceptual)
    def save_rows():
        atomic_json(a.out/'metrics.json',dict(complete=False,rows=rows,sources=sources,
            scope=__doc__,provenance=capture()))
    # Produce both raw inputs on exactly the same per-camera/time target list.
    for scene in a.scenes:
        bundle=SceneBundle.load(a.bundles/scene);calib=ProcessedCalibration(bundle)
        renderer=DriveStudioRenderer(bundle.checkpoint)
        frames=a.frames if a.frames is not None else [int(round((renderer.num_frames-1)*q)) for q in (.05,.25,.5,.75,.95)]
        if min(frames)<0 or max(frames)>=renderer.num_frames or len(set(frames))!=len(frames):
            raise ValueError('Requested frame ids must be valid and distinct before rendering any view')
        sources.append(dict(scene=scene,checkpoint=identity(bundle.checkpoint),calibration=calib.describe(),frames=frames))
        for frame in frames:
            for name,cam in bundle.rig.cameras.items():
                folder=a.out/'images'/scene/f'{frame:03d}_{cam.index}';folder.mkdir(parents=True)
                gt=calib.real_image(name,frame)
                Image.fromarray(gt).save(folder/'real.png')
                poses={'template':bundle.log.anchor[frame]@np.linalg.inv(bundle.log.anchor[0])@bundle.log.cameras_t0[name],
                       'calibrated':calib.camera_pose(name,frame)}
                for mode,pose in poses.items():
                    K=cam.K if mode=='template' else calib.camera_intrinsics(name)
                    t0=time.perf_counter()
                    with torch.no_grad():
                        output=renderer.render(c2w_4x4=pose,K_3x3=K,H=cam.height,W=cam.width,frame_idx=frame,cam_idx=cam.index)
                    rgb=(output['rgb'].clamp(0,1)*255).to(torch.uint8).cpu().numpy()
                    elapsed=time.perf_counter()-t0
                    Image.fromarray(rgb).save(folder/f'{mode}.png')
                    rows.append(dict(scene=scene,frame=frame,camera=name,mode=mode,render_s=elapsed,**measure(rgb,gt)))
                samples.append((scene,frame,name,folder))
        del renderer;gc.collect();torch.cuda.empty_cache();save_rows()
    # Separate refiner processes, one image per call to bound GPU memory.
    for mode,model in (('released','nvidia/difix'),('finetuned',a.refined_model)):
        refiner=_Refiner(RefineConfig(enabled=True,required=True,model=model),'0')
        try:
            for scene,frame,name,folder in samples:
                rgb=np.asarray(Image.open(folder/'calibrated.png').convert('RGB'))
                gt=np.asarray(Image.open(folder/'real.png').convert('RGB'))
                t0=time.perf_counter();refined=refiner({name:rgb})[name];elapsed=time.perf_counter()-t0
                Image.fromarray(refined).save(folder/f'{mode}.png')
                rows.append(dict(scene=scene,frame=frame,camera=name,mode=mode,refine_s=elapsed,**measure(refined,gt)))
            save_rows()
        finally:refiner.close()
    summary=[]
    for scene in a.scenes:
        for mode in ('template','calibrated','released','finetuned'):
            group=[r for r in rows if r['scene']==scene and r['mode']==mode]
            summary.append(dict(scene=scene,mode=mode,n=len(group),
                **{k:float(np.mean([r[k] for r in group])) for k in ('psnr_db','ssim','lpips_vgg')}))
    atomic_json(a.out/'metrics.json',dict(complete=True,rows=rows,summary=summary,sources=sources,
        scope=__doc__,refiner_model=[identity(Path(a.refined_model)/rel) for rel in
            ('model_index.json','unet/diffusion_pytorch_model.safetensors','vae/diffusion_pytorch_model.safetensors')],
        provenance=capture()))
    for row in summary:print(json.dumps(row),flush=True)


if __name__=='__main__':main()
