"""Re-score AETHER predictions on the exact valid ray mask used for the baseline."""
import argparse
from pathlib import Path
import numpy as np
from .lidar_metrics import evaluate_frame,summarise
from .provenance import atomic_json,protocol


def main():
    p=argparse.ArgumentParser();p.add_argument('--predictions',type=Path,required=True)
    p.add_argument('--masks',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    a=p.parse_args();rows=[]
    for frame in protocol()['e2_holdout_frames']:
        with np.load(a.predictions/f'pred_{frame:03d}.npz') as z,np.load(a.masks/f'pred_{frame:03d}.npz') as mask:
            metric=evaluate_frame(z['points'],z['gt_points'],rays={'pred_range':z['range'],'gt_range':z['gt_range'],
                'hit':z['gt_hit'],'pred_intensity':z['intensity'],'gt_intensity':z['gt_intensity'],
                'pred_drop':z['drop'],'valid':mask['valid']})
        if any(not np.isfinite(v) for v in metric.values()):raise RuntimeError(f'Non-finite common metrics at {frame}')
        rows.append({'frame':frame,**metric})
    atomic_json(a.out,{'complete':True,'mean':summarise(rows),'frames':rows,'test_frames':protocol()['e2_holdout_frames'],
                'gt_loader_version':3,'evaluation_mask_source':str(a.masks),'metric_implementation':'aether.eval.lidar_metrics'})


if __name__=='__main__':main()
