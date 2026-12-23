"""Post-hoc accounting of the Room-x2 veto, with frozen matches and unchanged native responses."""
import numpy as np
from scipy.ndimage import minimum_filter,maximum_filter
from blackbox_e38_o_x_eval import EVAL,OBS,rows,OUTPUT,image,csv_out


def split(path,slots):
    raw=image(path)
    diff=np.stack([raw-image_diff(path,i) for i in slots])
    return raw,diff


def image_diff(path,i):
    return np.fromfile(path/f'dim{i}.rgb','<f4').reshape(3,-1,3).astype(float)


def main():
    root=EVAL/'deploy'
    matches=rows((OUTPUT/'x-physical.csv').read_bytes())
    ref,delta=split(root/'room-x2-ref-A',range(1,8))
    output=[]
    for method in ('O7-1','AL7-1','O7-3','AL7-3'):
        key='room-x2-'+method+'-AA'
        slots=[int(t['slot']) for t in matches if t['id']==key and t['stage']=='final']
        assert len(slots)==7
        pred,response=split(root/(key+'-A'),slots)
        residual=pred-ref
        error=response-delta
        # The sum of per-lamp changes can be small even if individual magnitudes are large.
        for j,v in enumerate(OBS[1:],1):
            each=error[:,j]
            frame=residual[j]
            summed=each.sum(0)
            full=float((frame**2).sum())
            separated=float(np.square(each).sum())
            combined=float(np.square(summed).sum())
            for i in range(7):
                active=(np.linalg.norm(delta[i,j],axis=-1)>1e-6).reshape(256,448)
                edge=(maximum_filter(active,3)^minimum_filter(active,3)).ravel()
                output.append(dict(id=key,view=v,lamp=i+1,slot=slots[i],edge_n=int(edge.sum()),
                    frame_error_energy=full,frame_nrmse=np.linalg.norm(frame)/np.linalg.norm(ref[j]),
                    dim_error_energy=np.square(each[i]).sum(),dim_total=separated,combined_energy=combined,
                    contribution_to_sum=np.sum(each[i]*summed),edge_dim_energy=np.square(each[i,edge]).sum(),
                    cross_term_share=(combined-separated)/separated,closure=np.linalg.norm(frame-2*summed)/np.linalg.norm(frame)))
    csv_out('autolight/x-room-x2.csv',output)


if __name__=='__main__':
    main()
