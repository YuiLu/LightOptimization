"""Index complete native images, their float32 increments, and the FP64 model Grams."""

import argparse
import hashlib
from pathlib import Path
import zipfile

import numpy as np

import blackbox_e32c as e32
from blackbox_e33c_report import write_json
import blackbox_e36c_analysis as analyze
import blackbox_e36c_inputs as plan
import blackbox_e36c_native as native
import blackbox_e36c_sparse as sparse


def hash_file(path):
    digest=hashlib.sha256()
    with path.open("rb") as stream:
        while block:=stream.read(8*1024*1024):
            digest.update(block)
    return digest.hexdigest()


def raw_index(args,path,task):
    cap=e32.load(path/"capture.json")
    view_ids=task["views"]
    width=len(view_ids)
    stem=task["case_id"]
    target=args.work/"blind/targets"/f"{stem}.rgb"
    if not target.is_file():
        raise ValueError(f"Missing target for acquired native columns: {stem}")
    pos=analyze.positions(path)
    count=len(pos)
    raw=native.fmap(path/"olat.f32",count,width)
    dark=native.fmap(path/"dark.f32",1,width)[0]
    out=path/"derived"
    out.mkdir(exist_ok=True)
    receipt=out/"index.json"
    if receipt.is_file():
        value=e32.load(receipt)
        if value["target_sha256"]!=hash_file(target):
            raise ValueError(f"Frozen data index target changed: {stem}")
        value["bytes"]=dict(raw_olat=(path/"olat.f32").stat().st_size,delta_archive=(out/"delta.f32.zip").stat().st_size,
                            model_gram=(out/"gram-fp64.npz").stat().st_size,working_float64_dictionary=count*width*native.CHANNELS*8)
        return value
    scene=e32.load(path/"scene.json")
    ledger=e32.table(path/"frames.csv")
    frames=[r for r in ledger if r["stage"]=="olat"]
    if len(frames)!=cap["olat_images"] or len(ledger)!=cap["images"] or len(frames)!=width*count:
        raise ValueError(f"Native dictionary ledger shape differs: {path}")
    delta=out/"delta.f32.zip"
    aggregate=hashlib.sha256()
    olat_hash=hashlib.sha256()
    rows=[]
    with zipfile.ZipFile(delta,"w",compression=zipfile.ZIP_DEFLATED,compresslevel=1,allowZip64=True) as zipped:
        with zipped.open("delta.f32","w",force_zip64=True) as payload:
            for i,(position,lit) in enumerate(zip(pos,raw,strict=True)):
                block=np.subtract(lit,dark,dtype=np.float32)
                db=block.tobytes()
                payload.write(db)
                aggregate.update(db)
                olat_hash.update(memoryview(lit))
                views=[]
                for v in range(width):
                    f=frames[i*width+v]
                    if int(f["column"])!=i or int(f["view"])!=view_ids[v] or f["sha256"]!=e32.sha(lit[v].tobytes()):
                        raise ValueError(f"Archived OLAT differs from native image receipt: {path}/{i}/{v}")
                    views.append(dict(view=view_ids[v],raw_sha256=f["sha256"],delta_f32_sha256=e32.sha(block[v].tobytes()),
                                      raw_l2=float(f["frame_l2"]),delta_l2=float(np.sqrt(np.einsum("i,i->",block[v],block[v],dtype=np.float64)))))
                rows.append(dict(id=i,world_xyz=position,observations=views))
    target_data=native.fmap(target,1,width)[0]
    d=sparse.Dictionary(path,pos,target_data,view_ids)
    gram=out/"gram-fp64.npz"
    arrays=dict(raw_gram=d.raw_gram,normalized_gram=d.gram,raw_correlation=d.b*d.divisor,
                raw_target_norm=float(d.energy),column_norms=d.norms,valid=d.valid,
                raw_weights=d.raw_weights,log_weights=d.log_weights,scales=d.scales)
    if width==3:
        s=sparse.Dictionary(path,pos,target_data[:1],view_ids[:1],stored_views=3)
        arrays.update(t0_raw_gram=s.raw_gram,t0_normalized_gram=s.gram,t0_raw_weights=s.raw_weights,t0_log_weights=s.log_weights,
                      t0_raw_target_norm=float(s.energy),t0_column_norms=s.norms,t0_raw_correlation=s.b*s.divisor)
    np.savez_compressed(gram,**arrays)
    summary=dict(origin=str(path.relative_to(args.work)),capture_class="recaptured",target_id=stem,
                 target_sha256=hash_file(target),scene_sha256=scene["scene_hash"],cameras=scene["camera_ids"],frame_size=[448,256,3],
                 scene_material_count=scene.get("adapted_materials",0),capture=cap,views=view_ids,positions_sha256=e32.sha(np.asarray(pos,dtype="<f4").tobytes()),
                 raw_olat_sha256=olat_hash.hexdigest(),raw_dark_sha256=hash_file(path/"dark.f32"),raw_startup_sha256=hash_file(path/"startup.f32"),
                 checked_dark_sha256=hash_file(path/"dark-check.f32"),delta_sha256=aggregate.hexdigest(),
                 delta_archive_sha256=hash_file(delta),gram_archive_sha256=hash_file(gram),
                 scale=d.scales.tolist(),raw_weights=d.raw_weights.tolist(),log_weights=d.log_weights.tolist(),
                 bytes=dict(raw_olat=(path/"olat.f32").stat().st_size,delta_archive=delta.stat().st_size,
                            model_gram=gram.stat().st_size,working_float64_dictionary=d.a.nbytes),
                 packed_layout="column, view, y, x, rgb; little endian float32; delta is raw OLAT less the frozen dark",
                 gram_layout="symmetric Float64 Gram accumulated from raw float32 images, per-view weights and column norm",
                 columns=rows)
    write_json(receipt,summary)
    print("Indexed",path.parent.name,path.name,count,width,"native columns/views",flush=True)
    return summary


def index_all(args):
    dictionary={}
    root=args.work/"blind"
    for descriptor in sorted(root.glob("*.json")):
        job=e32.load(descriptor)
        if job.get("role")!="e36-dictionary":
            continue
        for task in job["tasks"]:
            scope=root/descriptor.stem/task["id"]
            if not (scope/"complete").is_file():
                continue
            summary=raw_index(args,scope,task)
            dictionary[f"{descriptor.stem}/{task['id']}"]=summary
    return dictionary


if __name__=="__main__":
    args=plan.args_for(argparse.ArgumentParser(description=__doc__))
    index_all(args)
