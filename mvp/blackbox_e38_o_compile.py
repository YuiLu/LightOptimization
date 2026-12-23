"""Compile the frozen overlays without loading any scene or modifying the active Unity project."""
import argparse
import subprocess
from pathlib import Path
from blackbox_e38_o_native import (ROOT,W,UNITY,P,staged,sources,bind_u0,write_frozen,sha)


def compile_overlay(project, unity, standalone=False):
    data=unity.parent/'Data'
    cmd=[str(data/'NetCoreRuntime/dotnet.exe'),str(data/'DotNetSdkRoslyn/csc.dll')]
    artifact=next((project/'Library/Bee/artifacts').glob('*/Assembly-CSharp-Editor.rsp')).parent
    with staged(P,sources()) as files:
        for backend in ('O0','O1'):
            if backend=='O1':
                bind_u0(files)
            dst=W/'compile'/backend
            dst.mkdir(exist_ok=True,parents=True)
            for name,part in [('Assembly-CSharp','Runtime'),('Assembly-CSharp-Editor','Editor')]:
                rsp=(artifact/f'{name}.rsp').read_text(encoding='utf-8-sig').splitlines()
                args=[]
                for line in rsp:
                    if line.startswith(('-out:', '-refout:', '"Assets/', '-analyzer:', '/additionalfile:')):
                        continue
                    if 'Assembly-CSharp.ref.dll' in line:
                        line=f'-r:"{(dst/"Assembly-CSharp.dll").as_posix()}"'
                    args.append(line)
                paths = sorted((P/'Assets/LightingMvp'/part).rglob('*.cs'))
                if standalone and part=='Editor':
                    paths.append(ROOT/'mvp/E38AutoLight.cs')
                args.extend(f'"{p.as_posix()}"' for p in paths)
                args.append(f'-out:"{(dst/(name+".dll")).as_posix()}"')
                path=dst/(name+'.rsp')
                path.write_text('\n'.join(args),encoding='utf8')
                subprocess.run([*cmd,'@'+str(path)],cwd=project,check=True)
                print(backend,name,len(paths),sha((dst/(name+'.dll')).read_bytes()),flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--project',type=Path,default=ROOT.parent/'LightOptimization/Light')
    ap.add_argument('--unity',type=Path,default=UNITY)
    ap.add_argument('--autolight',action='store_true')
    a=ap.parse_args()
    compile_overlay(a.project.resolve(),a.unity.resolve(),a.autolight)
