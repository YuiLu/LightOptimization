// Appended to E32CandidateExperiment.cs only in the disposable E38-X host.
namespace LightingMvp.Editor
{
    public static partial class NativeRecoveryExperiment
    {
        private sealed partial class E32Candidate
        {
            [Serializable] private class XSource
            {
                public Vector3 position, rgb, direction;
                public float range, inner, outer;
                public bool spot;
            }

            private static string XName(Transform t) =>
                (t.parent ? XName(t.parent) + "/" : "") + t.name + "#" + t.GetSiblingIndex().ToString("D5");

            private static MeshRenderer[] XSurfaces() =>
                Object.FindObjectsOfType<MeshRenderer>().Where(x => x.enabled && x.sharedMaterial &&
                    x.GetComponent<MeshFilter>() && x.GetComponent<MeshFilter>().sharedMesh)
                    .OrderBy(x => XName(x.transform), StringComparer.Ordinal).ToArray();

            private static int XMaterials(string variant, System.Collections.Generic.List<Material> transient)
            {
                if (variant == "A") return 0;
                if (variant != "B" && variant != "C" && variant != "D")
                    throw new InvalidDataException("Expected A, B, C or neutral D.");
                int changed=0;
                var items=XSurfaces();
                for (int i=0;i<items.Length;i++) {
                    var rend=items[i];
                    var original=rend.sharedMaterial;
                    if(original.shader.name!="Universal Render Pipeline/Lit" || original.GetFloat("_Surface")!=0)
                        throw new InvalidDataException("Unsupported receiver " + original.shader.name);
                    if (variant!="D" && i%2==1) continue;
                    if(variant=="D" && original.IsKeywordEnabled("_EMISSION")) continue;
                    var m=new Material(original);
                    transient.Add(m);
                    rend.sharedMaterial=m;
                    if (variant=="B") m.SetColor("_BaseColor", m.GetColor("_BaseColor")*new Color(.58f,.8f,1,1));
                    if (variant=="C") {
                        m.SetFloat("_Smoothness",.88f);
                        m.SetFloat("_Metallic",.35f);
                    }
                    if (variant=="D") {
                        m.SetColor("_BaseColor",new Color(.6f,.6f,.6f,1));
                        m.SetTexture("_BaseMap",null);
                        m.SetFloat("_Smoothness",0); m.SetFloat("_Metallic",0);
                        m.SetFloat("_SpecularHighlights",0); m.EnableKeyword("_SPECULARHIGHLIGHTS_OFF");
                        m.SetFloat("_EnvironmentReflections",0); m.EnableKeyword("_ENVIRONMENTREFLECTIONS_OFF");
                    }
                    ++changed;
                }
                if (variant=="D") {
                    RenderSettings.ambientMode=AmbientMode.Flat;
                    RenderSettings.ambientLight=Color.black;
                    RenderSettings.reflectionIntensity=0;
                }
                if (changed==0) throw new InvalidDataException("No material change");
                return changed;
            }

            private static void XObjects(E32Task task) {
                if(task.x_objects==null || task.x_objects.Length==0) return;
                if(task.x_objects.Length!=2) throw new InvalidDataException("Two insertion fixtures expected");
                var shader=Shader.Find("Universal Render Pipeline/Lit");
                foreach(var point in task.x_objects) {
                    Vector3 Foot(float y) => new Vector3(point.x,y,point.z);
                    if (Physics.CheckBox(Foot(.2f),new Vector3(.26f,.196f,.26f),Quaternion.identity,~0,QueryTriggerInteraction.Ignore))
                        throw new InvalidDataException("Object intersects an existing collider");
                    foreach (var type in new[]{PrimitiveType.Sphere,PrimitiveType.Cube}) {
                        bool sphere=type==PrimitiveType.Sphere;
                        var go=GameObject.CreatePrimitive(type);
                        go.name=sphere ? "XProbeBall" : "XProbeReceiver";
                        // Render-only edit. Collider legality always belongs to the unedited solver scene.
                        Object.DestroyImmediate(go.GetComponent<Collider>());
                        go.transform.position=Foot(sphere?.175f:.015f);
                        go.transform.localScale=sphere?Vector3.one*.28f:new Vector3(.50f,.030f,.50f);
                        var m=new Material(shader);
                        m.SetColor("_BaseColor",new Color(.55f,.55f,.55f,1));
                        m.SetFloat("_Smoothness",0);m.SetFloat("_Metallic",0);
                        m.SetFloat("_SpecularHighlights",0);m.EnableKeyword("_SPECULARHIGHLIGHTS_OFF");
                        go.GetComponent<Renderer>().sharedMaterial=m;
                    }
                    Physics.SyncTransforms();
                }
            }

            private static void XGeometry(Snapshot scene, E32Task task, string dir)
            {
                using var raw=new BinaryWriter(File.Create(Path.Combine(dir,"triangles.f32")));
                using var table=new StreamWriter(Path.Combine(dir,"mesh.csv"));
                table.WriteLine("index,first_triangle,count,selected,path,shader");
                int count=0, i=0;
                foreach(var rend in XSurfaces()) {
                    var mf=rend.GetComponent<MeshFilter>();
                    var vertices=mf.sharedMesh.vertices.Select(v=>mf.transform.TransformPoint(v)).ToArray();
                    var idx=mf.sharedMesh.triangles;
                    foreach(int j in idx) { var v=vertices[j]; raw.Write(v.x); raw.Write(v.y); raw.Write(v.z); }
                    table.WriteLine(Fields(i,count,idx.Length/3,i%2==0?1:0,
                        XName(mf.transform).Replace(",","_"),rend.sharedMaterial.shader.name));
                    count+=idx.Length/3; ++i;
                }
                using var boxes=new StreamWriter(Path.Combine(dir,"bounds.csv"));
                boxes.WriteLine("cx,cy,cz,sx,sy,sz,qx,qy,qz,qw");
                foreach(var collider in Object.FindObjectsOfType<Collider>().Where(c=>!c.isTrigger && c.enabled)) {
                    if (!(collider is BoxCollider c)) throw new InvalidDataException("Non-box Collider type: "+collider);
                    var p=c.transform.TransformPoint(c.center);
                    var s=Vector3.Scale(c.size,c.transform.lossyScale);
                    var q=c.transform.rotation;
                    boxes.WriteLine(Fields(p.x,p.y,p.z,s.x,s.y,s.z,q.x,q.y,q.z,q.w));
                }
                var g=scene.Backend.CaptureCameraGeometry(0);
                Save(dir,"meta.json",new XCamera { near=g.near,far=g.far,world=Matrix(g.view.inverse),
                     projection=Matrix(g.projection),triangles=count });
            }

            [Serializable] private class XCamera
            {
                public float near,far;
                public float[] world,projection;
                public int triangles;
            }

            private static void XBasis(Snapshot scene,E32Task t,string dir)
            {
                if (t.views.Length!=1 || t.x_samples.Length!=10000 || t.x_samples.Distinct().Count()!=10000)
                    throw new InvalidDataException("Basis sampling contract");
                var frame=new float[ChannelsPerView];
                using var output=new BinaryWriter(File.Create(Path.Combine(dir,"basis.f32")));
                void Capture() {
                    scene.Backend.CaptureRgb(0,frame);
                    foreach(var i in t.x_samples) for(int j=0;j<3;j++) output.Write(frame[3*i+j]);
                }
                scene.Apply(Array.Empty<Lamp>(),LightShadows.None);
                Capture();
                var slot=scene.Lights[0];
                slot.shadows=LightShadows.None; slot.enabled=true;
                slot.intensity=1;
                slot.type=LightType.Directional;
                foreach(var dir0 in t.x_dir) {
                    slot.transform.rotation=Quaternion.LookRotation(-dir0);
                    Capture();
                }
                slot.type=LightType.Point;
                slot.intensity=t.x_power;
                slot.range=t.x_range;
                foreach(var p in t.x_pos) {
                    slot.transform.position=p;
                    Capture();
                }
                if (t.pool_override?.Length>0) {
                    slot.range=Range;
                    using var dict=new BinaryWriter(File.Create(Path.Combine(dir,"columns.f32")));
                    foreach(var p in t.pool_override) {
                        if (!scene.Free(p)) throw new InvalidDataException("Illegal uniform pool");
                        scene.Capture(new[]{new Lamp {p=p,intensity=1}},LightShadows.Hard,frame);
                        foreach(var i in t.x_samples) for(int j=0;j<3;j++) dict.Write(frame[3*i+j]);
                    }
                }
            }

            private static void XRender(Snapshot scene,E32Task task,string dir)
            {
                bool fixedK=task.x_rig==null || task.x_rig.Length==0;
                if(task.method=="empty") {
                    File.WriteAllBytes(Path.Combine(dir,"full.rgb"),Pack(scene.Capture(Array.Empty<Lamp>(),LightShadows.Hard)));
                    File.WriteAllText(Path.Combine(dir,"atlas.txt"),"empty");
                    return;
                }
                if (fixedK && !scene.Legal(task.rig)) {
                    File.WriteAllText(Path.Combine(dir,"failure.txt"),"Invalid fixed K input");
                    return;
                }
                if (!fixedK && task.x_rig.Length!=scene.Lights.Length) throw new InvalidDataException("Bad slot count");
                var rig=fixedK ? task.rig : task.x_rig.Select(l=>new Lamp {
                    p=l.position,intensity=Mathf.Max(1e-10f,l.rgb.x,l.rgb.y,l.rgb.z)}).ToArray();
                scene.Capture(Array.Empty<Lamp>(),LightShadows.Hard);
                if (fixedK) {
                    using var calibrator=new ShadowAtlasObserver(scene.Lights){E37OrderOnly=true};
                    var order=new string[task.views.Length];
                    scene.Capture(rig,LightShadows.None,atlas:calibrator,signatures:order);
                    var ids=order[0].Split(';').Select(int.Parse).ToArray();
                    if (order.Distinct().Count()!=1 || !ids.OrderBy(j=>j).SequenceEqual(Enumerable.Range(1,rig.Length)))
                        throw new InvalidDataException("Unstable cross-view slot order");
                    var orig=(Light[])scene.Lights.Clone();
                    for(int j=0;j<orig.Length;j++) scene.Lights[j]=orig[ids[j]-1];
                    File.WriteAllText(Path.Combine(dir,"calibration.txt"),string.Join("/",order));
                }
                if (!fixedK) for(int j=0;j<rig.Length;j++) {
                    var l=scene.Lights[j];
                    var p=task.x_rig[j];
                    l.type=p.spot ? LightType.Spot : LightType.Point;
                    l.transform.rotation=Quaternion.LookRotation(p.direction);
                    if(p.spot) { l.spotAngle=p.outer; l.innerSpotAngle=p.inner; }
                    l.range=p.range;
                    l.color=new Color(p.rgb.x,p.rgb.y,p.rgb.z,1)/rig[j].intensity;
                    l.color=l.color.gamma;
                }
                var sig=new string[task.views.Length];
                using var obs=new ShadowAtlasObserver(scene.Lights);
                using var file=new StreamWriter(Path.Combine(dir,"atlas.txt"));
                void Render(Lamp[] r,string id) {
                    var data=scene.Capture(r,LightShadows.Hard,atlas:obs,signatures:sig);
                    File.WriteAllBytes(Path.Combine(dir,id+".rgb"),Pack(data));
                    file.WriteLine(id+" "+string.Join("/",sig));
                }
                Render(rig,"full");
                if(task.x_edits) for(int i=0;i<rig.Length;i++) {
                    var edited=(Lamp[])rig.Clone();
                    edited[i].intensity*=.5f;
                    Render(edited,"dim"+(i+1));
                }
            }

            private static void XTime(Snapshot scene,string dir,Stopwatch watch)
            {
                using var ledger=new StreamWriter(Path.Combine(dir,"charge.csv"));
                ledger.WriteLine("total_s,images,render_s,readback_s");
                ledger.WriteLine(Fields(watch.Elapsed.TotalSeconds,scene.Backend.RenderCount,
                    scene.Backend.RenderSeconds,scene.Backend.ReadbackSeconds));
            }
        }
    }
}
