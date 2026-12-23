// Methods for the temporary E32Candidate partial class.
            private static void E39Audit(Snapshot s,E32Task t,string dir)
            {
                using var f = new StreamWriter(Path.Combine(dir,"candidates.csv"));
                f.WriteLine("index,free,occluded,fixture");
                Vector3 eye=CameraForAudit(t);
                int j=0;
                foreach(var p in t.x_pos) {
                    bool free=s.Free(p);
                    bool hidden=Physics.Linecast(eye,p,~0,QueryTriggerInteraction.Ignore);
                    bool fixture=!Physics.CheckBox(p+Vector3.up*.21f,new Vector3(.255f,.19f,.255f),Quaternion.identity,~0,QueryTriggerInteraction.Ignore);
                    f.WriteLine(Fields(j++,free?1:0,hidden?1:0,fixture?1:0));
                }
                using var log = new StreamWriter(Path.Combine(dir,"colliders.csv"));
                log.WriteLine("kind,count");
                foreach(var g in Object.FindObjectsOfType<Collider>().Where(c=>c.enabled && !c.isTrigger).GroupBy(c=>c.GetType().Name))
                    log.WriteLine(Fields(g.Key,g.Count()));
                foreach(var p in t.external_scene.hold_eyes.Concat(t.e36_eyes).Prepend(eye))
                    log.WriteLine(Fields("camera_blocked",Physics.CheckSphere(p,.06f,~0,QueryTriggerInteraction.Ignore)?1:0));
            }
            private static Vector3 CameraForAudit(E32Task t) => t.external_scene.train_eye;

            // One local file-backed mapping. Only seven xyz triples and a mask cross this boundary.
            private static void E39Physics(Snapshot scene,string dir)
            {
                var path=Path.Combine(dir,"physics.bin");
                using(var stream=new FileStream(path,FileMode.Create,FileAccess.ReadWrite,FileShare.ReadWrite)) stream.SetLength(128);
                using var map=System.IO.MemoryMappedFiles.MemoryMappedFile.CreateFromFile(path,FileMode.Open,null,128);
                using var m=map.CreateViewAccessor();
                var timer=Stopwatch.StartNew();
                int queries=0;
                m.Write(0,1);
                while(timer.Elapsed.TotalSeconds<900) {
                    int flag=m.ReadInt32(0);
                    if(flag==3) { File.WriteAllText(Path.Combine(dir,"queries.txt"),queries.ToString()); return; }
                    if(flag!=2) { System.Threading.Thread.Sleep(1); continue; }
                    int mask=0;
                    for(int i=0;i<7;i++) {
                        int j=8+i*12;
                        if(scene.Free(new Vector3(m.ReadSingle(j),m.ReadSingle(j+4),m.ReadSingle(j+8)))) mask |= 1<<i;
                    }
                    queries++;
                    m.Write(4,mask);
                    m.Write(0,1);
                    timer.Restart();
                }
                throw new TimeoutException("No local physics client.");
            }
