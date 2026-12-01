using System;
using System.Diagnostics;
using System.IO;
using System.Linq;
using UnityEngine;
using Lm = LightingMvp.ImageJacobianLm;

namespace LightingMvp.Editor
{
    public static partial class NativeRecoveryExperiment
    {
        private sealed partial class E21RoomStudy
        {
            private sealed partial class E27Trial
            {
                [Serializable] private sealed class E29Envelope
                {
                    public int version=2, cap, hard, off, lmEntry, seed, gaussianCalls, smallImprovements;
                    public int[] capMarks;
                    public string boundary, source, caseId, target, sceneReceipt, layoutReceipt, armId, method, schedule, inputReceipt,
                        queryPrefix, decisionsPrefix, cmaState;
                    public double scale, bestF, elapsed;
                    public double[] weights, incumbent, chart;
                    public string e31Phase, e31Damping, e31Chart;
                    public double e31Budget, e31NextDistance;
                    public double[] e31Distances;
                    public E27Result result;
                    public Lm.TrustBoundary trust;
                    [NonSerialized] public float[] incumbentResidual;
                }

                private E29Envelope e29ResumeState;
                private float[] e29IncumbentResidual;
                private double e29PastSeconds;
                private int e29GaussianCalls;
                private string E29CheckpointPath => Path.Combine(dir,"checkpoint-v2.state");
                private static string E29FileHash(string path)
                {
                    // Writers are flushed but still open at a model boundary. On Windows the
                    // reader must also share writes, otherwise a safe journal read fails.
                    using var stream=new FileStream(path,FileMode.Open,FileAccess.Read,FileShare.ReadWrite);
                    using var sha=System.Security.Cryptography.SHA256.Create();
                    return BitConverter.ToString(sha.ComputeHash(stream)).Replace("-", "").ToLowerInvariant();
                }

                private E29Envelope E29Load()
                {
                    var file=E29CheckpointPath;
                    var info=new FileInfo(file);
                    if(!info.Exists || info.Length<32 || info.Length>64*1024*1024) throw new InvalidDataException("Missing or oversized checkpoint.");
                    var bytes=File.ReadAllBytes(file);
                    var payload=bytes.Take(bytes.Length-32).ToArray();
                    using var sha=System.Security.Cryptography.SHA256.Create();
                    if(!sha.ComputeHash(payload).SequenceEqual(bytes.Skip(bytes.Length-32))) throw new InvalidDataException("Checkpoint checksum mismatch.");
                    using var data=new BinaryReader(new MemoryStream(payload));
                    var state=JsonUtility.FromJson<E29Envelope>(data.ReadString());
                    if(state==null || state.version!=2 || state.armId!=arm.id || state.method!=arm.method || state.cap!=arm.cap ||
                        state.caseId!=sample.id || state.schedule!=arm.e29Checkpoint || state.seed!=arm.seed || state.incumbent?.Length!=sample.truth.Length ||
                        state.result==null || state.result.cameras!=state.hard+state.off || state.result.cameras>arm.cap ||
                        state.boundary is not ("lm" or "cma_handoff") || state.boundary=="lm" && state.trust==null ||
                        state.boundary=="cma_handoff" && string.IsNullOrEmpty(state.cmaState))
                        throw new InvalidDataException("Unsupported checkpoint header or arm identity.");
                    if (arm.e31Ledger && (state.e31Budget != arm.e31Seconds || state.e31NextDistance != arm.e31NextDistance ||
                        (state.e31Damping ?? "") != (arm.e31Damping ?? "") || (state.e31Chart ?? "") != (arm.e31Chart ?? "")))
                        throw new InvalidDataException("E31 checkpoint controller, damping, or budget changed.");
                    // JsonUtility is used for inspection/identity only: return IEEE-754 values
                    // from the binary payload instead of round-tripping their decimal text.
                    state.scale=data.ReadDouble(); state.bestF=data.ReadDouble(); state.elapsed=data.ReadDouble();
                    state.result.initialLoss=data.ReadDouble();
                    state.weights=ReadDoubles(); state.incumbent=ReadDoubles(); state.chart=ReadDoubles();
                    state.incumbentResidual=ReadResidual();
                    if(state.boundary=="lm")
                    {
                        var q=state.trust;
                        q.initialLoss=data.ReadDouble(); q.bestLoss=data.ReadDouble(); q.currentLoss=data.ReadDouble(); q.probeScale=data.ReadDouble();
                        q.current=ReadDoubles(); q.best=ReadDoubles(); q.damping=ReadDoubles();
                        q.positionRadius=ReadDoubles(); q.intensityRadius=ReadDoubles(); q.residual=ReadResidual();
                    }
                    if(data.BaseStream.Position!=data.BaseStream.Length || state.queryPrefix!=E29FileHash(Path.Combine(dir,"query-log.csv")) ||
                        state.decisionsPrefix!=E29FileHash(Path.Combine(dir,"branch-trace.csv"))) throw new InvalidDataException("Checkpoint journal prefix changed.");
                    return state;
                    double[] ReadDoubles()
                    {
                        int n=data.ReadInt32();
                        if(n<1 || n>1024) throw new InvalidDataException("Invalid binary state vector length.");
                        var v=new double[n];
                        for(int i=0;i<n;++i)
                        {
                            v[i]=data.ReadDouble();
                            if(double.IsNaN(v[i]) || double.IsInfinity(v[i])) throw new InvalidDataException("Nonfinite checkpoint state.");
                        }
                        return v;
                    }
                    float[] ReadResidual()
                    {
                        int count=data.ReadInt32();
                        if(count!=E23Channels) throw new InvalidDataException("Checkpoint does not contain a full reference residual.");
                        var residual=new float[count];
                        for(int i=0;i<count;++i)
                        {
                            residual[i]=data.ReadSingle();
                            if(float.IsNaN(residual[i]) || float.IsInfinity(residual[i])) throw new InvalidDataException("Invalid checkpoint residual.");
                        }
                        return residual;
                    }
                }
                private void E29ValidateResume()
                {
                    var state=e29ResumeState;
                    if(state==null) return;
                    if(state.source!=result.sourceSha256 || state.target!=target.hash || state.scale!=target.scale ||
                        !state.weights.SequenceEqual(main.weights)) throw new InvalidDataException("Checkpoint target or exact mapping weights differ.");
                    if(state.incumbent.Length!=sample.truth.Length || state.chart.Length!=sample.truth.Length ||
                        !Legal(state.incumbent) || !Legal(state.chart)) throw new InvalidDataException("Checkpoint world rig is invalid.");
                    if(state.sceneReceipt!=E29FileHash(Path.Combine(dir,"scene.json")) ||
                        state.layoutReceipt!=E29FileHash(Path.Combine(dir,"layout-audit.csv")) ||
                        state.inputReceipt!=E29FileHash(Path.Combine(dir,"frozen-render-inputs.json"))) throw new InvalidDataException("Checkpoint assets, layout or camera receipt changed.");
                }

                private void E29Save(string boundary, double[] chart, int lmEntry, Lm.TrustBoundary trust, string cmaState=null,
                    int smallImprovements=0, string e31Phase=null, string stateFile=null)
                {
                    query.Flush(); decisions.Flush(); checkpoints.Flush(); e28Charts?.Flush();
                    var state=new E29Envelope { boundary=boundary, source=result.sourceSha256, target=target.hash, cap=arm.cap, seed=arm.seed,
                        armId=arm.id, caseId=sample.id, method=arm.method, schedule=arm.e29Checkpoint,
                        queryPrefix=E29FileHash(Path.Combine(dir,"query-log.csv")), decisionsPrefix=E29FileHash(Path.Combine(dir,"branch-trace.csv")),
                        layoutReceipt=E29FileHash(Path.Combine(dir,"layout-audit.csv")), sceneReceipt=E29FileHash(Path.Combine(dir,"scene.json")),
                        inputReceipt=E29FileHash(Path.Combine(dir,"frozen-render-inputs.json")),
                        scale=target.scale, weights=main.weights, result=result, incumbent=best, bestF=bestLoss, smallImprovements=smallImprovements,
                        chart=chart, lmEntry=lmEntry, hard=hardCamera, off=offCamera, capMarks=writtenCaps.ToArray(),
                        elapsed=watch.Elapsed.TotalSeconds-optimizeStart, trust=trust, cmaState=cmaState, gaussianCalls=e29GaussianCalls,
                        e31Phase=e31Phase, e31Damping=arm.e31Damping, e31Chart=arm.e31Chart, e31Budget=arm.e31Seconds,
                        e31NextDistance=arm.e31NextDistance, e31Distances=e31PlaneOverride };
                    if(e29IncumbentResidual?.Length!=E23Channels) throw new InvalidDataException("Checkpoint is missing true incumbent residual.");
                    using var mem=new MemoryStream();
                    using(var writer=new BinaryWriter(mem,System.Text.Encoding.UTF8,true))
                    {
                        writer.Write(JsonUtility.ToJson(state));
                        writer.Write(state.scale); writer.Write(state.bestF); writer.Write(state.elapsed); writer.Write(state.result.initialLoss);
                        Doubles(state.weights); Doubles(state.incumbent); Doubles(state.chart);
                        Floats(e29IncumbentResidual);
                        if(trust!=null)
                        {
                            writer.Write(trust.initialLoss); writer.Write(trust.bestLoss); writer.Write(trust.currentLoss); writer.Write(trust.probeScale);
                            Doubles(trust.current); Doubles(trust.best); Doubles(trust.damping); Doubles(trust.positionRadius); Doubles(trust.intensityRadius);
                            Floats(trust.residual);
                        }
                        void Doubles(double[] r) { writer.Write(r.Length); foreach(double v in r) writer.Write(v); }
                        void Floats(float[] r) { writer.Write(r.Length); foreach(float v in r) writer.Write(v); }
                    }
                    var bytes=mem.ToArray();
                    using var sha=System.Security.Cryptography.SHA256.Create();
                    var path=stateFile == null ? E29CheckpointPath : Path.Combine(dir, stateFile);
                    using(var file=new FileStream(path+".pending",FileMode.CreateNew,FileAccess.Write,FileShare.None))
                    { file.Write(bytes,0,bytes.Length); var hash=sha.ComputeHash(bytes); file.Write(hash,0,hash.Length); file.Flush(true); }
                    File.Move(path+".pending",path);
                    if (e31Phase == "shared_prefix")
                        WriteJson(dir, "shared-prefix.json", new E31Prefix
                        {
                            cameras = result.cameras, models = result.models, seconds = state.elapsed,
                            loss = bestLoss, theta = best, chart = chart, checkpointSha256 = E29FileHash(path)
                        });
                }

                private void E29RememberResidual(double[] rig, double f, float[] residual)
                {
                    if(!string.IsNullOrEmpty(arm.e29Checkpoint) && f<bestLoss && Legal(rig) && !E31TimedOut())
                        e29IncumbentResidual=(float[])residual.Clone();
                }

                private void E29CheckpointPolicy()
                {
                    var seed=e29ResumeState?.chart ?? sample.initial;
                    result.stop = RunLm(seed,arm.method,E28Left,"checkpoint_lm",stopping:!arm.e31Ledger)?.Stop ?? "insufficient_remaining_model_budget";
                }
            }
        }
    }
}
