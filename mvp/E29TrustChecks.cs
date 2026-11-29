using System;
using System.Collections.Generic;
using System.Globalization;
using System.Linq;
using LightingMvp;
using Lm = LightingMvp.ImageJacobianLm;

internal static class E29TrustChecks
{
    private static readonly double[] Start={.12,.25,.2,.3};
    private static readonly double[] Truth={.78,.53,.81,.55};
    private static readonly double[] Units={1,1,1,1};
    private const int Count=8;
    private static double[] Render(double[] q) => new[]{Math.Exp(q[0]),q[1]+q[0]*q[2],Math.Tanh(2*q[2])+q[1]*.2,Math.Exp(2*q[3]),
        q[0]+q[3]*q[1],q[3]+q[0]*q[1],q[2]+q[0]*q[1],q[1]+q[2]*q[3]};
    private static Lm.TrustSettings Settings() => new Lm.TrustSettings
    {
        Layout=Lm.TrustLayout.Legacy(Units,new[]{.02,.02,.02,.04}), Budget=180, Iterations=40, FixedProbeScale=true,
        NormalMode=Lm.TrustNormalMode.LampScaledDense, ProbeAllowed=Legal, CandidateAllowed=Legal, FinalAllowed=Legal
    };
    private static bool Legal(double[] q) => q.All(p=>p>=.05&&p<=.90);
    private static void Assert(bool value,string text) { if(!value) throw new InvalidOperationException(text); }
    private static Lm.TrustResult Execute(Lm.TrustSettings s,List<string> queries)
    {
        var target=Render(Truth);
        s.Query=(i,phase,q,f,j,h)=>queries.Add(string.Join("|",i,phase,j,h.ToString("R",CultureInfo.InvariantCulture),string.Join(";",q.Select(x=>x.ToString("R",CultureInfo.InvariantCulture)))));
        return Lm.RunTrust(Start,Count,(q,phase,r)=>
        {
            var p=Render(q); double f=0;
            for(int i=0;i<Count;++i) { double d=p[i]-target[i]; r[i]=(float)d; f+=d*d; }
            return f;
        },s);
    }
    private static void Main()
    {
        var complete=new List<string>(); var restart=new List<string>();
        var baseline=Execute(Settings(),complete);
        Assert(baseline.BestLoss<1e-10,"Baseline failed synthetic control.");
        Lm.TrustBoundary saved=null;
        var config=Settings(); config.PauseAtBoundary=s=>{ if(s.accepted<2) return false; saved=s; return true; };
        var paused=Execute(config,restart); Assert(paused.Stop=="checkpoint_paused" && saved!=null,"No accepted model boundary.");
        config=Settings(); config.ResumeBoundary=saved;
        var resumed=Execute(config,restart);
        Assert(complete.SequenceEqual(restart) && baseline.Best.SequenceEqual(resumed.Best) && baseline.BestLoss==resumed.BestLoss && baseline.Stop==resumed.Stop,"Restart changed exact query sequence, incumbent or stop.");
        config=Settings(); config.ResumeBoundary=saved; config.Budget--;
        bool bad=false;try {Execute(config,new List<string>());} catch(ArgumentException) {bad=true;}
        Assert(bad,"Altered checkpoint budget accepted.");
        for(int depth=1;depth<=2;++depth)
        {
            config=Settings(); config.SecantLimit=depth;
            var q=new List<string>(); var updates=new List<Lm.TrustSecantEvent>();config.Secant=e=>updates.Add(e);
            var secant=Execute(config,q);
            Assert(secant.SecantModels>0 && secant.BestLoss<1e-10 && secant.IllegalAccepted==0 && secant.Evaluations<=config.Budget,"Secant path did not recover legally.");
            Assert(updates.Any(e=>e.RefreshReason=="reuse" && e.ActualStep.Length==4) && updates.All(e=>e.ReuseCount<=depth),"Secant safety or accounting broken.");
        }
        config=Settings(); config.SecantLimit=2;config.SecantChartChanged=(a,b)=>true;
        Assert(Execute(config,new List<string>()).SecantModels==0,"Reused across a chart change without transport.");
        Console.WriteLine("Exact full-FD resume, rejection of changed budget, legal secants, and chart refresh passed.");
    }
}
