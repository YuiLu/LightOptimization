"""Frozen E31 v2 matrix. A declared dependency may fill a snapshot or method, never remove a required trial."""

from blackbox_e30 import MIX, PLANES, POINT

BASE = "0480fbabea23be66a371e8ba5fed78cce594e39a"
INDEP = ("independent-fixed-p1", "independent-fixed-p2", "independent-color-p1", "independent-color-p2")
SPOT = PLANES[:1] + PLANES[2:3]
B_CASES = (PLANES[0], PLANES[1], PLANES[2], PLANES[3])
OFF = ("complex-double-p4", MIX[0], MIX[1], MIX[3])
VIEWS = (PLANES[0], PLANES[1])
SEEDS = (1701, 1709, 1723)
DISTANCES = (0, .5, 1, 2, 4)
OLD_CHECKPOINTS = {"WF35-S":"WF35", "new-4211":"new-4211", "color-full-4211-xyziuv":"color-full-4211-xyziuv",
                   "C13-S":"C13", "C16-S":"C16", "L6-S":"L6-I"}
IMAGE_MARKS = (1500, 4725, 9450, 14175)
TIME_MARKS = (60, 120, 180, 240, 300)
CEILING = 1_000_000


def ident(stage, name, label):
    return f"{stage}-{name}-{label}"


class Matrix:
    def __init__(self, evidence):
        self.evidence = evidence
        self.cases = {}
        self.arms = []
        self.references = []

    def case(self, name, **spec):
        if name in self.cases and self.cases[name] != spec:
            raise ValueError(f"Ambiguous case {name}")
        self.cases[name] = spec
        return name

    def arm(self, stage, name, label, *, distance=0, method="C3", budget=300, cap=CEILING, policy="e31-lm", **config):
        if name not in self.cases:
            raise ValueError(f"Missing case declaration {name}")
        key = ident(stage, name, label)
        self.arms.append(dict(id=key, stage=stage, case=name, label=label, method=method, e28=True, policy=policy, cap=cap,
                              e28AnchorDirection=method == "C3", e30WorldTrust=True, e30Distance=distance, e31Ledger=True,
                              e31Seconds=budget, **config))
        return key

    def reference(self, requirement, receipt, *, use="historical_control"):
        if receipt not in self.evidence.records:
            raise ValueError(f"Missing E30 receipt {receipt}")
        self.references.append(dict(requirement=requirement, receipt=receipt, use=use))


def design(evidence):
    p=Matrix(evidence)
    for name in MIX:
        p.case(name,kind="e30",receipt=f"C-core-{name}-L0")
    for name in SPOT:
        p.case(name,kind="e30",receipt=f"A-online-{name}-L0")
    for name in INDEP:
        p.case(name,kind="e30",receipt=f"C-independent-{name}-L0")
    for name in POINT:
        p.case(name,kind="e30",receipt=f"R-{name}-baseline")
    for name in ("complex-GT-P28","complex-GT-P42"):
        p.case(name,kind="e30",receipt=f"F-reference-{name}-matched")
    a_final="A-online-complex-mix-C-p2-L0.5"
    p.case("historical-plane",kind="snapshot",parent=MIX[-1],receipt=a_final,charge=True)
    p.case("historical-sphere",kind="snapshot",parent=MIX[-1],receipt=f"A-online-{MIX[-1]}-L0",charge=True)
    p.reference("A2/U7",a_final)
    p.reference("A2/U7","F-visual-failure-snapshot-color-mix-research")
    for a in evidence.manifests["R"]["arms"]:
        p.reference("R",a["id"])
    for name in (*POINT,*SPOT,MIX[-1]):
        p.reference("R-six",p.cases[name]["receipt"],use="strict_same_environment")
    for a in evidence.manifests["A-fixed"]["arms"]:
        p.reference("A1",a["id"],use="fixed_native")
    for a in evidence.manifests["G1-native"]["arms"]:
        p.reference("G1",a["id"],use="numeric_baseline")
    for a in evidence.manifests["G2-state"]["arms"]:
        p.reference("G2",a["id"])
    for a in evidence.manifests["F-visual"]["arms"]:
        p.reference("U7",a["id"])
    valid_f2 = [a for a in evidence.manifests["F-reference"]["arms"] if a["label"] not in ("fixed_power","nominal_color")]
    for a in valid_f2 + evidence.manifests["F-calibration-gauge"]["arms"]:
        p.reference("U7-F2",a["id"],use="valid_domain_control")
    for a in evidence.manifests["C-oracle-base"]["arms"]+evidence.manifests["C-oracle"]["arms"]:
        p.reference("C1/U3",a["id"])
    for a in evidence.manifests["D-online"]["arms"]+evidence.manifests["D-branch-snapshot"]["arms"]:
        p.reference("U5",a["id"])

    for name in (*MIX,*SPOT,*INDEP):
        for d in ((0,) if name in INDEP else (0,2,.5)):
            hist=f"{'C-core' if name in MIX else 'C-independent' if name in INDEP else 'A-online'}-{name}-L{d:g}"
            if hist not in evidence.records:
                hist=f"A-online-{name}-L{d:g}"
            p.arm("S-long",name,f"L{d:g}",distance=d,historical=hist if hist in evidence.records else None)
    for name in MIX:
        for seed in SEEDS:
            p.arm("S-cma",name,f"s{seed}",policy="e29-cma",seed=seed,e29CmaCap=1890,historical=f"C-cma-{name}-L0-s{seed}")
    for name,d in ((MIX[0],0),(MIX[-1],0),(INDEP[0],0),(SPOT[0],.5)):
        for mode in ("heuristics","restart_once"):
            p.arm("S-stop",name,mode,distance=d,e31Stop=mode,paired_to=ident("S-long",name,f"L{d:g}"))

    for name in B_CASES:
        for d in (0,2,.5):
            p.reference("A1-short",f"A-online-{name}-L{d:g}")
        for budget, cap, label in ((300,CEILING,"long"),(0,1500 if name==SPOT[1] else 4725,"short")):
            p.arm("A-dynamic",name,label,budget=budget,cap=cap,e31Chart="dynamic",requires="dynamic-chart")
    have={(a["case"],a["method"],a.get("e30Distance",0)) for a in evidence.manifests["A-fixed"]["arms"]}
    for name in B_CASES:
        for state in ("initial","final","gt"):
            name0=f"{name}-{state}"
            a=next(q for q in evidence.manifests["A-fixed"]["arms"] if q["case"]==name0)
            key=p.case(f"fixed-{name0}",kind="e30",receipt=a["id"])
            for d in DISTANCES:
                if (name0,"H1",d) not in have:
                    p.arm("A-fixed",key,f"H1-L{d:g}",method="H1",distance=d,budget=0,cap=4725,policy="e30-plane-audit",e29State=state)
    newer=[]
    for name in B_CASES:
        key=p.case(f"long-final-{name}",kind="snapshot",parent=name,receipt=ident("S-long",name,"L0"),charge=False)
        newer.append(key)
    for name in VIEWS:
        newer.append(p.case(f"weak-{name}",kind="weak",parent=name,receipt=f"D-fixed-{name}-plane-H1",multiple=.5))
    for name in newer:
        for d in DISTANCES:
            for method in ("H1","C3"):
                p.arm("A-fixed",name,f"{method}-L{d:g}",distance=d,method=method,budget=0,cap=4725,policy="e30-plane-audit",e29State="extra")
    for name in ("historical-plane","historical-sphere"):
        for d in (0,.5,2):
            p.arm("A-snapshot",name,f"L{d:g}-long",distance=d,uses_history=True)
            p.arm("A-snapshot",name,f"L{d:g}-short",distance=d,budget=0,cap=4725,uses_history=True)
    for name in (*MIX,*SPOT):
        for origin,to in ((.5,0),(0,.5),(0,0),(.5,.5)):
            for short in (False,True):
                p.arm("A-order",name,f"{origin:g}-to-{to:g}"+("-short" if short else ""),distance=origin,
                      budget=0 if short else 300,cap=(1500 if name==SPOT[1] else 4725) if short else CEILING,
                      policy="e31-switch",e31NextDistance=to,requires="chart-switch")
    for name in B_CASES:
        for state in ("initial","final","gt"):
            p.arm("B-fixed",f"fixed-{name}-{state}","three-proposals",cap=4725,budget=0,policy="e31-damping-audit",
                  require_subarms=["B0","B1","B2"],requires="damping")
        p.arm("B-online",name,"B2",e31Damping="B2",paired_to=ident("S-long",name,"L0"),requires="damping")
        p.arm("B-online",name,"B-diag",e31Damping="diag",paired_to=ident("S-long",name,"L0"),requires="damping")
    p.arm("B-online",SPOT[0],"B1",e31Damping="B1",paired_to=ident("S-long",SPOT[0],"L0"),requires="damping")
    for name in INDEP:
        p.arm("B-independent",name,"B2",e31Damping="B2",paired_to=ident("S-long",name,"L0"),requires="damping")
    for name in VIEWS:
        for d in (2,.5):
            p.arm("B-combined",name,f"L{d:g}-B2",distance=d,e31Damping="B2",paired_to=ident("S-long",name,f"L{d:g}"),requires="damping")

    for name in OFF:
        off=name+"-Off"
        p.case(off,kind="e30",receipt=f"C-off-{off}-L0")
        for d in (0,2):
            p.reference("U3-Off",f"C-off-{off}-L{d:g}")
        p.arm("C-off",off,"L0.5",method="Off",distance=.5)
        p.arm("C-off",off,"B2",method="Off",e31Damping="B2",requires="damping")
    for name in MIX:
        for l in (1,2):
            key=f"{name}-oracle-L{l}"
            control=f"C-oracle-base-{key}-C0"
            p.case(key,kind="e30",receipt=control)
            # Previously successful hard C3 rows stay as known native controls.
            if not evidence.result(control)["pass"]:
                p.arm("C-local-audit",key,"H1",method="H1",budget=0,cap=4725,policy="e30-view-audit",e29State="initial")
                p.arm("C-local-audit",key,"C3",budget=0,cap=4725,policy="e30-view-audit",e29State="initial")
                for count in (3,8):
                    for kind in ("single","pair"):
                        p.arm("C-branch",key,f"{kind}-{count}",budget=0,cap=1500 if count==3 or (name==MIX[1] and l==1) else 4725,
                              policy="e31-view-branches",e31BranchKind=kind,e31Models=count,requires="view-branches")
            if l==2 and name in (MIX[1],MIX[3]):
                for d in (0,.5,2):
                    p.arm("C-oracle-spot",key,f"L{d:g}",distance=d)
                p.arm("C-oracle-spot",key,"B2",e31Damping="B2",requires="damping")
                off=p.case(key+"-Off",kind="e30",receipt=f"C-oracle-base-{key}-Off-Off")
                for view in range(3):
                    p.arm("C-off-view",off,f"V{view}",method="Off",policy="e31-single-view",e31View=view,requires="view-branches")
                p.arm("C-off-view",off,"branch8",method="Off",policy="e31-view-branches",budget=0,cap=4725,e31BranchKind="single",e31Models=8,requires="view-branches")
        for lamps in ((0,1),(0,1,2),(0,1,2,4)):
            label="L"+"".join(str(i+1) for i in lamps)
            key=p.case(f"{name}-{label}",kind="subset",parent=name,active=lamps)
            p.arm("C-ladder",key,"L0")
            p.arm("C-ladder",key,"selected-or-L2",selection="ladder",requires="selection")
        p.arm("C-joint",name,"B4",policy="e28-hybrid")
        p.arm("C-joint",name,"selected",selection="best",requires="selection")
        for seed in SEEDS:
            p.arm("C-joint",name,f"selected-CMA-s{seed}",policy="e29-cma",seed=seed,e29CmaCap=1890,selection="best",requires="selection")
    for name in INDEP:
        for seed in SEEDS:
            p.arm("C-independent-cma",name,f"s{seed}",policy="e29-cma",seed=seed,e29CmaCap=1890)
    for kind,parent,seeds in (("fixed",INDEP[0],(2411,2417)),("color",INDEP[2],(2421,2427))):
        for seed in seeds:
            for tier,d,angle in ((10,.1,5),(20,.2,10),(30,.3,25)):
                key=p.case(f"envelope-{kind}-{seed}-{tier}",kind="start",parent=parent,seed=seed,distance=d,angle=angle)
                p.arm("D-envelope",key,"L0")
                p.arm("D-envelope",key,"selected",selection="best",requires="selection")
    for scene,gseed in (("complex",2501),("room",2503)):
        for variant,parent in (("fixed",MIX[0]),("color",MIX[-1])):
            seeds=(2511,2521) if scene=="complex" else (2531,2541)
            for idx,seed in enumerate(seeds):
                key=p.case(f"confirm-{scene}-{variant}-p{idx+1}",kind="fixture",parent=parent,seed=seed,
                           gt_seed=gseed,scene=scene,distance=(.2,.3)[idx],angle=(10,25)[idx])
                p.arm("D-confirm",key,"L0")
                p.arm("D-confirm",key,"selected",selection="best",requires="selection")
    for name in ("complex-GT-P28","complex-GT-P42"):
        p.arm("D-point",name,"independent")
        key=p.case(name+"-neutral",kind="neutral",parent=name)
        p.arm("D-point",key,"neutral")

    for name,n in zip(VIEWS,(16,15)):
        for views in (3,5):
            p.arm("U5-online",name,f"V{views}-time",e30FitViews=views)
            p.arm("U5-online",name,f"V{views}-models",budget=0,e30FitViews=views,e31Models=n)
        key=p.case(f"view-snapshot-{name}",kind="snapshot",parent=name,receipt=f"D-online-{name}-L0-three",charge=False)
        for models in (3,8):
            for mask in (1,2,4,3,5,6,7):
                p.arm("U5-branches",key,f"mask{mask}-n{models}",budget=0,cap=4725,e30FitViews=3,
                      policy="e31-view-branches",e31ViewMask=mask,e31Models=models,requires="view-branches")
    for name in (POINT[0],POINT[2],MIX[-1],"complex-GT-P42"):
        p.arm("U6-cache",name,"full")
        for label in ("once","selective"):
            p.arm("U6-cache",name,label,e31Cache=label,requires="response-cache",paired_to=ident("U6-cache",name,"full"))
    p.arm("U7-visual","historical-plane","fixed-two",budget=0,cap=4725,e31Models=2,uses_history=True)
    # Historical-plane L0-long in A-snapshot is the 300s visual-snapshot research counterpart.

    for name in (POINT[0],POINT[2],*VIEWS):
        for repeat in range(1,4):
            for gpu in (False,True):
                p.arm("G1-timing",name,f"{'GPU' if gpu else 'CPU'}-{repeat}",budget=0,cap=4725,policy="e28-timed",
                      gpu=gpu,e30StableNumeric=True,e31Warm=True)
    for name,d in ((SPOT[1],.5),(SPOT[0],2),(MIX[-1],.5),(MIX[-1],2)):
        p.arm("G1-coordinate",name,f"L{d:g}",policy="e28-spot-audit",distance=d,cap=4725,budget=0,e30StableNumeric=True)
    for name in (POINT[0],POINT[2],MIX[-1]):
        final=p.case(name+"-gram-final",kind="snapshot",parent=name,
                     receipt=(p.cases[name]["receipt"] if name!=MIX[-1] else f"C-core-{name}-L0"),charge=False)
        for key in (name,final):
            p.arm("U8-parity",key,"full",budget=0,cap=4725,policy="e31-gram-parity",e30StableNumeric=True,
                  requires="gpu-gram")
    for name in (POINT[2],MIX[-1]):
        for repeat in range(1,4):
            for gpu in (False,True):
                p.arm("U8-timing",name,f"{'GPU' if gpu else 'CPU'}-{repeat}",e31NormalGpu=gpu,e31Warm=True,
                      e30StableNumeric=True,requires="gpu-gram-pass")
    for name,old in OLD_CHECKPOINTS.items():
        key=p.case(f"u1-{name}",kind="historical",parent=old)
        for label in ("continuous","same-process"):
            p.arm("U1-replay",key,label,budget=0,cap=4725,e29Checkpoint="continuous" if label=="continuous" else "difficult",
                  e30SameProcessResume=label=="same-process",policy="e29-checkpoint",requires="historical-proof")
    for origin,to in ((.5,0),(0,.5)):
        for type0 in ("continuous","same","cross"):
            p.arm("G2-switch",MIX[-1],f"{origin:g}-to-{to:g}-{type0}",policy="e31-switch",distance=origin,
                  e31NextDistance=to,e31ControllerCheckpoint=type0,requires="controller-checkpoint")
    for label in ("dynamic","B2"):
        for mode in ("continuous","same"):
            p.arm("G2-method",SPOT[0],f"{label}-{mode}",policy="e29-checkpoint",e29Checkpoint="continuous" if mode=="continuous" else "difficult",
                  e30SameProcessResume=mode=="same",e31Chart=label if label=="dynamic" else "",e31Damping=label if label=="B2" else "",
                  requires="controller-checkpoint")
    if len({a["id"] for a in p.arms})!=len(p.arms):
        raise ValueError("Duplicate E31 planned arm ID")
    return dict(
        version=2, base=BASE, time_seconds=300, image_marks=IMAGE_MARKS, time_marks=TIME_MARKS,
        safety_ceiling=CEILING, device="RTX 4070 Ti SUPER / Unity 2022.3.62f3c1 / URP 14.0.12 / Direct3D11",
        original_stop="E30 e28-base uses natural no_decreasing_step and near_zero_residual. Enabled small-improvement/stall heuristic is a separate S2 control.",
        single_restart="On the first no_decreasing_step only. Start from the recorded incumbent in the same chart, with nominal FD, radii and damping. At most 3 extra models.",
        ranked_selection="Before D1/D2: preserve both Spot successes and require >0 additional recovered historical independent mixed starts versus S-long. Rank independent gains, then original mixed gains, then worst error. Default sphere.",
        dynamic=dict(distances=[.5,1,2,4], near_tie=.01, minimum_gain=.01, maximum_transform_norm=8, initial_preference=[2,1,4,.5],
                     timing="Build one spherical survey FD per model, select each Spot independently, freeze the chart and rebuild FD on it. All camera captures are charged."),
        damping=dict(relative_cutoff=1e-9,ridge=1e-4,operator_norm=2,lambda_initial=.002,physical_equivalence=1e-8),
        response_cache=dict(position_m=.01,log_power=.02,log_chroma=.015,angle_deg=.5,min_rho=.25,max_rho=2,raw_hdr=True),
        parity=dict(relative=1e-4,absolute=1e-12,step_cosine=.99999),
        cases=p.cases, arms=p.arms, historical=p.references,
    )


def addendum(plan, evidence):
    """Additional, explicitly identified controls for states unavailable in the E30 archive."""
    p = Matrix(evidence)
    for name in (*MIX, POINT[0], "historical-plane", "historical-sphere"):
        p.case(name, **plan["cases"][name])
    for name, distance in (("historical-plane", .5), ("historical-sphere", 0)):
        old = plan["cases"][name]["receipt"]
        images = evidence.result(old)["cameras"]
        label = f"L{distance:g}-hot"
        arm = p.arm("A-fresh-hot", MIX[-1], label, distance=distance, policy="e29-checkpoint",
                    e29Checkpoint="e31_snapshot", e30SameProcessResume=True, e31BoundaryImages=images)
        case = p.case("new-prefix-" + name, kind="shared-prefix", parent=MIX[-1], receipt=arm)
        for chart in (0, .5, 2):
            p.arm("A-fresh-cold", case, f"L{chart:g}-long", distance=chart, uses_history=True, paired_to=arm)
            p.arm("A-fresh-cold", case, f"L{chart:g}-short", distance=chart, budget=0, cap=4725, uses_history=True)

    controlled = p.case("cache-local-control", kind="near-start", parent=POINT[0], fraction=.015)
    p.arm("U6-positive", controlled, "full")
    p.arm("U6-positive", controlled, "once", e31Cache="once", requires="response-cache",
          paired_to=ident("U6-positive", controlled, "full"))

    for name in B_CASES:
        case = f"fixed-{name}-initial"
        p.case(case, **plan["cases"][case])
        p.arm("G1-B2-numeric", case, "stable-C3", budget=0, cap=4725, gpu=True, policy="e28-spot-audit",
              e30StableNumeric=True, e31Damping="B2")

    amendments = {a["id"]: {"method": "Off", "e28AnchorDirection": False} for a in plan["arms"]
                  if a["stage"] == "U1-replay" and a["case"] == "u1-L6-S"}
    for a in plan["arms"]:
        if a["stage"] == "G2-switch":
            amendments[a["id"]] = {
                "e29Checkpoint": "e31_switch", "e30SameProcessResume": a["e31ControllerCheckpoint"] == "same",
            }
        elif a["stage"] == "U8-timing":
            amendments[a["id"]] = {"e31Warm": True}
        elif a["stage"] == "C-local-audit":
            amendments[a["id"]] = {"policy": "e31-three-view-audit"}
    return dict(
        notes={
            "A2": "E30 has terminal parameters but no exact state at these two budgets. Capture the first complete new boundary at or after the historical camera count, pair exact hot resume and cold restarts.",
            "G2": "Switch at five complete prefix models for deterministic checkpoint replay. A3 retains its registered approximate half-budget boundaries.",
            "U1": "L6 uses its original matched Off objective and solver from L6-I. Four candidates reuse local matching E30 targets; C13 and C16 receive matching targets on local Classroom assets.",
            "U6": "Extra single fixture near a Point incumbent is an offline positive control to exercise one real raw-response reuse. White color change limit is 2 Mired.",
            "D1": "Each direction is accepted jointly at all three distances so the same lamp moves along the same world ray at every tier. Positions and aim use separate deterministic per-lamp streams.",
            "C1": "The local oracle audit uses the three registered training views. Extra observed cameras are reserved for U5.",
        },
        cases=p.cases, arms=p.arms, amendments=amendments,
    )


def fixed_work_timing(plan, evidence):
    p = Matrix(evidence)
    for name in (POINT[0], POINT[2], *VIEWS):
        p.case(name, **plan["cases"][name])
        for repeat in range(1, 4):
            for gpu in (False, True):
                p.arm("G1-fixed-work", name, f"{'GPU' if gpu else 'CPU'}-{repeat}", budget=0, cap=4725,
                      policy="e30-plane-audit", gpu=gpu, e30StableNumeric=True, e31Warm=True)
    return dict(cases=p.cases, arms=p.arms,
                reason="Recovery paths sometimes use different native image counts. Measure matched prewarmed fixed-state native FD, full Gram and physical replay costs separately from end-to-end recovery.")


def snapshot_audits(plan, evidence):
    p = Matrix(evidence)
    for name in ("historical-plane", "historical-sphere"):
        p.case(name, **plan["cases"][name])
        for distance in DISTANCES:
            for method in ("H1", "C3"):
                p.arm("A-fixed-snapshots", name, f"{method}-L{distance:g}", distance=distance, method=method,
                      budget=0, cap=4725, policy="e30-plane-audit", e29State=name)
    return dict(cases=p.cases, arms=p.arms,
                reason="Audit the two exact A2 historical snapshots with both actual FD methods and all five charts. These archived physical poses differ from the E30 A-fixed states and the new S-long final states.")


def view_snapshot_audits(plan, evidence):
    p = Matrix(evidence)
    for case in VIEWS:
        name = f"view-snapshot-{case}"
        p.case(name, **plan["cases"][name])
        for method in ("H1", "C3"):
            p.arm("U5-branch-audit", name, method, method=method, budget=0, cap=4725,
                  policy="e30-view-audit", e29State="three_view_final")
    return dict(cases=p.cases, arms=p.arms,
                reason="Measure per-view spectra, response and native weak probes at the exact U5 branch starts. The E30 fixed-view audits used different physical states.")


def equal_cost_view_restarts(plan, evidence):
    p = Matrix(evidence)
    for case in VIEWS:
        name = f"view-snapshot-{case}"
        p.case(name, **plan["cases"][name])
        for models in (3, 8):
            for family, masks in (("single", (1, 2, 4)), ("pair", (3, 5, 6))):
                matches = [ident("U5-branches", name, f"mask{mask}-n{models}") for mask in masks]
                p.arm("U5-cost-restart", name, f"{family}-{models}", budget=0, cap=14175, e30FitViews=3,
                      e31MatchImageCosts=matches)
    return dict(cases=p.cases, arms=p.arms,
                reason="Charge each full three-view restart the actual total native images consumed by its frozen single- or paired-view branch family, including full-F scores. Keep early natural completion and actual costs.")
