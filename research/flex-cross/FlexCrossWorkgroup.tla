------------------------------ MODULE FlexCrossWorkgroup ------------------------------
(* GPU workgroup-per-line refinement: lanes compute item hypothetical cross
   sizes and baselines in parallel, reduce max baseline, compute contributions
   and reduce max line cross, then publish line and item outputs. Switches
   model the item, baseline-reduce, cross-reduce and publish barriers. *)
EXTENDS FlexCross
CONSTANTS WaitForItems, WaitForBaselineReduce, WaitForCrossReduce, WaitForPublish
ASSUME N = 2

Lanes == 0..(N - 1)
RECURSIVE MaxSharedBaseline(_, _)
MaxSharedBaseline(shared, i) ==
  IF i >= N THEN shared[i]
  ELSE Max(shared[i], MaxSharedBaseline(shared, i + 1))
AllLanesAtStage(pc, stage) == \A l \in Lanes : pc[l] >= stage

VARIABLES in, pc, shared_inner, shared_outer, shared_baseline,
          shared_max_baseline, shared_contrib, shared_cross, outputs
vars == <<in, pc, shared_inner, shared_outer, shared_baseline,
         shared_max_baseline, shared_contrib, shared_cross, outputs>>

ItemStep(l) ==
  /\ pc[l] = 0
  /\ shared_inner' = [shared_inner EXCEPT ![l + 1] = HypoInner(in.items[l + 1])]
  /\ shared_outer' = [shared_outer EXCEPT ![l + 1] = HypoOuter(in.items[l + 1])]
  /\ shared_baseline' = [shared_baseline EXCEPT ![l + 1] = Baseline(in, l + 1)]
  /\ pc' = [pc EXCEPT ![l] = 1]
  /\ UNCHANGED <<in, shared_max_baseline, shared_contrib, shared_cross, outputs>>

ReduceBaselineStep ==
  /\ pc[0] = 1
  /\ WaitForItems => AllLanesAtStage(pc, 1)
  /\ shared_max_baseline' = MaxSharedBaseline(shared_baseline, 1)
  /\ pc' = [pc EXCEPT ![0] = 2]
  /\ UNCHANGED <<in, shared_inner, shared_outer, shared_baseline,
                shared_contrib, shared_cross, outputs>>

ContribStep(l) ==
  /\ pc[l] = (IF l = 0 THEN 2 ELSE 1)
  /\ WaitForBaselineReduce => pc[0] >= 2
  /\ shared_contrib' = [shared_contrib EXCEPT ![l + 1] =
       IF in.items[l + 1].participates
       THEN shared_max_baseline - shared_baseline[l + 1] + shared_outer[l + 1]
       ELSE shared_outer[l + 1]]
  /\ pc' = [pc EXCEPT ![l] = 3]
  /\ UNCHANGED <<in, shared_inner, shared_outer, shared_baseline,
                shared_max_baseline, shared_cross, outputs>>

ReduceCrossStep ==
  /\ pc[0] = 3
  /\ WaitForCrossReduce => AllLanesAtStage(pc, 3)
  /\ LET max_contrib ==
       IF N = 1 THEN shared_contrib[1]
       ELSE Max(shared_contrib[1], shared_contrib[2])
     IN LET cross ==
       IF ~in.isWrap /\ in.nodeCross # NoneVal
       THEN Max(ClampOpt(in.nodeCross, in.minCross, in.maxCross) - in.paddingBorder, 0)
       ELSE IF ~in.isWrap
            THEN ClampOpt(max_contrib, SubOpt(in.minCross, in.paddingBorder),
                          SubOpt(in.maxCross, in.paddingBorder))
            ELSE max_contrib
     IN /\ shared_cross' = cross
        /\ pc' = [pc EXCEPT ![0] = 4]
        /\ UNCHANGED <<in, shared_inner, shared_outer, shared_baseline,
                      shared_max_baseline, shared_contrib, outputs>>

PublishStep(l) ==
  /\ pc[l] = (IF l = 0 THEN 4 ELSE 3)
  /\ WaitForPublish => pc[0] >= 4
  /\ outputs' = [outputs EXCEPT
       !.lineCross = IF l = N - 1 THEN shared_cross ELSE outputs.lineCross,
       !.inner = [outputs.inner EXCEPT ![l + 1] = shared_inner[l + 1]],
       !.outer = [outputs.outer EXCEPT ![l + 1] = shared_outer[l + 1]],
       !.baseline = [outputs.baseline EXCEPT ![l + 1] = shared_baseline[l + 1]]]
  /\ pc' = [pc EXCEPT ![l] = 5]
  /\ UNCHANGED <<in, shared_inner, shared_outer, shared_baseline,
                shared_max_baseline, shared_contrib, shared_cross>>

Init ==
  /\ in \in Inputs
  /\ pc = [l \in Lanes |-> 0]
  /\ shared_inner = [i \in Items |-> 0]
  /\ shared_outer = [i \in Items |-> 0]
  /\ shared_baseline = [i \in Items |-> 0]
  /\ shared_max_baseline = 0
  /\ shared_contrib = [i \in Items |-> 0]
  /\ shared_cross = 0
  /\ outputs =
       [lineCross |-> 0,
        inner |-> [i \in Items |-> 0],
        outer |-> [i \in Items |-> 0],
        baseline |-> [i \in Items |-> 0]]

AllDone == \A l \in Lanes : pc[l] = 5
SameAsReference == AllDone => outputs = Reference(in)

Next ==
  \/ \E l \in Lanes : ItemStep(l)
  \/ ReduceBaselineStep
  \/ \E l \in Lanes : ContribStep(l)
  \/ ReduceCrossStep
  \/ \E l \in Lanes : PublishStep(l)
  \/ (AllDone /\ UNCHANGED vars)

Spec == Init /\ [][Next]_vars
=============================================================================
