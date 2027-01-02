------------------------------ MODULE FlexCrossSequential ------------------------------
(* Sequential CPU and GPU serial-per-line refinement: per-item hypothetical
   cross sizes, baselines, then the line max reduction and single-line clamp. *)
EXTENDS FlexCross
VARIABLES in, phase, index, maxBaseline, maxContrib, outputs
vars == <<in, phase, index, maxBaseline, maxContrib, outputs>>

Init ==
  /\ in \in Inputs
  /\ phase = 0
  /\ index = 1
  /\ maxBaseline = 0
  /\ maxContrib = 0
  /\ outputs =
       [lineCross |-> 0,
        inner |-> [i \in Items |-> 0],
        outer |-> [i \in Items |-> 0],
        baseline |-> [i \in Items |-> 0]]

Step ==
  \* Phase 0: item hypothetical cross sizes and baselines.
  \/ /\ phase = 0 /\ index <= N
     /\ LET item == in.items[index] IN
        /\ outputs' = [outputs EXCEPT
             !.inner = [outputs.inner EXCEPT ![index] = HypoInner(item)],
             !.outer = [outputs.outer EXCEPT ![index] = HypoOuter(item)],
             !.baseline = [outputs.baseline EXCEPT ![index] = Baseline(in, index)]]
        /\ phase' = 0
        /\ index' = index + 1
        /\ maxBaseline' = maxBaseline
        /\ maxContrib' = maxContrib
        /\ UNCHANGED in
  \/ /\ phase = 0 /\ index > N
     /\ phase' = 1 /\ index' = 1
     /\ maxBaseline' = 0 /\ maxContrib' = 0
     /\ UNCHANGED <<in, outputs>>
  \* Phase 1: reduce max baseline over all items.
  \/ /\ phase = 1 /\ index <= N
     /\ maxBaseline' = Max(maxBaseline, Baseline(in, index))
     /\ index' = index + 1
     /\ phase' = 1
     /\ maxContrib' = maxContrib
     /\ UNCHANGED <<in, outputs>>
  \/ /\ phase = 1 /\ index > N
     /\ phase' = 2 /\ index' = 1
     /\ UNCHANGED <<in, maxBaseline, maxContrib, outputs>>
  \* Phase 2: reduce max contribution using the final max baseline.
  \/ /\ phase = 2 /\ index <= N
     /\ LET contribution ==
          IF in.items[index].participates
          THEN maxBaseline - Baseline(in, index) + HypoOuter(in.items[index])
          ELSE HypoOuter(in.items[index])
        IN /\ maxContrib' = Max(maxContrib, contribution)
           /\ index' = index + 1
           /\ phase' = 2
           /\ UNCHANGED <<in, maxBaseline, outputs>>
  \/ /\ phase = 2 /\ index > N
     /\ LET cross ==
          IF ~in.isWrap /\ in.nodeCross # NoneVal
          THEN Max(ClampOpt(in.nodeCross, in.minCross, in.maxCross) - in.paddingBorder, 0)
          ELSE IF ~in.isWrap
               THEN ClampOpt(maxContrib, SubOpt(in.minCross, in.paddingBorder),
                             SubOpt(in.maxCross, in.paddingBorder))
               ELSE maxContrib
        IN /\ outputs' = [outputs EXCEPT !.lineCross = cross]
           /\ phase' = 3
           /\ index' = index
           /\ UNCHANGED <<in, maxBaseline, maxContrib>>

AllDone == phase = 3
SameAsReference == AllDone => outputs = Reference(in)

Next ==
  \/ Step
  \/ (AllDone /\ UNCHANGED vars)

Spec == Init /\ [][Next]_vars
=============================================================================
