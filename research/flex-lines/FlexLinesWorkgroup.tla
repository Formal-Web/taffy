------------------------------ MODULE FlexLinesWorkgroup ------------------------------
(* GPU workgroup-per-container refinement: lanes load item sizes into shared
   memory in parallel, lane 0 performs the greedy scan into shared line-end
   markers, then lanes publish the markers to global output. Switches model the
   load barrier and the publish barrier. *)
EXTENDS FlexLines
CONSTANTS WaitForLoad, WaitForPublish
ASSUME N = 3

Lanes == 0..(N - 1)
AllLanesAtStage(pc, stage) == \A l \in Lanes : pc[l] >= stage

VARIABLES in, pc, shared_sizes, shared_ends, outputs
vars == <<in, pc, shared_sizes, shared_ends, outputs>>

LoadStep(l) ==
  /\ pc[l] = 0
  /\ shared_sizes' = [shared_sizes EXCEPT ![l + 1] = in.items[l + 1]]
  /\ pc' = [pc EXCEPT ![l] = 1]
  /\ UNCHANGED <<in, shared_ends, outputs>>

ScanStep ==
  /\ pc[0] = 1
  /\ WaitForLoad => AllLanesAtStage(pc, 1)
  /\ shared_ends' = ReferenceWithItems(in, shared_sizes)
  /\ pc' = [pc EXCEPT ![0] = 2]
  /\ UNCHANGED <<in, shared_sizes, outputs>>

OutputStep(l) ==
  /\ pc[l] = (IF l = 0 THEN 2 ELSE 1)
  /\ WaitForPublish => pc[0] >= 2
  /\ outputs' = [outputs EXCEPT ![l + 1] = shared_ends[l + 1]]
  /\ pc' = [pc EXCEPT ![l] = 3]
  /\ UNCHANGED <<in, shared_sizes, shared_ends>>

Init ==
  /\ in \in Inputs
  /\ pc = [l \in Lanes |-> 0]
  /\ shared_sizes = [i \in Items |-> -1]
  /\ shared_ends = [i \in Items |-> -1]
  /\ outputs = [i \in Items |-> -1]

AllDone == \A l \in Lanes : pc[l] = 3
SameAsReference == AllDone => outputs = Reference(in)

Next ==
  \/ \E l \in Lanes : LoadStep(l)
  \/ ScanStep
  \/ \E l \in Lanes : OutputStep(l)
  \/ (AllDone /\ UNCHANGED vars)

Spec == Init /\ [][Next]_vars
=============================================================================
