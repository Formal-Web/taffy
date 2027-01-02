------------------------------ MODULE FlexAlignParallel ------------------------------
(* Independent-container refinement used by CPU across-container parallelism
   and GPU per-line dispatch: containers share only read-only prepared inputs,
   so no synchronization is required. *)
EXTENDS FlexAlign
CONSTANTS K
ASSUME K = 2
Containers == 1..K
VARIABLES in, pc, outputs
vars == <<in, pc, outputs>>

Init ==
  /\ in \in [Containers -> Inputs]
  /\ pc = [c \in Containers |-> 0]
  /\ outputs = [c \in Containers |-> [lines |-> [l \in Lines |->
       [items |-> [i \in Items |->
          [margin |-> ZeroRect, offsetMain |-> 0, offsetCross |-> 0]],
        offsetCross |-> 0]]]]

Solve(c) ==
  /\ pc[c] = 0
  /\ outputs' = [outputs EXCEPT ![c] = Reference(in[c])]
  /\ pc' = [pc EXCEPT ![c] = 1]
  /\ UNCHANGED in

AllDone == \A c \in Containers : pc[c] = 1
SameAsReference == AllDone => outputs = [c \in Containers |-> Reference(in[c])]

Next ==
  \/ \E c \in Containers : Solve(c)
  \/ (AllDone /\ UNCHANGED vars)

Spec == Init /\ [][Next]_vars
=============================================================================
