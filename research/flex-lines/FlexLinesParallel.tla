------------------------------ MODULE FlexLinesParallel ------------------------------
(* Across-container and GPU serial-per-container refinement: independent
   containers share only read-only inputs, so there is no shared mutable state
   or synchronization barrier. Each lane computes one container's partition. *)
EXTENDS FlexLines
CONSTANTS K
ASSUME K = 2
Containers == 1..K
VARIABLES in, pc, outputs
vars == <<in, pc, outputs>>

Init ==
  /\ in \in [Containers -> Inputs]
  /\ pc = [c \in Containers |-> 0]
  /\ outputs = [c \in Containers |-> EmptyOutput]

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
