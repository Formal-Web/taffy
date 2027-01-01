------------------------------ MODULE FlexCrossParallel ------------------------------
(* Independent-container and independent-line refinement used by CPU
   across-container/line parallelism and GPU serial-per-line dispatch. Lines
   share only read-only prepared inputs, so no synchronization is required. *)
EXTENDS FlexCross
CONSTANTS K
ASSUME K = 2
Containers == 1..K
VARIABLES in, pc, outputs
vars == <<in, pc, outputs>>

Init ==
  /\ in \in [Containers -> Inputs]
  /\ pc = [c \in Containers |-> 0]
  /\ outputs = [c \in Containers |->
       [lineCross |-> 0,
        inner |-> [i \in Items |-> 0],
        outer |-> [i \in Items |-> 0],
        baseline |-> [i \in Items |-> 0]]]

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
