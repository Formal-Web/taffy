------------------------------ MODULE FlexBaseParallel ------------------------------
(* Independent per-item execution refinement used by CPU item parallelism and
   the GPU per-item/container kernels. Items share only read-only container
   inputs, so there are no barriers or shared mutable state. *)
EXTENDS FlexBase
CONSTANTS N
ASSUME N = 2

Lanes == 0..(N - 1)
VARIABLES in, pc, outputs
vars == <<in, pc, outputs>>

Init ==
  /\ in \in Inputs
  /\ pc = [l \in Lanes |-> 0]
  /\ outputs = [i \in Items |->
       [flex_basis |-> -1, inner_flex_basis |-> -1,
        resolved_minimum_main_size |-> -1,
        hypothetical_inner_main |-> -1, hypothetical_outer_main |-> -1]]

SolveItem(l) ==
  /\ pc[l] = 0
  /\ outputs' = [outputs EXCEPT ![l + 1] = ItemOutput(in.items[l + 1])]
  /\ pc' = [pc EXCEPT ![l] = 1]
  /\ UNCHANGED in

AllDone == \A l \in Lanes : pc[l] = 1
SameAsReference == AllDone => outputs = Reference(in)

Next ==
  \/ \E l \in Lanes : SolveItem(l)
  \/ (AllDone /\ UNCHANGED vars)

Spec == Init /\ [][Next]_vars
=============================================================================
