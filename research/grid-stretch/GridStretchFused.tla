------------------------------ MODULE GridStretchFused ------------------------------
(* Sequential refinement used by the CPU solvers: collect auto count and base
   sum in one traversal, then apply the shared extra space to auto tracks. *)
EXTENDS GridStretch
VARIABLE in

RECURSIVE Accumulate(_, _)
Accumulate(tracks, S) ==
  IF S = {} THEN <<0, 0>>
  ELSE LET i == CHOOSE i \in S : TRUE
           rest == Accumulate(tracks, S \ {i})
           count == rest[1] + IF tracks[i].auto THEN 1 ELSE 0
       IN <<count, rest[2] + tracks[i].b>>

FusedFree(x, used) ==
  IF x.definite THEN x.space - used
  ELSE IF x.min_size >= 0 THEN x.min_size - used
  ELSE 0

Fused(x) ==
  LET totals == Accumulate(x.tracks, Items)
      count == totals[1]
      used == totals[2]
      free == FusedFree(x, used)
      extra == IF count > 0 /\ free > 0 THEN free \div count ELSE 0
  IN [i \in Items |->
        x.tracks[i].b + IF x.tracks[i].auto THEN extra ELSE 0]

Init == in \in Inputs
Next == UNCHANGED in
Equivalent == Fused(in) = Stretch(in)
=============================================================================
