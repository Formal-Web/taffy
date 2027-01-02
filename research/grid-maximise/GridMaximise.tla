------------------------------ MODULE GridMaximise ------------------------------
(* CSS Grid 1 §11.6 Maximize Tracks
   (https://www.w3.org/TR/css-grid-1/#algo-maximize-tracks) for a definite
   available grid space with finite growth limits. One axis track list with
   base sizes and growth limits, lengths scaled by 2520 so every equal division
   is exact. Mirrors maximise_tracks and distribute_space_up_to_limits in
   src/compute/grid/track_sizing.rs *)
EXTENDS Integers, FiniteSets
CONSTANTS N, Bases, Limits, Widths
Items == 1..N

\* Lengths are multiples of 2520, so dividing by any active track count
\* (1..N) is exact.
U == 2520
Pairs == {<<b, l>> \in Bases \X Limits : b <= l}
TrackType == {[b |-> p[1] * U, l |-> p[2] * U] : p \in Pairs}
Inputs == [tracks : [Items -> TrackType], w : {w * U : w \in Widths}]

Min(a, b) == IF a < b THEN a ELSE b
Max(a, b) == IF a > b THEN a ELSE b

RECURSIVE Sum(_, _)
Sum(F, S) == IF S = {} THEN 0
             ELSE LET i == CHOOSE i \in S : TRUE IN F[i] + Sum(F, S \ {i})

RECURSIVE MinVal(_, _)
MinVal(F, S) ==
  IF S = {} THEN 1000000000
  ELSE LET i == CHOOSE i \in S : TRUE
           rest == MinVal(F, S \ {i})
       IN IF F[i] < rest THEN F[i] ELSE rest

Used(in) == Sum([i \in Items |-> in.tracks[i].b], Items)

Active(curr, in) == {i \in Items : curr[i] < in.tracks[i].l}

Slack(curr, in, i) == in.tracks[i].l - curr[i]

\* Spec §11.6: while free space is positive, distribute it equally to the base
\* sizes of all tracks, freezing tracks as they reach their growth limits.
RECURSIVE Distribute(_, _, _, _)
Distribute(curr, in, space, steps) ==
  IF space <= 0 \/ steps = 0 THEN curr
  ELSE LET active == Active(curr, in)
       IN IF active = {} THEN curr
          ELSE LET count == Cardinality(active)
                   slack == MinVal(
                       [i \in Items |-> IF i \in active THEN Slack(curr, in, i) ELSE 1000000000],
                       Items)
                   share == space \div count
                   increment == IF slack < share THEN slack ELSE share
               IN Distribute(
                   [i \in Items |-> IF i \in active THEN curr[i] + increment ELSE curr[i]],
                   in,
                   space - increment * count,
                   steps - 1)

Maximise(in) ==
  LET free == in.w - Used(in)
      initial == [i \in Items |-> in.tracks[i].b]
  IN IF free <= 0 THEN initial
     ELSE Distribute(initial, in, free, N + 1)
=============================================================================
