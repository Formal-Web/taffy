------------------------------ MODULE GridFr ------------------------------
(* CSS Grid 1 §11.7 Expand Flexible Tracks (https://www.w3.org/TR/css-grid-1/#algo-flex-tracks)
   for a definite available space, including §11.7.1 Find the Size of an fr
   (https://www.w3.org/TR/css-grid-1/#algo-find-fr-size). One axis track list, flexible and
   fixed tracks, lengths scaled by 2520 so every division is exact. Mirrors
   expand_flexible_tracks/find_size_of_fr in src/compute/grid/track_sizing.rs *)
EXTENDS Integers, FiniteSets
CONSTANTS N, Bases, Factors, Widths
Items == 1..N

\* Flexible factors are >= 1 and lengths are multiples of 2520, so division by
\* any active flex-factor sum (1..9) is exact.
U == 2520
TrackType ==
  {[flex |-> FALSE, b |-> b * U, f |-> 0] : b \in Bases} \cup
  {[flex |-> TRUE,  b |-> b * U, f |-> f] : b \in Bases, f \in Factors}
Inputs == {in \in [tracks : [Items -> TrackType], w : {w * U : w \in Widths}] : TRUE}

Max(a, b) == IF a > b THEN a ELSE b

RECURSIVE Sum(_, _)
Sum(F, S) == IF S = {} THEN 0
             ELSE LET i == CHOOSE i \in S : TRUE IN F[i] + Sum(F, S \ {i})

\* A huge finite stand-in for the implementation's initial INFINITY.
INF == 1000000

Active(track, prev) == track.flex /\ track.f * prev >= track.b

Used(tracks, prev) ==
  Sum([i \in Items |-> IF Active(tracks[i], prev) THEN 0 ELSE tracks[i].b], Items)

FlexSum(tracks, prev) ==
  Sum([i \in Items |-> IF Active(tracks[i], prev) THEN tracks[i].f ELSE 0], Items)

NextHyp(tracks, w, prev) ==
  (w - Used(tracks, prev)) \div Max(FlexSum(tracks, prev), 1)

Valid(tracks, prev, next) ==
  \A i \in Items :
    ~tracks[i].flex
    \/ tracks[i].f * next >= tracks[i].b
    \/ tracks[i].f * prev < tracks[i].b

RECURSIVE FindFr(_, _, _, _)
FindFr(tracks, w, prev, steps) ==
  LET next == NextHyp(tracks, w, prev)
  IN IF steps = 0 THEN next
     ELSE IF Valid(tracks, prev, next) THEN next
     ELSE FindFr(tracks, w, next, steps - 1)

FindFrN(tracks, w) == FindFr(tracks, w, INF, N)

Expand(in) ==
  LET usedAll == Sum([i \in Items |-> in.tracks[i].b], Items)
      fr == IF in.w - usedAll <= 0 THEN 0 ELSE FindFrN(in.tracks, in.w)
  IN [i \in Items |->
        IF in.tracks[i].flex THEN Max(in.tracks[i].b, in.tracks[i].f * fr)
        ELSE in.tracks[i].b]
=============================================================================
