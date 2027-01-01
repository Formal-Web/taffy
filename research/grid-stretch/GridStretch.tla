------------------------------ MODULE GridStretch ------------------------------
(* CSS Grid 1 §11.8 Stretch auto Tracks
   (https://www.w3.org/TR/css-grid-1/#algo-stretch). One axis track list with
   base sizes and auto max track sizing flags, plus the expansion target from
   a definite available space or a definite min size under an indefinite
   constraint. Lengths are scaled by 2520 so equal division is exact. Mirrors
   stretch_auto_tracks in src/compute/grid/track_sizing.rs *)
EXTENDS Integers, FiniteSets
CONSTANTS N, Bases, Spaces, MinSizes
Items == 1..N

U == 2520
TrackType == {[b |-> b * U, auto |-> a] : b \in Bases, a \in {TRUE, FALSE}}
TrackLists == [Items -> TrackType]
DefiniteInputs ==
  {[tracks |-> t, definite |-> TRUE, space |-> w * U, min_size |-> -1] :
    t \in TrackLists, w \in Spaces}
IndefiniteInputs ==
  {[tracks |-> t, definite |-> FALSE, space |-> 0,
    min_size |-> IF m < 0 THEN -1 ELSE m * U] :
    t \in TrackLists, m \in MinSizes}
Inputs == DefiniteInputs \cup IndefiniteInputs

RECURSIVE Sum(_, _)
Sum(F, S) == IF S = {} THEN 0
             ELSE LET i == CHOOSE i \in S : TRUE IN F[i] + Sum(F, S \ {i})

Used(in) == Sum([i \in Items |-> in.tracks[i].b], Items)

AutoCount(in) == Cardinality({i \in Items : in.tracks[i].auto})

FreeSpace(in) ==
  IF in.definite THEN in.space - Used(in)
  ELSE IF in.min_size >= 0 THEN in.min_size - Used(in)
  ELSE 0

Extra(in) ==
  IF AutoCount(in) > 0 /\ FreeSpace(in) > 0
  THEN FreeSpace(in) \div AutoCount(in)
  ELSE 0

Stretch(in) ==
  [i \in Items |->
    in.tracks[i].b + IF in.tracks[i].auto THEN Extra(in) ELSE 0]
=============================================================================
