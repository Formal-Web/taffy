------------------------------ MODULE GridFrSweep ------------------------------
(* Sequential threshold-sweep refinement of GridFr: sort flexible tracks by
   b/f descending and freeze every track whose threshold exceeds the current
   fr until all remaining tracks fit. Exact scaled integer domain. *)
EXTENDS GridFr, Sequences
VARIABLE in

IsPositiveFlex(track) == track.flex /\ track.f > 0

Events(x) ==
  {[id |-> i, t |-> x.tracks[i].b \div x.tracks[i].f,
    b |-> x.tracks[i].b, f |-> x.tracks[i].f] :
    i \in {j \in Items : IsPositiveFlex(x.tracks[j])}}

RECURSIVE InsertEvent(_, _)
InsertEvent(e, s) ==
  IF Len(s) = 0 THEN <<e>>
  ELSE IF e.t > Head(s).t \/ (e.t = Head(s).t /\ e.id < Head(s).id)
       THEN <<e>> \o s
       ELSE <<Head(s)>> \o InsertEvent(e, Tail(s))

RECURSIVE ToSortedSeq(_)
ToSortedSeq(S) ==
  IF S = {} THEN <<>>
  ELSE LET e == CHOOSE e \in S : TRUE
       IN InsertEvent(e, ToSortedSeq(S \ {e}))

InitialUsed(x) ==
  Sum([i \in Items |->
        IF IsPositiveFlex(x.tracks[i]) THEN 0 ELSE x.tracks[i].b], Items)

InitialFlexSum(x) ==
  Sum([i \in Items |->
        IF IsPositiveFlex(x.tracks[i]) THEN x.tracks[i].f ELSE 0], Items)

RECURSIVE SweepLoop(_, _, _, _, _)
SweepLoop(x, events, used, flexSum, fr) ==
  IF Len(events) = 0 \/ Head(events).t <= fr THEN fr
  ELSE LET e == Head(events)
           used2 == used + e.b
           flexSum2 == flexSum - e.f
           fr2 == (x.w - used2) \div Max(flexSum2, 1)
       IN SweepLoop(x, Tail(events), used2, flexSum2, fr2)

SweepLambda(x) ==
  LET events == ToSortedSeq(Events(x))
      used == InitialUsed(x)
      flexSum == InitialFlexSum(x)
      fr == (x.w - used) \div Max(flexSum, 1)
  IN SweepLoop(x, events, used, flexSum, fr)

Sweep(x) ==
  [i \in Items |->
     IF x.tracks[i].flex THEN Max(x.tracks[i].b, x.tracks[i].f * SweepLambda(x))
     ELSE x.tracks[i].b]

Init == in \in Inputs
Next == UNCHANGED in
Equivalent == Sweep(in) = Expand(in)
===============================================================================
