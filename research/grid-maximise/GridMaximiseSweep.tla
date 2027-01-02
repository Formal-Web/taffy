------------------------------ MODULE GridMaximiseSweep ------------------------------
(* Sequential capacity-sweep refinement of GridMaximise: sort growable tracks
   by capacity ascending and raise the shared level group by group until the
   free space is exhausted. Exact scaled integer domain. *)
EXTENDS GridMaximise, Sequences
VARIABLE in

Growable(track) == track.l > track.b

Events(x) ==
  {[id |-> i, c |-> x.tracks[i].l - x.tracks[i].b] :
    i \in {j \in Items : Growable(x.tracks[j])}}

RECURSIVE InsertEvent(_, _)
InsertEvent(e, s) ==
  IF Len(s) = 0 THEN <<e>>
  ELSE IF e.c < Head(s).c \/ (e.c = Head(s).c /\ e.id < Head(s).id)
       THEN <<e>> \o s
       ELSE <<Head(s)>> \o InsertEvent(e, Tail(s))

RECURSIVE ToSortedSeq(_)
ToSortedSeq(S) ==
  IF S = {} THEN <<>>
  ELSE LET e == CHOOSE e \in S : TRUE
       IN InsertEvent(e, ToSortedSeq(S \ {e}))

ActiveCount(x) == Cardinality({i \in Items : Growable(x.tracks[i])})

RECURSIVE SweepLoop(_, _, _, _)
SweepLoop(events, remaining, active, level) ==
  IF Len(events) = 0 \/ remaining <= 0 \/ active = 0 THEN level
  ELSE LET e == Head(events)
           delta == e.c - level
       IN IF delta * active <= remaining
          THEN SweepLoop(Tail(events), remaining - delta * active, active - 1, e.c)
          ELSE level + remaining \div active

SweepLevel(x) ==
  LET free == x.w - Used(x)
      active == ActiveCount(x)
  IN IF free <= 0 \/ active = 0 THEN 0
     ELSE SweepLoop(ToSortedSeq(Events(x)), free, active, 0)

Sweep(x) ==
  LET level == SweepLevel(x)
  IN [i \in Items |->
        LET tr == x.tracks[i]
        IN IF Growable(tr)
           THEN tr.b + Min(tr.l - tr.b, level)
           ELSE tr.b]

Init == in \in Inputs
Next == UNCHANGED in
Equivalent == Sweep(in) = Maximise(in)
=============================================================================
