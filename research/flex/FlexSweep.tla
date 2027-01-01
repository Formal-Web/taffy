------------------------------- MODULE FlexSweep -------------------------------
(* Sequential event-sweep refinement of FlexOnePass. The implementation sorts
   slope-change breakpoint events and sweeps total size/slope instead of
   rescanning the whole line at every breakpoint. Exact scaled integer domain. *)
EXTENDS Flex, Sequences
VARIABLE in

ItemsOf == Items

LowerEvents(x) ==
  { [id |-> 2 * i - 1,
     pos |-> (x.item[i].lo - x.item[i].b) \div x.item[i].f,
     delta |-> x.item[i].f] :
    i \in { j \in Items : x.item[j].b < x.item[j].lo } }

UpperEvents(x) ==
  { [id |-> 2 * i,
     pos |-> (x.item[i].hi - x.item[i].b) \div x.item[i].f,
     delta |-> -x.item[i].f] :
    i \in { j \in Items : x.item[j].b < x.item[j].hi } }

EventSet(x) == LowerEvents(x) \cup UpperEvents(x)

RECURSIVE InsertEvent(_, _)
InsertEvent(e, s) ==
  IF Len(s) = 0 THEN <<e>>
  ELSE IF e.pos < Head(s).pos \/ (e.pos = Head(s).pos /\ e.id < Head(s).id)
       THEN <<e>> \o s
       ELSE <<Head(s)>> \o InsertEvent(e, Tail(s))

RECURSIVE ToSortedSeq(_)
ToSortedSeq(S) ==
  IF S = {} THEN <<>>
  ELSE LET e == CHOOSE e \in S : TRUE
       IN InsertEvent(e, ToSortedSeq(S \ {e}))

RECURSIVE GroupDelta(_, _)
GroupDelta(s, p) ==
  IF Len(s) = 0 \/ Head(s).pos # p THEN 0
  ELSE Head(s).delta + GroupDelta(Tail(s), p)

RECURSIVE DropGroup(_, _)
DropGroup(s, p) ==
  IF Len(s) = 0 \/ Head(s).pos # p THEN s
  ELSE DropGroup(Tail(s), p)

RECURSIVE Groups(_)
Groups(s) ==
  IF Len(s) = 0 THEN <<>>
  ELSE LET p == Head(s).pos
       IN <<[pos |-> p, delta |-> GroupDelta(s, p)]>> \o Groups(DropGroup(s, p))

InitialTotal(x) == Sum([i \in Items |-> Clamp(x.item[i].b, x.item[i])], Items)
InitialSlope(x) ==
  Sum([i \in Items |->
        IF x.item[i].b >= x.item[i].lo /\ x.item[i].b < x.item[i].hi
        THEN x.item[i].f ELSE 0], Items)

RECURSIVE SweepLoop(_, _, _, _, _, _, _, _)
SweepLoop(x, gs, previous, total, slope, selected, selectedTotal, selectedSlope) ==
  IF Len(gs) = 0
  THEN IF selectedSlope = 0 THEN selected
       ELSE selected + (x.w - selectedTotal) \div selectedSlope
  ELSE LET g == Head(gs)
           totalAt == total + slope * (g.pos - previous)
           slopeAfter == slope + g.delta
       IN IF totalAt <= x.w
          THEN SweepLoop(x, Tail(gs), g.pos, totalAt, slopeAfter,
                         g.pos, totalAt, slopeAfter)
          ELSE IF slope > 0 THEN previous + (x.w - total) \div slope
               ELSE previous

SweepLambda(x) ==
  LET groups == Groups(ToSortedSeq(EventSet(x)))
  IN SweepLoop(x, groups, 0, InitialTotal(x), InitialSlope(x), 0, InitialTotal(x), InitialSlope(x))

Size(x, i, lambda) == Clamp(x.item[i].b + lambda * x.item[i].f, x.item[i])

Sweep(x) == [i \in Items |-> Size(x, i, SweepLambda(x))]

Init == in \in Inputs
Next == UNCHANGED in
Equivalent == Sweep(in) = Reference(in)
===============================================================================
