------------------------------ MODULE FlexCross ------------------------------
(* CSS Flexbox 1 §9.4 cross size determination:
   - determine_hypothetical_cross_size (no aspect-ratio/transferred clamps in
     this finite domain),
   - calculate_children_base_lines (row baseline reduction),
   - calculate_cross_size (line max and single-line cross clamp).
   Exact integers. Output is the per-item hypothetical cross/baseline arrays and
   the line cross size. *)
EXTENDS Integers, FiniteSets
CONSTANTS N, Sizes, Measureds, Pbs, Margins, BaselineMeasures, MarginTops, Bools,
           NodeCrosses, MinCrosses, MaxCrosses, Paddings, Rows, Wraps
Items == 1..N
NoneVal == -99

ItemType ==
  {[sizeCross |-> sc, measured |-> m, pbs |-> p, marginCross |-> mc,
    baselineMeasure |-> bm, marginTop |-> mt, participates |-> part, skip |-> sk] :
    sc \in Sizes, m \in Measureds, p \in Pbs, mc \in Margins,
    bm \in BaselineMeasures, mt \in MarginTops, part \in Bools, sk \in Bools}

RawInputs ==
  {[items |-> items, isRow |-> row, isWrap |-> wrap, nodeCross |-> node,
    minCross |-> mn, maxCross |-> mx, paddingBorder |-> pb] :
    items \in [Items -> ItemType], row \in Rows, wrap \in Wraps,
    node \in NodeCrosses, mn \in MinCrosses, mx \in MaxCrosses, pb \in Paddings}

Inputs ==
  {in \in RawInputs :
    \A i \in Items :
      (in.items[i].skip = FALSE \/ (~in.items[i].participates /\ ~in.isWrap /\ in.nodeCross # NoneVal))}

Max(a, b) == IF a > b THEN a ELSE b
Min(a, b) == IF a < b THEN a ELSE b

ClampOpt(value, lo, hi) ==
  LET bounded == IF hi # NoneVal THEN Min(value, hi) ELSE value IN
  IF lo # NoneVal THEN Max(bounded, lo) ELSE bounded

SubOpt(value, amount) == IF value = NoneVal THEN NoneVal ELSE value - amount

HypoInner(item) ==
  IF item.skip
  THEN 0
  ELSE Max(IF item.sizeCross # NoneVal THEN item.sizeCross ELSE item.measured, item.pbs)

HypoOuter(item) == IF item.skip THEN 0 ELSE HypoInner(item) + item.marginCross

ParticipantCount(in) == Cardinality({i \in Items : in.items[i].participates})
BaselinesActive(in) == in.isRow /\ ParticipantCount(in) > 1

Baseline(in, i) ==
  IF BaselinesActive(in) /\ in.items[i].participates
  THEN in.items[i].baselineMeasure + in.items[i].marginTop
  ELSE 0

RECURSIVE MaxBaselineRec(_, _, _)
MaxBaselineRec(in, i, acc) ==
  IF i > N THEN acc ELSE MaxBaselineRec(in, i + 1, Max(acc, Baseline(in, i)))

RECURSIVE MaxContribRec(_, _, _, _)
MaxContribRec(in, i, maxBaseline, acc) ==
  IF i > N
  THEN acc
  ELSE LET contribution ==
         IF in.items[i].participates
         THEN maxBaseline - Baseline(in, i) + HypoOuter(in.items[i])
         ELSE HypoOuter(in.items[i])
       IN MaxContribRec(in, i + 1, maxBaseline, Max(acc, contribution))

GeneralCross(in) ==
  MaxContribRec(in, 1, MaxBaselineRec(in, 1, 0), 0)

LineCross(in) ==
  IF ~in.isWrap /\ in.nodeCross # NoneVal
  THEN Max(ClampOpt(in.nodeCross, in.minCross, in.maxCross) - in.paddingBorder, 0)
  ELSE LET cross == GeneralCross(in) IN
       IF ~in.isWrap
       THEN ClampOpt(cross, SubOpt(in.minCross, in.paddingBorder), SubOpt(in.maxCross, in.paddingBorder))
       ELSE cross

Reference(in) ==
  [lineCross |-> LineCross(in),
   inner |-> [i \in Items |-> HypoInner(in.items[i])],
   outer |-> [i \in Items |-> HypoOuter(in.items[i])],
   baseline |-> [i \in Items |-> Baseline(in, i)]]
=============================================================================
