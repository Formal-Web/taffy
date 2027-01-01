------------------------------ MODULE FlexLines ------------------------------
(* CSS Flexbox 1 §9.3 collect flex items into flex lines
   (https://www.w3.org/TR/css-flexbox-1/#algo-line-break), including the
   effective line-break constraint resolution from collect_flex_lines in
   src/compute/flexbox.rs. Exact integers; no division. Output is the per-item
   line-end marker array (1 marks the last item of a line). *)
EXTENDS Integers, FiniteSets
CONSTANTS N, Sizes, Gaps, Spaces, MaxSizes, MinSizes, Dirs, Wraps, Knowns, HasDefinites
Items == 1..N
NoMax == -1
NoMin == -1

Inputs ==
  {[items |-> items, gap |-> gap, available |-> space,
    maxSize |-> mx, minSize |-> mn, dirIsRow |-> row,
    isWrap |-> wrap, knownDefinite |-> known, hasDefinite |-> hasDef] :
    items \in [Items -> Sizes], gap \in Gaps, space \in Spaces,
    mx \in MaxSizes, mn \in MinSizes, row \in Dirs,
    wrap \in Wraps, known \in Knowns, hasDef \in HasDefinites}

Max(a, b) == IF a > b THEN a ELSE b
Min(a, b) == IF a < b THEN a ELSE b
IsDefinite(space) == space.kind = "Definite"

\* Effective mode: "Single", "Each", or "Definite" with a limit.
EffectiveMode(in) ==
  IF ~in.isWrap \/ ~in.knownDefinite
  THEN [kind |-> "Single", limit |-> 0]
  ELSE IF in.maxSize # NoMax
  THEN LET available0 == IF IsDefinite(in.available) THEN in.available.val ELSE in.maxSize
           available1 == IF in.hasDefinite THEN available0 ELSE Min(available0, in.maxSize)
           clamped == IF in.minSize # NoMin THEN Max(available1, in.minSize) ELSE available1
       IN [kind |-> "Definite", limit |-> clamped]
  ELSE IF ~in.dirIsRow /\ ~in.hasDefinite /\ IsDefinite(in.available)
  THEN [kind |-> "Single", limit |-> 0]
  ELSE IF in.available.kind = "MaxContent"
  THEN [kind |-> "Single", limit |-> 0]
  ELSE IF in.available.kind = "MinContent"
  THEN [kind |-> "Each", limit |-> 0]
  ELSE [kind |-> "Definite", limit |-> in.available.val]

EmptyOutput == [i \in Items |-> 0]
SingleLineOutput == [i \in Items |-> IF i = N THEN 1 ELSE 0]
EachItemOutput == [i \in Items |-> 1]

RECURSIVE Walk(_, _, _, _, _, _)
Walk(in, sizes, i, lineStart, lineLength, out) ==
  IF i > N
  THEN out
  ELSE LET mode == EffectiveMode(in)
           gapContribution == IF i = lineStart THEN 0 ELSE in.gap
           nextLength == lineLength + sizes[i] + gapContribution
       IN IF mode.kind = "Definite" /\ nextLength > mode.limit /\ i # lineStart
          THEN Walk(in, sizes, i, i, 0, [out EXCEPT ![i - 1] = 1])
          ELSE IF i = N
          THEN [out EXCEPT ![i] = 1]
          ELSE Walk(in, sizes, i + 1, lineStart, nextLength, out)

ReferenceWithItems(in, sizes) ==
  CASE EffectiveMode(in).kind = "Single" -> SingleLineOutput
    [] EffectiveMode(in).kind = "Each" -> EachItemOutput
    [] OTHER -> Walk(in, sizes, 1, 1, 0, EmptyOutput)

Reference(in) == ReferenceWithItems(in, in.items)
=============================================================================
