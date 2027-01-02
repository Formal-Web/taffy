------------------------------ MODULE FlexAlign ------------------------------
(* CSS Flexbox 1 §9.5 main-axis free-space distribution and §9.6 cross-axis
   alignment: distribute_remaining_free_space, resolve_cross_axis_auto_margins
   (including align_flex_items_along_cross_axis), and
   align_flex_lines_per_align_content. Exact integers; all lengths are multiples
   of 12 in the model configurations so division by 1..4 is exact.

   Domain restrictions: initial margins and offsets are zero; align-self is a
   resolved non-normal keyword; justify-content/align-content are resolved
   (non-normal) keywords encoded by integer codes. *)
EXTENDS Integers, FiniteSets
CONSTANTS N, M, ItemTypes, Justifies, AlignContents, LineAligns, Rows,
          DirReverses, WrapReverses, IsWraps, Rtls, Gaps,
          InnerMains, InnerCrosses, LineCrosses, TotalCrosses

Items == 1..N
Lines == 1..M

NoneVal == -1
ZeroRect == [left |-> 0, right |-> 0, top |-> 0, bottom |-> 0]

RawLineType ==
  {[crossSize |-> cs, items |-> items] : cs \in LineCrosses, items \in [Items -> ItemTypes]}

RawInputs ==
  {[rawLines |-> rawLines, isRow |-> isRow, dirReverse |-> dirReverse, isWrap |-> isWrap,
    isWrapReverse |-> isWrapReverse, layoutRtl |-> layoutRtl,
    gapMain |-> gapMain, gapCross |-> gapCross,
    innerMain |-> innerMain, innerCross |-> innerCross,
    justify |-> justify, alignContent |-> alignContent, totalCross |-> totalCross] :
    rawLines \in [Lines -> RawLineType], isRow \in Rows, dirReverse \in DirReverses,
    isWrap \in IsWraps, isWrapReverse \in WrapReverses, layoutRtl \in Rtls,
    gapMain \in Gaps, gapCross \in Gaps, innerMain \in InnerMains,
    innerCross \in InnerCrosses, justify \in Justifies,
    alignContent \in AlignContents, totalCross \in TotalCrosses}

InitItem(it) ==
  [outerMain |-> it.outerMain, outerCross |-> it.outerCross,
   baseline |-> it.baseline, autoLeft |-> it.autoLeft, autoRight |-> it.autoRight,
   autoTop |-> it.autoTop, autoBottom |-> it.autoBottom,
   align |-> it.align, safe |-> it.safe,
   margin |-> ZeroRect, offsetMain |-> 0, offsetCross |-> 0]

InitLine(raw) ==
  [crossSize |-> raw.crossSize,
   items |-> [i \in Items |-> InitItem(raw.items[i])]]

Inputs ==
  {[lines |-> [l \in Lines |-> InitLine(raw.rawLines[l])],
    isRow |-> raw.isRow, dirReverse |-> raw.dirReverse, isWrap |-> raw.isWrap,
    isWrapReverse |-> raw.isWrapReverse, layoutRtl |-> raw.layoutRtl,
    gapMain |-> raw.gapMain, gapCross |-> raw.gapCross,
    innerMain |-> raw.innerMain, innerCross |-> raw.innerCross,
    justify |-> raw.justify, alignContent |-> raw.alignContent, totalCross |-> raw.totalCross] :
    raw \in RawInputs}

Max(a, b) == IF a > b THEN a ELSE b
Min(a, b) == IF a < b THEN a ELSE b

SumAxisGaps(gap, n) == IF n <= 1 THEN 0 ELSE gap * (n - 1)

RECURSIVE SumOuter(_, _)
SumOuter(items, i) ==
  IF i > N THEN 0 ELSE items[i].outerMain + SumOuter(items, i + 1)

RECURSIVE CountMainAuto(_, _, _)
CountMainAuto(in, items, i) ==
  IF i > N THEN 0
  ELSE (IF in.isRow
        THEN (IF items[i].autoLeft THEN 1 ELSE 0) + (IF items[i].autoRight THEN 1 ELSE 0)
        ELSE (IF items[i].autoTop THEN 1 ELSE 0) + (IF items[i].autoBottom THEN 1 ELSE 0))
       + CountMainAuto(in, items, i + 1)

RECURSIVE MaxBaseline(_, _)
MaxBaseline(items, i) ==
  IF i > N THEN 0 ELSE Max(items[i].baseline, MaxBaseline(items, i + 1))

Participates(in, it) ==
  it.align = 5 /\ ~it.safe /\ ~(IF in.isRow THEN it.autoTop ELSE it.autoLeft)
             /\ ~(IF in.isRow THEN it.autoBottom ELSE it.autoRight)

RECURSIVE MaxBottom(_, _, _)
MaxBottom(in, items, i) ==
  IF i > N THEN 0
  ELSE Max(IF Participates(in, items[i]) THEN items[i].outerCross - items[i].baseline ELSE 0,
           MaxBottom(in, items, i + 1))

\* Keyword codes for both align-content/justify-content: 0 Start, 1 FlexStart,
\* 2 End, 3 FlexEnd, 4 Center, 5 Stretch, 6 SpaceBetween, 7 SpaceAround,
\* 8 SpaceEvenly.
ApplyFallback(free, n, kw, safe) ==
  LET fallbackCond == n <= 1 \/ free <= 0
      kw1 == IF fallbackCond
             THEN CASE kw = 5 -> 1
                   [] kw = 6 -> 1
                   [] kw = 7 \/ kw = 8 -> 4
                   [] OTHER -> kw
             ELSE kw
      safe1 == IF fallbackCond /\ (kw = 6 \/ kw = 7 \/ kw = 8) THEN TRUE ELSE safe
  IN IF free <= 0 /\ safe1 THEN 0 ELSE kw1

AlignmentOffset(free, n, gap, mode, reversed, isFirst) ==
  IF isFirst
  THEN CASE mode = 0 -> 0
       [] mode = 1 -> IF reversed THEN free ELSE 0
       [] mode = 2 -> free
       [] mode = 3 -> IF reversed THEN 0 ELSE free
       [] mode = 4 -> free \div 2
       [] mode = 7 -> IF free >= 0 THEN (free \div n) \div 2 ELSE free \div 2
       [] mode = 8 -> IF free >= 0 THEN free \div (n + 1) ELSE free \div 2
       [] OTHER -> 0
  ELSE LET positive == Max(free, 0) IN
       gap + CASE mode = 6 -> positive \div (n - 1)
             [] mode = 7 -> positive \div n
             [] mode = 8 -> positive \div (n + 1)
             [] OTHER -> 0

\* Cross-axis alignment for an item without cross auto margins.
AlignCross(in, line, item, free, maxBaseline, maxBottom) ==
  LET crossRev == (~in.isRow) /\ in.layoutRtl
      key == IF item.safe /\ free < 0 THEN 0 ELSE item.align
  IN CASE key = 0 -> IF crossRev THEN free ELSE 0
     [] key = 1 -> IF in.isWrapReverse # crossRev THEN free ELSE 0
     [] key = 2 -> IF crossRev THEN 0 ELSE free
     [] key = 3 -> IF in.isWrapReverse # crossRev THEN 0 ELSE free
     [] key = 4 -> free \div 2
     [] key = 5 ->
          IF in.isRow
          THEN IF in.isWrapReverse
               THEN (free + item.outerCross) - maxBottom - item.baseline
               ELSE maxBaseline - item.baseline
          ELSE LET baselineColRev == crossRev /\ ~in.isWrap IN
               IF in.isWrapReverse # baselineColRev THEN free ELSE 0
     [] key = 6 -> IF in.isWrapReverse # crossRev THEN free ELSE 0
     [] OTHER -> 0

\* Stage 1 for one line: main distribution plus cross auto margins/alignment.
SolveLineMainCross(in, line) ==
  LET items0 == line.items
      used == SumAxisGaps(in.gapMain, N) + SumOuter(items0, 1)
      free0 == in.innerMain - used
      numAuto == CountMainAuto(in, items0, 1)
      active == free0 > 0 /\ numAuto > 0
      mainMargin == IF active THEN free0 \div numAuto ELSE 0
      free1 == IF active THEN 0 ELSE free0
      justifyMode == ApplyFallback(free1, N, in.justify, FALSE)
      maxBaseline == MaxBaseline(items0, 1)
      maxBottom == MaxBottom(in, items0, 1)
      UpdateItem(i, it) ==
        LET mainStartAuto == IF in.isRow THEN it.autoLeft ELSE it.autoTop
            mainEndAuto == IF in.isRow THEN it.autoRight ELSE it.autoBottom
            crossStartAuto == IF in.isRow THEN it.autoTop ELSE it.autoLeft
            crossEndAuto == IF in.isRow THEN it.autoBottom ELSE it.autoRight
            isFirst == IF in.dirReverse THEN i = N ELSE i = 1
            offsetMain == AlignmentOffset(free1, N, in.gapMain, justifyMode, in.dirReverse, isFirst)
            freeCross == line.crossSize - it.outerCross
            margin1 == IF active
                       THEN IF mainStartAuto /\ in.isRow THEN [it.margin EXCEPT !.left = mainMargin]
                            ELSE IF mainStartAuto /\ ~in.isRow THEN [it.margin EXCEPT !.top = mainMargin]
                            ELSE IF mainEndAuto /\ in.isRow THEN [it.margin EXCEPT !.right = mainMargin]
                            ELSE IF mainEndAuto /\ ~in.isRow THEN [it.margin EXCEPT !.bottom = mainMargin]
                            ELSE it.margin
                       ELSE it.margin
            margin2 == IF crossStartAuto /\ crossEndAuto
                       THEN IF in.isRow
                            THEN [it.margin EXCEPT !.top = freeCross \div 2, !.bottom = freeCross \div 2]
                            ELSE [it.margin EXCEPT !.left = freeCross \div 2, !.right = freeCross \div 2]
                       ELSE IF crossStartAuto
                            THEN IF in.isRow THEN [it.margin EXCEPT !.top = freeCross]
                                 ELSE [it.margin EXCEPT !.left = freeCross]
                       ELSE IF crossEndAuto
                            THEN IF in.isRow THEN [it.margin EXCEPT !.bottom = freeCross]
                                 ELSE [it.margin EXCEPT !.right = freeCross]
                       ELSE it.margin
            offsetCross == IF crossStartAuto \/ crossEndAuto
                           THEN it.offsetCross
                           ELSE AlignCross(in, line, it, freeCross, maxBaseline, maxBottom)
        IN [outerMain |-> it.outerMain, outerCross |-> it.outerCross,
            baseline |-> it.baseline, autoLeft |-> it.autoLeft, autoRight |-> it.autoRight,
            autoTop |-> it.autoTop, autoBottom |-> it.autoBottom,
            align |-> it.align, safe |-> it.safe,
            margin |-> margin2, offsetMain |-> offsetMain, offsetCross |-> offsetCross]
  IN [i \in Items |-> UpdateItem(i, items0[i])]

AlignLineOffset(in, lineIndex) ==
  LET totalGap == SumAxisGaps(in.gapCross, M)
      free == in.innerCross - in.totalCross - totalGap
      mode == ApplyFallback(free, M, in.alignContent, FALSE)
      isFirst == IF in.isWrapReverse THEN lineIndex = M ELSE lineIndex = 1
  IN AlignmentOffset(free, M, in.gapCross, mode, in.isWrapReverse, isFirst)

LineReference(in, lineIndex) ==
  [items |-> SolveLineMainCross(in, in.lines[lineIndex]),
   offsetCross |-> AlignLineOffset(in, lineIndex)]

Reference(in) ==
  [lines |-> [l \in Lines |-> LineReference(in, l)]]
=============================================================================
