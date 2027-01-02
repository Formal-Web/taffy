------------------------------ MODULE FlexAlignSequential ------------------------------
(* Sequential CPU and GPU serial-per-line refinement: each line accumulates
   outer size, main auto-margin count, max baseline and max baseline-to-bottom
   distance across its items, computes the shared scalars, then updates each
   item's margins/offsets and the line's align-content offset. *)
EXTENDS FlexAlign
VARIABLES in, phase, lineIndex, itemIndex, accumUsed, accumAuto, maxBase, maxBottom,
          freeMain, mainMargin, mainActive, justifyMode, outputs
vars == <<in, phase, lineIndex, itemIndex, accumUsed, accumAuto, maxBase, maxBottom,
         freeMain, mainMargin, mainActive, justifyMode, outputs>>

ItemOutputOf(it) ==
  [margin |-> it.margin, offsetMain |-> it.offsetMain, offsetCross |-> it.offsetCross]

EmptyOutputs ==
  [lines |-> [l \in Lines |->
     [items |-> [i \in Items |-> ItemOutputOf(InitItem(CHOOSE x \in ItemTypes : TRUE))],
      offsetCross |-> 0]]]

ItemResult(input, line, lineIdx, i) ==
  LET it == line.items[i]
      mainStartAuto == IF input.isRow THEN it.autoLeft ELSE it.autoTop
      mainEndAuto == IF input.isRow THEN it.autoRight ELSE it.autoBottom
      crossStartAuto == IF input.isRow THEN it.autoTop ELSE it.autoLeft
      crossEndAuto == IF input.isRow THEN it.autoBottom ELSE it.autoRight
      isFirst == IF input.dirReverse THEN i = N ELSE i = 1
      offsetMain == AlignmentOffset(freeMain, N, input.gapMain, justifyMode, input.dirReverse, isFirst)
      freeCross == line.crossSize - it.outerCross
      margin1 == IF mainActive
                 THEN IF mainStartAuto /\ input.isRow THEN [it.margin EXCEPT !.left = mainMargin]
                      ELSE IF mainStartAuto /\ ~input.isRow THEN [it.margin EXCEPT !.top = mainMargin]
                      ELSE IF mainEndAuto /\ input.isRow THEN [it.margin EXCEPT !.right = mainMargin]
                      ELSE IF mainEndAuto /\ ~input.isRow THEN [it.margin EXCEPT !.bottom = mainMargin]
                      ELSE it.margin
                 ELSE it.margin
      margin2 == IF crossStartAuto /\ crossEndAuto
                 THEN IF input.isRow
                      THEN [it.margin EXCEPT !.top = freeCross \div 2, !.bottom = freeCross \div 2]
                      ELSE [it.margin EXCEPT !.left = freeCross \div 2, !.right = freeCross \div 2]
                 ELSE IF crossStartAuto
                      THEN IF input.isRow THEN [it.margin EXCEPT !.top = freeCross]
                           ELSE [it.margin EXCEPT !.left = freeCross]
                 ELSE IF crossEndAuto
                      THEN IF input.isRow THEN [it.margin EXCEPT !.bottom = freeCross]
                           ELSE [it.margin EXCEPT !.right = freeCross]
                 ELSE it.margin
      offsetCross == IF crossStartAuto \/ crossEndAuto
                     THEN it.offsetCross
                     ELSE AlignCross(in, line, it, freeCross, maxBase, maxBottom)
  IN [margin |-> margin2, offsetMain |-> offsetMain, offsetCross |-> offsetCross]

Init ==
  /\ in \in Inputs
  /\ phase = 0
  /\ lineIndex = 1
  /\ itemIndex = 1
  /\ accumUsed = 0
  /\ accumAuto = 0
  /\ maxBase = 0
  /\ maxBottom = 0
  /\ freeMain = 0
  /\ mainMargin = 0
  /\ mainActive = FALSE
  /\ justifyMode = 0
  /\ outputs = EmptyOutputs

Step ==
  \* Phase 0: per-line reductions over items.
  \/ /\ phase = 0 /\ lineIndex <= M /\ itemIndex <= N
     /\ LET line == in.lines[lineIndex]
            it == line.items[itemIndex]
            mainAuto == IF in.isRow
                        THEN (IF it.autoLeft THEN 1 ELSE 0) + (IF it.autoRight THEN 1 ELSE 0)
                        ELSE (IF it.autoTop THEN 1 ELSE 0) + (IF it.autoBottom THEN 1 ELSE 0)
        IN /\ accumUsed' = accumUsed + it.outerMain
           /\ accumAuto' = accumAuto + mainAuto
           /\ maxBase' = Max(maxBase, it.baseline)
           /\ maxBottom' = Max(maxBottom, IF Participates(in, it) THEN it.outerCross - it.baseline ELSE 0)
           /\ itemIndex' = itemIndex + 1
           /\ UNCHANGED <<in, phase, lineIndex, freeMain, mainMargin, mainActive, justifyMode, outputs>>
  \/ /\ phase = 0 /\ lineIndex <= M /\ itemIndex > N
     /\ phase' = 1
     /\ UNCHANGED <<in, lineIndex, itemIndex, accumUsed, accumAuto, maxBase, maxBottom,
                    freeMain, mainMargin, mainActive, justifyMode, outputs>>
  \* Phase 1: compute per-line shared scalars.
  \/ /\ phase = 1 /\ lineIndex <= M
     /\ LET used == SumAxisGaps(in.gapMain, N) + accumUsed
            free0 == in.innerMain - used
            active == free0 > 0 /\ accumAuto > 0
            free1 == IF active THEN 0 ELSE free0
        IN /\ mainActive' = active
           /\ mainMargin' = IF active THEN free0 \div accumAuto ELSE 0
           /\ freeMain' = free1
           /\ justifyMode' = ApplyFallback(free1, N, in.justify, FALSE)
           /\ phase' = 2
           /\ itemIndex' = 1
           /\ UNCHANGED <<in, lineIndex, accumUsed, accumAuto, maxBase, maxBottom, outputs>>
  \* Phase 2: update each item and the line align-content offset.
  \/ /\ phase = 2 /\ lineIndex <= M /\ itemIndex <= N
     /\ outputs' = [outputs EXCEPT
          !.lines[lineIndex].items[itemIndex] =
             ItemResult(in, in.lines[lineIndex], lineIndex, itemIndex)]
     /\ itemIndex' = itemIndex + 1
     /\ UNCHANGED <<in, phase, lineIndex, accumUsed, accumAuto, maxBase, maxBottom,
                    freeMain, mainMargin, mainActive, justifyMode>>
  \/ /\ phase = 2 /\ lineIndex <= M /\ itemIndex > N
     /\ outputs' = [outputs EXCEPT
          !.lines[lineIndex].offsetCross = AlignLineOffset(in, lineIndex)]
     /\ lineIndex' = lineIndex + 1
     /\ itemIndex' = 1
     /\ phase' = 0
     /\ accumUsed' = 0
     /\ accumAuto' = 0
     /\ maxBase' = 0
     /\ maxBottom' = 0
     /\ UNCHANGED <<in, freeMain, mainMargin, mainActive, justifyMode>>
  \/ /\ phase = 0 /\ lineIndex > M
     /\ phase' = 3
     /\ UNCHANGED <<in, lineIndex, itemIndex, accumUsed, accumAuto, maxBase, maxBottom,
                    freeMain, mainMargin, mainActive, justifyMode, outputs>>

AllDone == phase = 3
Observable == [lines |-> [l \in Lines |->
  [items |-> [i \in Items |->
     [margin |-> outputs.lines[l].items[i].margin,
      offsetMain |-> outputs.lines[l].items[i].offsetMain,
      offsetCross |-> outputs.lines[l].items[i].offsetCross]],
   offsetCross |-> outputs.lines[l].offsetCross]]]
ReferenceOutput == [lines |-> [l \in Lines |->
  [items |-> [i \in Items |->
     [margin |-> Reference(in).lines[l].items[i].margin,
      offsetMain |-> Reference(in).lines[l].items[i].offsetMain,
      offsetCross |-> Reference(in).lines[l].items[i].offsetCross]],
   offsetCross |-> Reference(in).lines[l].offsetCross]]]
SameAsReference == AllDone => Observable = ReferenceOutput

Next ==
  \/ Step
  \/ (AllDone /\ UNCHANGED vars)

Spec == Init /\ [][Next]_vars
=============================================================================
