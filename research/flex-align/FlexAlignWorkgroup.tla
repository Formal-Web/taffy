------------------------------ MODULE FlexAlignWorkgroup ------------------------------
(* GPU workgroup-per-line refinement: lanes compute per-item partial sums,
   auto-margin counts, max baseline and max baseline-to-bottom distance;
   a reducer lane combines the partials; lane 0 publishes the shared line
   scalars; then lanes update item margins/offsets and publish the line
   align-content offset. Switches model the partial, reduce and publish
   barriers. Models line 1 of the container; lines are independent units. *)
EXTENDS FlexAlign
CONSTANTS WaitForPartials, WaitForReduce, WaitForPublish
ASSUME N = 2
Lanes == 0..(N - 1)
Reducer == N - 1
AllLanesAtStage(pc, stage) == \A l \in Lanes : pc[l] >= stage

RECURSIVE SumPartial(_, _, _)
SumPartial(arr, i, acc) ==
  IF i > N THEN acc ELSE SumPartial(arr, i + 1, acc + arr[i])
RECURSIVE MaxPartial(_, _, _)
MaxPartial(arr, i, acc) ==
  IF i > N THEN acc ELSE MaxPartial(arr, i + 1, Max(acc, arr[i]))

VARIABLES in, pc, partialOuter, partialAuto, partialBase, partialBottom,
          reducedOuter, reducedAuto, reducedBase, reducedBottom,
          sharedFree, sharedMargin, sharedActive, sharedJustify, sharedBase, sharedBottom,
          outputs
vars == <<in, pc, partialOuter, partialAuto, partialBase, partialBottom,
         reducedOuter, reducedAuto, reducedBase, reducedBottom,
         sharedFree, sharedMargin, sharedActive, sharedJustify, sharedBase, sharedBottom,
         outputs>>

ZeroItemOutput == [margin |-> ZeroRect, offsetMain |-> 0, offsetCross |-> 0]

EmptyOutputs == [items |-> [i \in Items |-> ZeroItemOutput], offsetCross |-> 0]

PartialStep(l) ==
  /\ pc[l] = 0
  /\ LET line == in.lines[1]
         it == line.items[l + 1]
         mainAuto == IF in.isRow
                     THEN (IF it.autoLeft THEN 1 ELSE 0) + (IF it.autoRight THEN 1 ELSE 0)
                     ELSE (IF it.autoTop THEN 1 ELSE 0) + (IF it.autoBottom THEN 1 ELSE 0)
     IN /\ partialOuter' = [partialOuter EXCEPT ![l + 1] = it.outerMain]
        /\ partialAuto' = [partialAuto EXCEPT ![l + 1] = mainAuto]
        /\ partialBase' = [partialBase EXCEPT ![l + 1] = it.baseline]
        /\ partialBottom' =
             [partialBottom EXCEPT ![l + 1] =
               IF Participates(in, it) THEN it.outerCross - it.baseline ELSE 0]
        /\ pc' = [pc EXCEPT ![l] = 1]
        /\ UNCHANGED <<in, reducedOuter, reducedAuto, reducedBase, reducedBottom,
                      sharedFree, sharedMargin, sharedActive, sharedJustify, sharedBase,
                      sharedBottom, outputs>>

ReduceStep ==
  /\ pc[Reducer] = 1
  /\ WaitForPartials => AllLanesAtStage(pc, 1)
  /\ reducedOuter' = SumPartial(partialOuter, 1, 0)
  /\ reducedAuto' = SumPartial(partialAuto, 1, 0)
  /\ reducedBase' = MaxPartial(partialBase, 1, 0)
  /\ reducedBottom' = MaxPartial(partialBottom, 1, 0)
  /\ pc' = [pc EXCEPT ![Reducer] = 2]
  /\ UNCHANGED <<in, partialOuter, partialAuto, partialBase, partialBottom,
                sharedFree, sharedMargin, sharedActive, sharedJustify, sharedBase,
                sharedBottom, outputs>>

PublishStep ==
  /\ pc[0] = 1
  /\ WaitForReduce => pc[Reducer] >= 2
  /\ LET used == SumAxisGaps(in.gapMain, N) + reducedOuter
         free0 == in.innerMain - used
         active == free0 > 0 /\ reducedAuto > 0
         free1 == IF active THEN 0 ELSE free0
     IN /\ sharedFree' = free1
        /\ sharedMargin' = IF active THEN free0 \div reducedAuto ELSE 0
        /\ sharedActive' = active
        /\ sharedJustify' = ApplyFallback(free1, N, in.justify, FALSE)
        /\ sharedBase' = reducedBase
        /\ sharedBottom' = reducedBottom
        /\ pc' = [pc EXCEPT ![0] = 2]
        /\ UNCHANGED <<in, partialOuter, partialAuto, partialBase, partialBottom,
                      reducedOuter, reducedAuto, reducedBase, reducedBottom, outputs>>

ItemResult(i) ==
  LET line == in.lines[1]
      it == line.items[i]
      mainStartAuto == IF in.isRow THEN it.autoLeft ELSE it.autoTop
      mainEndAuto == IF in.isRow THEN it.autoRight ELSE it.autoBottom
      crossStartAuto == IF in.isRow THEN it.autoTop ELSE it.autoLeft
      crossEndAuto == IF in.isRow THEN it.autoBottom ELSE it.autoRight
      isFirst == IF in.dirReverse THEN i = N ELSE i = 1
      offsetMain == AlignmentOffset(sharedFree, N, in.gapMain, sharedJustify, in.dirReverse, isFirst)
      freeCross == line.crossSize - it.outerCross
      margin1 == IF sharedActive
                 THEN IF mainStartAuto /\ in.isRow THEN [it.margin EXCEPT !.left = sharedMargin]
                      ELSE IF mainStartAuto /\ ~in.isRow THEN [it.margin EXCEPT !.top = sharedMargin]
                      ELSE IF mainEndAuto /\ in.isRow THEN [it.margin EXCEPT !.right = sharedMargin]
                      ELSE IF mainEndAuto /\ ~in.isRow THEN [it.margin EXCEPT !.bottom = sharedMargin]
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
                     ELSE AlignCross(in, line, it, freeCross, sharedBase, sharedBottom)
  IN [margin |-> margin2, offsetMain |-> offsetMain, offsetCross |-> offsetCross]

UpdateStep(l) ==
  /\ pc[l] = 2
  /\ WaitForPublish => pc[0] >= 2
  /\ outputs' = [outputs EXCEPT
       !.items[l + 1] = ItemResult(l + 1),
       !.offsetCross = IF l = N - 1 THEN AlignLineOffset(in, 1) ELSE outputs.offsetCross]
  /\ pc' = [pc EXCEPT ![l] = 3]
  /\ UNCHANGED <<in, partialOuter, partialAuto, partialBase, partialBottom,
                reducedOuter, reducedAuto, reducedBase, reducedBottom,
                sharedFree, sharedMargin, sharedActive, sharedJustify, sharedBase,
                sharedBottom>>

Init ==
  /\ in \in Inputs
  /\ pc = [l \in Lanes |-> 0]
  /\ partialOuter = [i \in Items |-> 0]
  /\ partialAuto = [i \in Items |-> 0]
  /\ partialBase = [i \in Items |-> 0]
  /\ partialBottom = [i \in Items |-> 0]
  /\ reducedOuter = 0
  /\ reducedAuto = 0
  /\ reducedBase = 0
  /\ reducedBottom = 0
  /\ sharedFree = 0
  /\ sharedMargin = 0
  /\ sharedActive = FALSE
  /\ sharedJustify = 0
  /\ sharedBase = 0
  /\ sharedBottom = 0
  /\ outputs = EmptyOutputs

AllDone == \A l \in Lanes : pc[l] = 3
Observable == [items |-> [i \in Items |-> outputs.items[i]], offsetCross |-> outputs.offsetCross]
WorkgroupLineRef ==
  LET ref == Reference(in).lines[1] IN
  [items |-> [i \in Items |->
     [margin |-> ref.items[i].margin,
      offsetMain |-> ref.items[i].offsetMain,
      offsetCross |-> ref.items[i].offsetCross]],
   offsetCross |-> ref.offsetCross]
SameAsReference == AllDone => Observable = WorkgroupLineRef

Next ==
  \/ \E l \in Lanes : PartialStep(l)
  \/ ReduceStep
  \/ PublishStep
  \/ \E l \in Lanes : UpdateStep(l)
  \/ (AllDone /\ UNCHANGED vars)

Spec == Init /\ [][Next]_vars
=============================================================================
