------------------------------ MODULE FlexLinesSequential ------------------------------
(* Sequential CPU and GPU serial-per-container refinement: walks the items
   once while maintaining only the current line length, writing line-end
   markers in a flat output array. *)
EXTENDS FlexLines
VARIABLES in, nextIndex, lineStart, lineLength, outputs
vars == <<in, nextIndex, lineStart, lineLength, outputs>>

Init ==
  /\ in \in Inputs
  /\ nextIndex = 1
  /\ lineStart = 1
  /\ lineLength = 0
  /\ outputs = EmptyOutput

Step ==
  /\ nextIndex <= N
  /\ LET i == nextIndex
         mode == EffectiveMode(in)
         gapContribution == IF i = lineStart THEN 0 ELSE in.gap
         nextLength == lineLength + in.items[i] + gapContribution
         isBreak == mode.kind = "Definite" /\ nextLength > mode.limit /\ i # lineStart
     IN /\ IF mode.kind = "Single"
           THEN /\ nextIndex' = i + 1
                /\ lineStart' = lineStart
                /\ lineLength' = lineLength
                /\ outputs' = [outputs EXCEPT ![i] = IF i = N THEN 1 ELSE 0]
           ELSE IF mode.kind = "Each"
           THEN /\ nextIndex' = i + 1
                /\ lineStart' = lineStart
                /\ lineLength' = lineLength
                /\ outputs' = [outputs EXCEPT ![i] = 1]
           ELSE IF isBreak
           THEN /\ nextIndex' = i
                /\ lineStart' = i
                /\ lineLength' = 0
                /\ outputs' = [outputs EXCEPT ![i - 1] = 1]
           ELSE /\ nextIndex' = i + 1
                /\ lineStart' = lineStart
                /\ lineLength' = nextLength
                /\ outputs' = [outputs EXCEPT ![i] = IF i = N THEN 1 ELSE 0]
  /\ UNCHANGED in

AllDone == nextIndex = N + 1
SameAsReference == AllDone => outputs = Reference(in)

Next ==
  \/ Step
  \/ (AllDone /\ UNCHANGED vars)

Spec == Init /\ [][Next]_vars
=============================================================================
