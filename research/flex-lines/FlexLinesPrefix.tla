------------------------------ MODULE FlexLinesPrefix ------------------------------
(* Within-container CPU parallel refinement: worker lanes compute chunk prefix
   sums of (size + gap) in parallel, then the main lane combines the chunks
   into the global prefix and scans prefix differences to place line breaks.
   Exact on the integer domain; the implementation guards this path with an
   exact-summation check and falls back to sequential elsewhere. *)
EXTENDS FlexLines
CONSTANTS WaitForJoin
ASSUME N = 3

Lanes == 0..(N - 1)
AllLanesAtStage(pc, stage) == \A l \in Lanes : pc[l] >= stage

VARIABLES in, pc, chunk, outputs
vars == <<in, pc, chunk, outputs>>

ChunkValue(i) == IF i = 1 THEN in.items[1] ELSE in.gap + in.items[i]

RECURSIVE BuildPrefix(_, _, _, _)
BuildPrefix(chunks, i, acc, out) ==
  IF i > N
  THEN out
  ELSE LET next == acc + chunks[i]
       IN BuildPrefix(chunks, i + 1, next, [out EXCEPT ![i] = next])

RECURSIVE ScanPrefix(_, _, _, _, _)
ScanPrefix(input, prefix, lineStart, i, out) ==
  IF lineStart > N
  THEN out
  ELSE LET beforeStart == IF lineStart > 1 THEN prefix[lineStart - 1] ELSE 0
           lineLength == prefix[i] - beforeStart - (IF lineStart > 1 THEN input.gap ELSE 0)
           limit == EffectiveMode(input).limit
       IN IF i > lineStart /\ lineLength > limit
          THEN ScanPrefix(input, prefix, i, i, [out EXCEPT ![i - 1] = 1])
          ELSE IF i = N
          THEN [out EXCEPT ![i] = 1]
          ELSE ScanPrefix(input, prefix, lineStart, i + 1, out)

PrefixReference(input, chunks) ==
  LET mode == EffectiveMode(input)
      prefix == BuildPrefix(chunks, 1, 0, [i \in Items |-> 0])
  IN CASE mode.kind = "Single" -> SingleLineOutput
       [] mode.kind = "Each" -> EachItemOutput
       [] OTHER -> ScanPrefix(input, prefix, 1, 1, EmptyOutput)

ChunkStep(l) ==
  /\ pc[l] = 0
  /\ chunk' = [chunk EXCEPT ![l + 1] = ChunkValue(l + 1)]
  /\ pc' = [pc EXCEPT ![l] = 1]
  /\ UNCHANGED <<in, outputs>>

CombineStep ==
  /\ pc[0] = 1
  /\ WaitForJoin => AllLanesAtStage(pc, 1)
  /\ outputs' = PrefixReference(in, chunk)
  /\ pc' = [pc EXCEPT ![0] = 2]
  /\ UNCHANGED <<in, chunk>>

Init ==
  /\ in \in Inputs
  /\ pc = [l \in Lanes |-> 0]
  /\ chunk = [i \in Items |-> -1]
  /\ outputs = [i \in Items |-> -1]

AllDone == pc[0] = 2 /\ \A l \in Lanes : l = 0 \/ pc[l] = 1
SameAsReference == AllDone => outputs = Reference(in)

Next ==
  \/ \E l \in Lanes : ChunkStep(l)
  \/ CombineStep
  \/ (AllDone /\ UNCHANGED vars)

Spec == Init /\ [][Next]_vars
=============================================================================
