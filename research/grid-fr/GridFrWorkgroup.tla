------------------------------ MODULE GridFrWorkgroup ------------------------------
(* Reduced model of the workgroup-per-axis GPU kernel: 2 lanes, 2 tracks, and
   N+1 fixed iterations of the fr fixed-point update. The barrier constants
   switch each synchronization point of the workgroup phases. *)
EXTENDS GridFr
CONSTANTS WaitForInit, WaitForReduce, WaitForHyp
ASSUME N = 3

Lanes == 0..(N - 1)
MaxIterations == N + 1
AllLanesDoneAt(pc, stage) == \A l \in Lanes : pc[l] >= stage
AllLanesAtRound(round, pc, r, stage) ==
  \A l \in Lanes : round[l] > r \/ (round[l] = r /\ pc[l] >= stage)

VARIABLES in, pc, round, hyp, lane_used, lane_flex, outputs
vars == <<in, pc, round, hyp, lane_used, lane_flex, outputs>>

TrackOf(l) == in.tracks[l + 1]
ActiveOf(l, h) == TrackOf(l).flex /\ TrackOf(l).f * h >= TrackOf(l).b
UsedOf(l, h) == IF ActiveOf(l, h) THEN 0 ELSE TrackOf(l).b
FlexOf(l, h) == IF ActiveOf(l, h) THEN TrackOf(l).f ELSE 0

InitStep(l) ==
  /\ pc[l] = 0
  /\ IF l = 0 THEN hyp' = INF ELSE UNCHANGED hyp
  /\ pc' = [pc EXCEPT ![l] = 1]
  /\ UNCHANGED <<in, round, lane_used, lane_flex, outputs>>

SelectStep(l) ==
  /\ pc[l] = 1
  /\ WaitForInit =>
       \A j \in Lanes : round[j] > 0 \/ (round[j] = 0 /\ pc[j] >= 1)
  /\ lane_used' = [lane_used EXCEPT ![l] = UsedOf(l, hyp)]
  /\ lane_flex' = [lane_flex EXCEPT ![l] = FlexOf(l, hyp)]
  /\ pc' = [pc EXCEPT ![l] = 2]
  /\ UNCHANGED <<in, round, hyp, outputs>>

ReduceStep(l) ==
  /\ pc[l] = 2
  /\ WaitForReduce => AllLanesAtRound(round, pc, round[l], 2)
  /\ IF l = 0
     THEN hyp' = (in.w - Sum(lane_used, Lanes)) \div Max(Sum(lane_flex, Lanes), 1)
     ELSE UNCHANGED hyp
  /\ pc' = [pc EXCEPT ![l] = 3]
  /\ UNCHANGED <<in, round, lane_used, lane_flex, outputs>>

AdvanceStep(l) ==
  /\ pc[l] = 3
  /\ WaitForHyp => AllLanesAtRound(round, pc, round[l], 3)
  /\ IF round[l] < N
     THEN /\ round' = [round EXCEPT ![l] = @ + 1]
          /\ pc' = [pc EXCEPT ![l] = 1]
     ELSE /\ UNCHANGED round
          /\ pc' = [pc EXCEPT ![l] = 4]
  /\ UNCHANGED <<in, hyp, lane_used, lane_flex, outputs>>

UpdateStep(l) ==
  /\ pc[l] = 4
  /\ LET tr == TrackOf(l)
     IN outputs' = [outputs EXCEPT
          ![l + 1] = IF tr.flex THEN Max(tr.b, tr.f * hyp) ELSE tr.b]
  /\ pc' = [pc EXCEPT ![l] = 5]
  /\ UNCHANGED <<in, round, hyp, lane_used, lane_flex>>

Init ==
  /\ in \in Inputs
  /\ pc = [l \in Lanes |-> 0]
  /\ round = [l \in Lanes |-> 0]
  /\ hyp = -1
  /\ lane_used = [l \in Lanes |-> -1]
  /\ lane_flex = [l \in Lanes |-> -1]
  /\ outputs = [i \in Items |-> -1]

AllDone == \A l \in Lanes : pc[l] = 5
SameAsReference == AllDone => outputs = Expand(in)

Next ==
  \/ \E l \in Lanes : InitStep(l)
  \/ \E l \in Lanes : SelectStep(l)
  \/ \E l \in Lanes : ReduceStep(l)
  \/ \E l \in Lanes : AdvanceStep(l)
  \/ \E l \in Lanes : UpdateStep(l)
  \/ (AllDone /\ UNCHANGED vars)

Spec == Init /\ [][Next]_vars
===============================================================================
