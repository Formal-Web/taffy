------------------------------ MODULE GridFrWorkgroup ------------------------------
(* Reduced model of the workgroup-per-axis GPU kernel: N lanes/tracks with
   parallel active selection, reduction, validity check and shared fr
   publication. The barrier constants switch each workgroup phase. *)
EXTENDS GridFr
CONSTANTS WaitForInit, WaitForReduce, WaitForHyp, WaitForValid
ASSUME N = 3

Lanes == 0..(N - 1)
MaxIterations == N + 1
AllLanesAtRound(round, pc, r, stage) ==
  \A l \in Lanes : round[l] > r \/ (round[l] = r /\ pc[l] >= stage)

VARIABLES in, pc, round, hyp, prev_hyp, lane_used, lane_flex, lane_invalid,
          done, outputs
vars == <<in, pc, round, hyp, prev_hyp, lane_used, lane_flex, lane_invalid,
           done, outputs>>

TrackOf(l) == in.tracks[l + 1]
ActiveOf(l, h) == TrackOf(l).flex /\ TrackOf(l).f * h >= TrackOf(l).b
UsedOf(l, h) == IF ActiveOf(l, h) THEN 0 ELSE TrackOf(l).b
FlexOf(l, h) == IF ActiveOf(l, h) THEN TrackOf(l).f ELSE 0
ValidOf(l, prev, next) ==
  ~TrackOf(l).flex
  \/ TrackOf(l).f * next >= TrackOf(l).b
  \/ TrackOf(l).f * prev < TrackOf(l).b

InitStep(l) ==
  /\ pc[l] = 0
  /\ IF l = 0 THEN hyp' = INF ELSE UNCHANGED hyp
  /\ pc' = [pc EXCEPT ![l] = 1]
  /\ UNCHANGED <<in, round, prev_hyp, lane_used, lane_flex, lane_invalid,
                  done, outputs>>

SelectStep(l) ==
  /\ pc[l] = 1
  /\ WaitForInit =>
       \A j \in Lanes : round[j] > 0 \/ (round[j] = 0 /\ pc[j] >= 1)
  /\ lane_used' = [lane_used EXCEPT ![l] = UsedOf(l, hyp)]
  /\ lane_flex' = [lane_flex EXCEPT ![l] = FlexOf(l, hyp)]
  /\ pc' = [pc EXCEPT ![l] = 2]
  /\ UNCHANGED <<in, round, hyp, prev_hyp, lane_invalid, done, outputs>>

ReduceStep(l) ==
  /\ pc[l] = 2
  /\ WaitForReduce => AllLanesAtRound(round, pc, round[l], 2)
  /\ IF l = 0
     THEN /\ prev_hyp' = hyp
          /\ hyp' = (in.w - Sum(lane_used, Lanes)) \div Max(Sum(lane_flex, Lanes), 1)
     ELSE /\ UNCHANGED prev_hyp
          /\ UNCHANGED hyp
  /\ pc' = [pc EXCEPT ![l] = 3]
  /\ UNCHANGED <<in, round, lane_used, lane_flex, lane_invalid, done, outputs>>

ValidateStep(l) ==
  /\ pc[l] = 3
  /\ WaitForHyp => AllLanesAtRound(round, pc, round[l], 3)
  /\ lane_invalid' = [lane_invalid EXCEPT
       ![l] = IF ValidOf(l, prev_hyp, hyp) THEN 0 ELSE 1]
  /\ pc' = [pc EXCEPT ![l] = 4]
  /\ UNCHANGED <<in, round, hyp, prev_hyp, lane_used, lane_flex, done, outputs>>

DecideStep(l) ==
  /\ pc[l] = 4
  /\ WaitForValid => AllLanesAtRound(round, pc, round[l], 4)
  /\ IF l = 0
     THEN done' = IF Sum(lane_invalid, Lanes) = 0 \/ round[l] + 1 >= MaxIterations
                   THEN 1 ELSE 0
     ELSE UNCHANGED done
  /\ pc' = [pc EXCEPT ![l] = 5]
  /\ UNCHANGED <<in, round, hyp, prev_hyp, lane_used, lane_flex, lane_invalid,
                  outputs>>

ContinueStep(l) ==
  /\ pc[l] = 5
  /\ WaitForValid => AllLanesAtRound(round, pc, round[l], 5)
  /\ IF done = 1
     THEN /\ UNCHANGED round
          /\ pc' = [pc EXCEPT ![l] = 6]
     ELSE /\ round' = [round EXCEPT ![l] = @ + 1]
          /\ pc' = [pc EXCEPT ![l] = 1]
  /\ UNCHANGED <<in, hyp, prev_hyp, lane_used, lane_flex, lane_invalid, done,
                  outputs>>

UpdateStep(l) ==
  /\ pc[l] = 6
  /\ LET tr == TrackOf(l)
     IN outputs' = [outputs EXCEPT
          ![l + 1] = IF tr.flex THEN Max(tr.b, tr.f * hyp) ELSE tr.b]
  /\ pc' = [pc EXCEPT ![l] = 7]
  /\ UNCHANGED <<in, round, hyp, prev_hyp, lane_used, lane_flex, lane_invalid,
                  done>>

Init ==
  /\ in \in Inputs
  /\ pc = [l \in Lanes |-> 0]
  /\ round = [l \in Lanes |-> 0]
  /\ hyp = -1
  /\ prev_hyp = -1
  /\ lane_used = [l \in Lanes |-> -1]
  /\ lane_flex = [l \in Lanes |-> -1]
  /\ lane_invalid = [l \in Lanes |-> -1]
  /\ done = 0
  /\ outputs = [i \in Items |-> -1]

AllDone == \A l \in Lanes : pc[l] = 7
SameAsReference == AllDone => outputs = Expand(in)

Next ==
  \/ \E l \in Lanes : InitStep(l)
  \/ \E l \in Lanes : SelectStep(l)
  \/ \E l \in Lanes : ReduceStep(l)
  \/ \E l \in Lanes : ValidateStep(l)
  \/ \E l \in Lanes : DecideStep(l)
  \/ \E l \in Lanes : ContinueStep(l)
  \/ \E l \in Lanes : UpdateStep(l)
  \/ (AllDone /\ UNCHANGED vars)

Spec == Init /\ [][Next]_vars
=============================================================================
