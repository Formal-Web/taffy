------------------------------ MODULE GridMaximiseWorkgroup ------------------------------
(* Reduced model of the workgroup-per-axis GPU kernel: one lane per track with
   parallel base-sum reduction, capacity selection, equal-step publication,
   per-lane updates and removal reduction. The barrier constants switch each
   workgroup synchronization point of the implementation's phase pipeline. *)
EXTENDS GridMaximise
CONSTANTS WaitForInit, WaitForSelect, WaitForStep, WaitForRemoved
ASSUME N = 3

Lanes == 0..(N - 1)
MaxIterations == N + 1
INF == 1000000000
AllLanesAtRound(round, pc, r, stage) ==
  \A l \in Lanes : pc[l] = 7 \/ round[l] > r \/ (round[l] = r /\ pc[l] >= stage)

VARIABLES in, pc, round, cur, remaining, step,
          lane_base, lane_active, lane_min, lane_removed
vars == <<in, pc, round, cur, remaining, step,
          lane_base, lane_active, lane_min, lane_removed>>

TrackOf(l) == in.tracks[l + 1]

InitStep(l) ==
  /\ pc[l] = 0
  /\ cur' = [cur EXCEPT ![l + 1] = TrackOf(l).b]
  /\ lane_base' = [lane_base EXCEPT ![l] = TrackOf(l).b]
  /\ pc' = [pc EXCEPT ![l] = 1]
  /\ UNCHANGED <<in, round, remaining, step, lane_active, lane_min, lane_removed>>

InitReduceStep(l) ==
  /\ pc[l] = 1
  /\ WaitForInit => AllLanesAtRound(round, pc, 0, 1)
  /\ IF l = 0 THEN remaining' = in.w - Sum(lane_base, Lanes)
     ELSE UNCHANGED remaining
  /\ pc' = [pc EXCEPT ![l] = 2]
  /\ UNCHANGED <<in, round, cur, step, lane_base, lane_active, lane_min, lane_removed>>

SelectStep(l) ==
  /\ pc[l] = 2
  /\ LET tr == TrackOf(l)
         active == cur[l + 1] < tr.l
     IN /\ lane_active' = [lane_active EXCEPT ![l] = IF active THEN 1 ELSE 0]
        /\ lane_min' = [lane_min EXCEPT ![l] = IF active THEN tr.l - cur[l + 1] ELSE INF]
  /\ pc' = [pc EXCEPT ![l] = 3]
  /\ UNCHANGED <<in, round, cur, remaining, step, lane_base, lane_removed>>

StepReduceStep(l) ==
  /\ pc[l] = 3
  /\ WaitForSelect => AllLanesAtRound(round, pc, round[l], 3)
  /\ IF l = 0 THEN
       LET active == Sum(lane_active, Lanes)
           minSlack == MinVal(lane_min, Lanes)
           share == IF active > 0 THEN remaining \div active ELSE 0
           can_step == active > 0 /\ remaining > 0 /\ round[l] < MaxIterations
       IN step' = IF can_step
                  THEN IF minSlack < share THEN minSlack ELSE share
                  ELSE 0
     ELSE UNCHANGED step
  /\ pc' = [pc EXCEPT ![l] = 4]
  /\ UNCHANGED <<in, round, cur, remaining, lane_base, lane_active, lane_min, lane_removed>>

UpdateStep(l) ==
  /\ pc[l] = 4
  /\ WaitForStep => AllLanesAtRound(round, pc, round[l], 4)
  /\ IF step = 0
     THEN /\ pc' = [pc EXCEPT ![l] = 7]
          /\ UNCHANGED <<cur, lane_removed>>
     ELSE LET tr == TrackOf(l)
               accepted == cur[l + 1] + step <= tr.l
          IN /\ cur' = IF accepted
                       THEN [cur EXCEPT ![l + 1] = cur[l + 1] + step]
                       ELSE cur
             /\ lane_removed' = [lane_removed EXCEPT ![l] = IF accepted THEN step ELSE 0]
             /\ pc' = [pc EXCEPT ![l] = 5]
  /\ UNCHANGED <<in, round, remaining, step, lane_base, lane_active, lane_min>>

FinishStep(l) ==
  /\ pc[l] = 5
  /\ WaitForRemoved => AllLanesAtRound(round, pc, round[l], 5)
  /\ IF l = 0 THEN remaining' = remaining - Sum(lane_removed, Lanes)
     ELSE UNCHANGED remaining
  /\ round' = [round EXCEPT ![l] = round[l] + 1]
  /\ pc' = [pc EXCEPT ![l] = 2]
  /\ UNCHANGED <<in, cur, step, lane_base, lane_active, lane_min, lane_removed>>

Init ==
  /\ in \in Inputs
  /\ pc = [l \in Lanes |-> 0]
  /\ round = [l \in Lanes |-> 0]
  /\ cur = [i \in Items |-> -1]
  /\ remaining = -1
  /\ step = -1
  /\ lane_base = [l \in Lanes |-> -1]
  /\ lane_active = [l \in Lanes |-> -1]
  /\ lane_min = [l \in Lanes |-> -1]
  /\ lane_removed = [l \in Lanes |-> -1]

AllDone == \A l \in Lanes : pc[l] = 7
SameAsReference == AllDone => cur = Maximise(in)

Next ==
  \/ \E l \in Lanes : InitStep(l)
  \/ \E l \in Lanes : InitReduceStep(l)
  \/ \E l \in Lanes : SelectStep(l)
  \/ \E l \in Lanes : StepReduceStep(l)
  \/ \E l \in Lanes : UpdateStep(l)
  \/ \E l \in Lanes : FinishStep(l)
  \/ (AllDone /\ UNCHANGED vars)

Spec == Init /\ [][Next]_vars
=============================================================================
