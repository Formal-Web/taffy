------------------------------ MODULE GridStretchWorkgroup ------------------------------
(* Reduced model of the workgroup-per-axis GPU kernel: one lane per track with
   parallel base-sum/auto-count collection, lane-0 reduction and shared extra
   publication, then parallel auto-track updates. The barrier constants switch
   each workgroup synchronization point. *)
EXTENDS GridStretch
CONSTANTS WaitForInit, WaitForExtra
ASSUME N = 3

Lanes == 0..(N - 1)
AllLanesAtStage(pc, stage) == \A l \in Lanes : pc[l] >= stage

VARIABLES in, pc, cur, lane_base, lane_auto, extra
vars == <<in, pc, cur, lane_base, lane_auto, extra>>

TrackOf(l) == in.tracks[l + 1]

InitStep(l) ==
  /\ pc[l] = 0
  /\ lane_base' = [lane_base EXCEPT ![l] = TrackOf(l).b]
  /\ lane_auto' = [lane_auto EXCEPT ![l] = IF TrackOf(l).auto THEN 1 ELSE 0]
  /\ pc' = [pc EXCEPT ![l] = 1]
  /\ UNCHANGED <<in, cur, extra>>

ReduceStep(l) ==
  /\ pc[l] = 1
  /\ WaitForInit => AllLanesAtStage(pc, 1)
  /\ IF l = 0 THEN
       LET used == Sum(lane_base, Lanes)
           count == Sum(lane_auto, Lanes)
           free == IF in.definite THEN in.space - used
                   ELSE IF in.min_size >= 0 THEN in.min_size - used
                   ELSE 0
       IN extra' = IF count > 0 /\ free > 0 THEN free \div count ELSE 0
     ELSE UNCHANGED extra
  /\ pc' = [pc EXCEPT ![l] = 2]
  /\ UNCHANGED <<in, cur, lane_base, lane_auto>>

UpdateStep(l) ==
  /\ pc[l] = 2
  /\ WaitForExtra => AllLanesAtStage(pc, 2)
  /\ cur' = [cur EXCEPT
       ![l + 1] = TrackOf(l).b + IF TrackOf(l).auto THEN extra ELSE 0]
  /\ pc' = [pc EXCEPT ![l] = 3]
  /\ UNCHANGED <<in, lane_base, lane_auto, extra>>

Init ==
  /\ in \in Inputs
  /\ pc = [l \in Lanes |-> 0]
  /\ cur = [i \in Items |-> -1]
  /\ lane_base = [l \in Lanes |-> -1]
  /\ lane_auto = [l \in Lanes |-> -1]
  /\ extra = -1

AllDone == \A l \in Lanes : pc[l] = 3
SameAsReference == AllDone => cur = Stretch(in)

Next ==
  \/ \E l \in Lanes : InitStep(l)
  \/ \E l \in Lanes : ReduceStep(l)
  \/ \E l \in Lanes : UpdateStep(l)
  \/ (AllDone /\ UNCHANGED vars)

Spec == Init /\ [][Next]_vars
=============================================================================
