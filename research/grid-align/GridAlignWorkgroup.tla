------------------------------ MODULE GridAlignWorkgroup ------------------------------
(* Reduced model of the workgroup-per-axis Hillis-Steele prefix scan: three
   lanes/tracks and two scan rounds (strides 1 and 2). The barrier switches
   model the load barrier before round 1 and the scan/output barriers between
   rounds and before output writes. *)
EXTENDS GridAlign
CONSTANTS WaitForLoad, WaitForScan
ASSUME N = 3

Lanes == 0..(N - 1)
AllLanesAtStage(pc, stage) == \A l \in Lanes : pc[l] >= stage

VARIABLES in, pc, inc_a, cnt_a, inc_b, cnt_b, outputs
vars == <<in, pc, inc_a, cnt_a, inc_b, cnt_b, outputs>>

TrackOf(l) == in.tracks[l + 1]

LoadStep(l) ==
  /\ pc[l] = 0
  /\ inc_a' = [inc_a EXCEPT ![l] = TrackOf(l).b + (IF TrackOf(l).active THEN in.spacing ELSE 0)]
  /\ cnt_a' = [cnt_a EXCEPT ![l] = IF TrackOf(l).active THEN 1 ELSE 0]
  /\ pc' = [pc EXCEPT ![l] = 1]
  /\ UNCHANGED <<in, inc_b, cnt_b, outputs>>

Scan1Step(l) ==
  /\ pc[l] = 1
  /\ WaitForLoad => AllLanesAtStage(pc, 1)
  /\ LET prev_inc == IF l = 0 THEN 0 ELSE inc_a[l - 1]
         prev_cnt == IF l = 0 THEN 0 ELSE cnt_a[l - 1]
     IN /\ inc_b' = [inc_b EXCEPT ![l] = inc_a[l] + prev_inc]
        /\ cnt_b' = [cnt_b EXCEPT ![l] = cnt_a[l] + prev_cnt]
  /\ pc' = [pc EXCEPT ![l] = 2]
  /\ UNCHANGED <<in, inc_a, cnt_a, outputs>>

Scan2Step(l) ==
  /\ pc[l] = 2
  /\ WaitForScan => AllLanesAtStage(pc, 2)
  /\ LET prev_inc == IF l < 2 THEN 0 ELSE inc_b[l - 2]
         prev_cnt == IF l < 2 THEN 0 ELSE cnt_b[l - 2]
     IN /\ inc_a' = [inc_a EXCEPT ![l] = inc_b[l] + prev_inc]
        /\ cnt_a' = [cnt_a EXCEPT ![l] = cnt_b[l] + prev_cnt]
  /\ pc' = [pc EXCEPT ![l] = 3]
  /\ UNCHANGED <<in, inc_b, cnt_b, outputs>>

OutputStep(l) ==
  /\ pc[l] = 3
  /\ WaitForScan => AllLanesAtStage(pc, 3)
  /\ LET tr == TrackOf(l)
         prior_inc == IF l = 0 THEN 0 ELSE inc_a[l - 1]
         prior_cnt == IF l = 0 THEN 0 ELSE cnt_a[l - 1]
         offset == IF tr.active THEN (IF prior_cnt > 0 THEN in.spacing ELSE in.first) ELSE 0
         total_before == in.start + prior_inc + (IF prior_cnt > 0 THEN in.first - in.spacing ELSE 0)
     IN outputs' = [outputs EXCEPT ![l + 1] = total_before + offset]
  /\ pc' = [pc EXCEPT ![l] = 4]
  /\ UNCHANGED <<in, inc_a, cnt_a, inc_b, cnt_b>>

Init ==
  /\ in \in Inputs
  /\ pc = [l \in Lanes |-> 0]
  /\ inc_a = [l \in Lanes |-> -1]
  /\ cnt_a = [l \in Lanes |-> -1]
  /\ inc_b = [l \in Lanes |-> -1]
  /\ cnt_b = [l \in Lanes |-> -1]
  /\ outputs = [i \in Items |-> -1]

AllDone == \A l \in Lanes : pc[l] = 4
SameAsReference == AllDone => outputs = Reference(in)

Next ==
  \/ \E l \in Lanes : LoadStep(l)
  \/ \E l \in Lanes : Scan1Step(l)
  \/ \E l \in Lanes : Scan2Step(l)
  \/ \E l \in Lanes : OutputStep(l)
  \/ (AllDone /\ UNCHANGED vars)

Spec == Init /\ [][Next]_vars
=============================================================================
