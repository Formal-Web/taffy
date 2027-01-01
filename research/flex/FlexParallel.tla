-------------------------- MODULE FlexParallel --------------------------
(* One thread per item.  The two constants switch the barriers on and off. *)
EXTENDS Flex
CONSTANTS WaitForViolations, WaitForFreezes
VARIABLES in, frozen, target, viol, round, pc
vars == <<in, frozen, target, viol, round, pc>>

Init == /\ in \in Inputs
        /\ frozen = Frozen0(in) /\ target = Target0(in)
        /\ viol = [i \in Items |-> 0]
        /\ round = [i \in Items |-> 0]
        /\ pc = [i \in Items |-> "propose"]

\* Read every item's frozen state, write own target and violation
Propose(i) ==
  /\ pc[i] = "propose"
  /\ WaitForFreezes => \A j \in Items : round[j] >= round[i]
  /\ IF frozen[i]
     THEN viol' = [viol EXCEPT ![i] = 0] /\ UNCHANGED target
     ELSE LET p == Proposal(in, frozen, target, i)
              c == Clamp(p, in.item[i])
          IN /\ target' = [target EXCEPT ![i] = c]
             /\ viol' = [viol EXCEPT ![i] = c - p]
  /\ pc' = [pc EXCEPT ![i] = "freeze"]
  /\ UNCHANGED <<in, frozen, round>>

\* Read every item's violation, decide whether to freeze
Freeze(i) ==
  /\ pc[i] = "freeze"
  /\ WaitForViolations =>
       \A j \in Items : round[j] > round[i] \/ (round[j] = round[i] /\ pc[j] = "freeze")
  /\ frozen' = [frozen EXCEPT ![i] = @ \/ Freezes(Sum(viol, Items), viol[i])]
  /\ round' = [round EXCEPT ![i] = @ + 1]
  /\ pc' = [pc EXCEPT ![i] = IF frozen'[i] THEN "done" ELSE "propose"]
  /\ UNCHANGED <<in, target, viol>>

\* A finished item keeps counting as arrived at later barriers
Idle(i) ==
  /\ pc[i] = "done" /\ \E j \in Items : pc[j] # "done"
  /\ \A j \in Items : round[j] >= round[i]
  /\ round' = [round EXCEPT ![i] = @ + 1]
  /\ viol' = [viol EXCEPT ![i] = 0]
  /\ UNCHANGED <<in, frozen, target, pc>>

AllDone == \A i \in Items : pc[i] = "done"
Next == (\E i \in Items : Propose(i) \/ Freeze(i) \/ Idle(i))
        \/ (AllDone /\ UNCHANGED vars)
Spec == Init /\ [][Next]_vars

SameAsReference == AllDone => target = Reference(in)
Bounded == \A i \in Items : round[i] <= N + 1
=============================================================================
