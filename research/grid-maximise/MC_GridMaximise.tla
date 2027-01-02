---- MODULE MC_GridMaximise ----
EXTENDS GridMaximise
VARIABLE in
B == {0, 2}
L == {0, 2, 4}
W == {1, 3, 7}
Init == in \in Inputs
Next == UNCHANGED in
Invariant == in \in Inputs
====
