---- MODULE MC_GridFr ----
EXTENDS GridFr
VARIABLE in
B == {0, 2}
F == {1, 2}
W == {1, 3, 7}
Init == in \in Inputs
Next == UNCHANGED in
Invariant == in \in Inputs
====
