---- MODULE MC_GridAlign ----
EXTENDS GridAlign
VARIABLE in
B == {0, 2}
S == {0, 1}
F == {0, 1}
G == {0, 1}
Init == in \in Inputs
Next == UNCHANGED in
Invariant == in \in Inputs
====
